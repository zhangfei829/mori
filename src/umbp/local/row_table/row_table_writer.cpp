// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include <algorithm>
#include <cstring>
#include <exception>
#include <random>

#include "row_table_format.h"
#include "umbp/local/row_table/row_table.h"
#include "umbp/local/tiers/ssd_tier.h"

namespace mori::umbp {
namespace {

using row_table::Manifest;

class Writer final : public RowTableWriter {
 public:
  bool Init(const std::vector<std::string>& dirs, uint32_t row_bytes, uint32_t aux_bytes,
            uint64_t rows_per_object, uint64_t capacity_per_dir, std::string* error) {
    if (dirs.empty() || row_bytes == 0) {
      *error = "row table writer: needs at least one directory and a row size";
      return false;
    }
    row_bytes_ = row_bytes;
    aux_bytes_ = aux_bytes;
    const uint64_t row_total = uint64_t{row_bytes} + aux_bytes;
    // 4 MiB objects: arbitrary; small enough that a table spreads evenly over
    // the directories, large enough that the tier's index stays small.
    rows_per_object_ =
        rows_per_object ? rows_per_object : std::max<uint64_t>(1, (uint64_t{4} << 20) / row_total);
    // An object is one SSD-tier record and is read back whole only for checks;
    // far below the tier's own limits (a segment, 4 GiB).
    if (rows_per_object_ * row_total > (uint64_t{1} << 30)) {
      *error = "row table writer: rows_per_object * row size exceeds 1 GiB";
      return false;
    }

    UMBPSsdConfig cfg = row_table::TierConfig();
    // A table is written once and read for a long time: every object is on the
    // drive before its write returns.
    cfg.durability.mode = UMBPDurabilityMode::Strict;
    cfg.io.poll_completions = false;
    try {
      for (const auto& dir : dirs) {
        tiers_.push_back(std::make_unique<SSDTier>(dir, capacity_per_dir, cfg));
      }
    } catch (const std::exception& e) {
      *error = std::string("row table writer: ") + e.what();
      return false;
    }

    // Directories that already hold a table: it must be the one being extended.
    table_id_ = 0;
    for (size_t d = 0; d < tiers_.size(); ++d) {
      if (!tiers_[d]->Exists(row_table::kManifestKey)) continue;
      Manifest old;
      std::string why;
      if (!old.Decode(tiers_[d]->Read(row_table::kManifestKey), &why) ||
          old.head.row_bytes != row_bytes_ || old.head.aux_bytes != aux_bytes_ ||
          old.head.rows_per_object != rows_per_object_ || old.head.n_dirs != tiers_.size() ||
          old.head.dir_index != d || (table_id_ != 0 && old.head.table_id != table_id_)) {
        *error = "row table writer: " + dirs[d] +
                 " already holds a table with another geometry or directory order" +
                 (why.empty() ? "" : " (" + why + ")");
        return false;
      }
      table_id_ = old.head.table_id;
      if (written_.size() < old.table_rows.size()) written_.resize(old.table_rows.size(), 0);
      for (size_t t = 0; t < old.table_rows.size(); ++t) {
        written_[t] = std::max(written_[t], old.table_rows[t]);
      }
    }
    while (table_id_ == 0) {
      std::random_device rd;
      table_id_ = (uint64_t{rd()} << 32) | rd();
    }
    return true;
  }

  uint64_t rows_per_object() const override { return rows_per_object_; }

  bool Write(int table, uint64_t first_row, const void* rows, const void* aux, uint64_t n_rows,
             std::string* error) override {
    if (table < 0 || static_cast<uint32_t>(table) >= row_table::kMaxTables || !rows ||
        (aux_bytes_ && !aux)) {
      *error = "row table writer: bad table index or null data";
      return false;
    }
    if (first_row % rows_per_object_ != 0) {
      *error = "row table writer: first_row " + std::to_string(first_row) +
               " is not a multiple of rows_per_object " + std::to_string(rows_per_object_);
      return false;
    }
    const size_t row_total = size_t{row_bytes_} + aux_bytes_;
    buffer_.resize(rows_per_object_ * row_total);
    const char* src_rows = static_cast<const char*>(rows);
    const char* src_aux = static_cast<const char*>(aux);
    for (uint64_t done = 0; done < n_rows; done += rows_per_object_) {
      const uint64_t n = std::min(rows_per_object_, n_rows - done);
      for (uint64_t r = 0; r < n; ++r) {
        char* dst = buffer_.data() + r * row_total;
        std::memcpy(dst, src_rows + (done + r) * row_bytes_, row_bytes_);
        if (aux_bytes_)
          std::memcpy(dst + row_bytes_, src_aux + (done + r) * aux_bytes_, aux_bytes_);
      }
      const uint64_t object = (first_row + done) / rows_per_object_;
      if (!tiers_[object % tiers_.size()]->Write(row_table::ObjectKey(table, object),
                                                 buffer_.data(), n * row_total)) {
        *error = "row table writer: writing object " + row_table::ObjectKey(table, object) +
                 " failed (directory full, or capacity_per_dir too small)";
        return false;
      }
    }
    if (written_.size() <= static_cast<size_t>(table)) written_.resize(table + 1, 0);
    written_[table] = std::max(written_[table], first_row + n_rows);
    return true;
  }

  bool Finish(const std::vector<uint64_t>& table_rows, std::string* error) override {
    Manifest m;
    m.table_rows = table_rows.empty() ? written_ : table_rows;
    if (m.table_rows.empty() || m.table_rows.size() > row_table::kMaxTables ||
        std::find(m.table_rows.begin(), m.table_rows.end(), uint64_t{0}) != m.table_rows.end()) {
      *error = "row table writer: every table needs at least one row";
      return false;
    }
    std::memcpy(m.head.magic, row_table::kManifestMagic, sizeof(m.head.magic));
    m.head.version = row_table::kManifestVersion;
    m.head.row_bytes = row_bytes_;
    m.head.aux_bytes = aux_bytes_;
    m.head.n_dirs = static_cast<uint32_t>(tiers_.size());
    m.head.n_tables = static_cast<uint32_t>(m.table_rows.size());
    m.head.rows_per_object = rows_per_object_;
    m.head.table_id = table_id_;
    for (size_t d = 0; d < tiers_.size(); ++d) {
      m.head.dir_index = static_cast<uint32_t>(d);
      const std::vector<char> bytes = m.Encode();
      if (!tiers_[d]->Write(row_table::kManifestKey, bytes.data(), bytes.size())) {
        *error = "row table writer: writing the manifest failed in directory " + std::to_string(d);
        return false;
      }
    }
    return true;
  }

 private:
  std::vector<std::unique_ptr<SSDTier>> tiers_;
  uint32_t row_bytes_ = 0, aux_bytes_ = 0;
  uint64_t rows_per_object_ = 0;
  uint64_t table_id_ = 0;
  std::vector<uint64_t> written_;  // rows of table t known so far
  std::vector<char> buffer_;
};

}  // namespace

std::unique_ptr<RowTableWriter> RowTableWriter::Open(const std::vector<std::string>& dirs,
                                                     uint32_t row_bytes, uint32_t aux_bytes,
                                                     uint64_t rows_per_object,
                                                     uint64_t capacity_per_dir,
                                                     std::string* error) {
  std::string local;
  if (!error) error = &local;
  auto writer = std::make_unique<Writer>();
  if (!writer->Init(dirs, row_bytes, aux_bytes, rows_per_object, capacity_per_dir, error)) {
    return nullptr;
  }
  return writer;
}

}  // namespace mori::umbp
