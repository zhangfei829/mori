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
#pragma once

// What RowTableWriter puts on disk and RowTableStore expects there.

#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "umbp/common/config.h"

namespace mori::umbp::row_table {

inline constexpr uint64_t kBlock = 4096;  // O_DIRECT unit of the SSD tier (segment::kRecordAlign)
inline constexpr char kManifestKey[] = "rowtable.manifest";
inline constexpr char kManifestMagic[8] = {'U', 'M', 'B', 'P', 'R', 'O', 'W', 'T'};
inline constexpr uint32_t kManifestVersion = 1;
inline constexpr uint32_t kMaxTables = 64;

// Object `object` of table `table`: rows [object * rows_per_object, ...).
inline std::string ObjectKey(int table, uint64_t object) {
  return "L" + std::to_string(table) + "o" + std::to_string(object);
}

// Fixed-size head of the manifest value; n_tables uint64 row counts follow.
struct ManifestHead {
  char magic[8];
  uint32_t version;
  uint32_t row_bytes;
  uint32_t aux_bytes;
  uint32_t n_dirs;
  uint32_t dir_index;  // position of this directory in the writer's list
  uint32_t n_tables;
  uint64_t rows_per_object;
  uint64_t table_id;  // random per written table; tells two tables of equal geometry apart
};

struct Manifest {
  ManifestHead head{};
  std::vector<uint64_t> table_rows;

  std::vector<char> Encode() const {
    std::vector<char> out(sizeof(ManifestHead) + table_rows.size() * sizeof(uint64_t));
    std::memcpy(out.data(), &head, sizeof(head));
    if (!table_rows.empty()) {
      std::memcpy(out.data() + sizeof(head), table_rows.data(),
                  table_rows.size() * sizeof(uint64_t));
    }
    return out;
  }

  bool Decode(const std::vector<char>& in, std::string* error) {
    if (in.size() < sizeof(ManifestHead)) {
      *error = "manifest is missing or truncated";
      return false;
    }
    std::memcpy(&head, in.data(), sizeof(head));
    if (std::memcmp(head.magic, kManifestMagic, sizeof(kManifestMagic)) != 0) {
      *error = "manifest has a wrong magic";
      return false;
    }
    if (head.version != kManifestVersion) {
      *error = "manifest version " + std::to_string(head.version) + " is not supported";
      return false;
    }
    if (head.n_tables == 0 || head.n_tables > kMaxTables || head.row_bytes == 0 ||
        head.rows_per_object == 0 || head.n_dirs == 0 ||
        in.size() != sizeof(ManifestHead) + head.n_tables * sizeof(uint64_t)) {
      *error = "manifest is malformed";
      return false;
    }
    table_rows.resize(head.n_tables);
    std::memcpy(table_rows.data(), in.data() + sizeof(head), head.n_tables * sizeof(uint64_t));
    return true;
  }
};

// The SSD-tier settings both sides use.
inline UMBPSsdConfig TierConfig() {
  UMBPSsdConfig cfg;
  cfg.direct_io = true;
  cfg.durability.mode = UMBPDurabilityMode::Relaxed;
  cfg.io.backend = UMBPIoBackend::IoUring;
  // Each store thread has a tier instance of its own, so one ring per instance.
  cfg.io.read_rings = 1;
  // Every ring counts against RLIMIT_MEMLOCK; a store holds two per directory
  // per process, and a container's default limit is 8 MiB.  A request never has
  // more than a few thousand reads in flight on one directory.
  cfg.io.queue_depth = 1024;
  // Row reads land in aligned windows or bounce inline; the tier's copy-out
  // threads would only be started and joined around nothing.
  cfg.tier_io_threads = 1;
  // Wake-up latency per completion is most of a small batch's read time.
  cfg.io.poll_completions = true;
  return cfg;
}

inline double NowUs() {
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

}  // namespace mori::umbp::row_table
