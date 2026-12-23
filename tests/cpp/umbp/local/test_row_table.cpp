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
//
// Row tables on the SSD tier, and the read-only tier mode they open it with.
//
// The store is driven the way a GPU drives it -- ids and meta written into the
// request buffers, slots read back once done[] reaches the sequence number --
// from the CPU (device_map off), and every row a request is answered with is
// compared byte for byte against what was written.
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "umbp/local/row_table/row_table.h"
#include "umbp/local/tiers/ssd_tier.h"

namespace mori::umbp {
namespace {

namespace fs = std::filesystem;

// Point this at a block-backed filesystem to exercise O_DIRECT and io_uring;
// the default /tmp is usually overlayfs or tmpfs, where the tier falls back to
// buffered reads (the store's self test is off here for that reason).
std::string TestRoot() {
  const char* root = std::getenv("UMBP_TEST_ROW_TABLE_DIR");
  return root && *root ? root : "/tmp";
}

std::vector<std::string> MakeDirs(const std::string& name, int n) {
  const std::string base =
      TestRoot() + "/umbp_test_row_table_" + std::to_string(getpid()) + "_" + name;
  fs::remove_all(base);
  std::vector<std::string> dirs;
  for (int i = 0; i < n; ++i) {
    dirs.push_back(base + "/d" + std::to_string(i));
    fs::create_directories(dirs.back());
  }
  return dirs;
}

void RemoveDirs(const std::vector<std::string>& dirs) {
  if (!dirs.empty()) fs::remove_all(fs::path(dirs[0]).parent_path());
}

// Byte `i` of the payload / side data of (table, row): any two rows differ.
uint8_t RowByte(int table, uint64_t row, size_t i) {
  return static_cast<uint8_t>((row * 131 + i * 7 + table * 59 + (row >> 8)) & 0xFF);
}
uint8_t AuxByte(int table, uint64_t row, size_t i) {
  return static_cast<uint8_t>((row * 17 + i * 3 + table * 101 + 5) & 0xFF);
}

struct Shape {
  uint32_t row_bytes = 200;
  uint32_t aux_bytes = 8;
  uint64_t rows_per_object = 37;  // not a block multiple: rows straddle blocks
  std::vector<uint64_t> table_rows = {1000, 777};
};

void WriteTable(const std::vector<std::string>& dirs, const Shape& shape, bool finish = true) {
  std::string error;
  auto writer = RowTableWriter::Open(dirs, shape.row_bytes, shape.aux_bytes, shape.rows_per_object,
                                     uint64_t{1} << 30, &error);
  ASSERT_NE(writer, nullptr) << error;
  for (size_t t = 0; t < shape.table_rows.size(); ++t) {
    const uint64_t n = shape.table_rows[t];
    std::vector<uint8_t> rows(n * shape.row_bytes), aux(n * std::max<uint32_t>(shape.aux_bytes, 1));
    for (uint64_t r = 0; r < n; ++r) {
      for (size_t i = 0; i < shape.row_bytes; ++i) {
        rows[r * shape.row_bytes + i] = RowByte(static_cast<int>(t), r, i);
      }
      for (size_t i = 0; i < shape.aux_bytes; ++i) {
        aux[r * shape.aux_bytes + i] = AuxByte(static_cast<int>(t), r, i);
      }
    }
    ASSERT_TRUE(writer->Write(static_cast<int>(t), 0, rows.data(), aux.data(), n, &error)) << error;
  }
  if (finish) ASSERT_TRUE(writer->Finish({}, &error)) << error;
}

RowTableConfig BaseConfig(const std::vector<std::string>& dirs, int cols, int max_positions,
                          uint64_t cache_rows) {
  RowTableConfig cfg;
  cfg.dirs = dirs;
  cfg.cols = cols;
  cfg.max_positions = max_positions;
  cfg.cache_rows = cache_rows;
  cfg.device_map = false;
  cfg.self_test = false;
  cfg.busy_poll = false;  // CI hosts have few cores
  return cfg;
}

// The requester's side of the protocol.
class Requester {
 public:
  Requester(RowTableStore* store, const Shape& shape, int cols)
      : store_(store), shape_(shape), cols_(cols), p_(store->pointers()) {}

  // ids [positions, k, cols].  False when the store did not acknowledge every
  // table it was asked for within the timeout.
  bool Post(const std::vector<int64_t>& ids, int64_t positions, int first, int k, int wanted = 0,
            int timeout_ms = 20000) {
    std::memcpy(reinterpret_cast<void*>(p_.ids), ids.data(), ids.size() * sizeof(int64_t));
    auto* meta = reinterpret_cast<volatile int64_t*>(p_.meta);
    meta[1] = positions;
    meta[2] = first;
    meta[3] = k;
    meta[4] = wanted;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    meta[0] = ++seq_;
    meta[7] = seq_;
    positions_ = positions;
    first_ = first;
    k_ = k;
    const int serve = wanted > 0 && wanted < k ? wanted : k;
    auto* done = reinterpret_cast<volatile int64_t*>(p_.done);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (int j = 0; j < serve; ++j) {
      while (done[first + j] < seq_) {
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::yield();
      }
    }
    return true;
  }

  // Every non-padding id of table index j of the last request: the slot it was
  // given holds exactly that row.
  void ExpectRows(const std::vector<int64_t>& ids, int j) {
    const int table = first_ + j;
    const auto* slots = reinterpret_cast<const int32_t*>(p_.slots);
    const auto* rows = reinterpret_cast<const uint8_t*>(p_.tables[table].rows);
    const auto* aux = reinterpret_cast<const uint8_t*>(p_.tables[table].aux);
    for (int64_t p = 0; p < positions_; ++p) {
      const size_t at = (static_cast<size_t>(p) * k_ + j) * cols_;
      if (ids[at] < 0) continue;
      for (int col = 0; col < cols_; ++col) {
        const uint64_t row = static_cast<uint64_t>(ids[at + col]);
        const uint32_t slot = static_cast<uint32_t>(slots[at + col]);
        ASSERT_LT(slot, store_->table_slots());
        const uint8_t* got = rows + static_cast<size_t>(slot) * shape_.row_bytes;
        for (size_t i = 0; i < shape_.row_bytes; ++i) {
          ASSERT_EQ(got[i], RowByte(table, row, i))
              << "table " << table << " row " << row << " byte " << i << " slot " << slot;
        }
        for (size_t i = 0; i < shape_.aux_bytes; ++i) {
          ASSERT_EQ(aux[static_cast<size_t>(slot) * shape_.aux_bytes + i], AuxByte(table, row, i))
              << "table " << table << " row " << row << " aux byte " << i;
        }
      }
    }
  }

  int64_t seq() const { return seq_; }

 private:
  RowTableStore* store_;
  Shape shape_;
  int cols_;
  RowTablePointers p_;
  int64_t seq_ = 0, positions_ = 0;
  int first_ = 0, k_ = 0;
};

std::vector<int64_t> RandomIds(std::mt19937_64& rng, const Shape& shape, int64_t positions,
                               int first, int k, int cols) {
  std::vector<int64_t> ids(static_cast<size_t>(positions) * k * cols);
  for (int64_t p = 0; p < positions; ++p) {
    for (int j = 0; j < k; ++j) {
      for (int col = 0; col < cols; ++col) {
        ids[(static_cast<size_t>(p) * k + j) * cols + col] =
            static_cast<int64_t>(rng() % shape.table_rows[first + j]);
      }
    }
  }
  return ids;
}

TEST(RowTable, RequestsReturnTheRowsWritten) {
  const Shape shape;
  const auto dirs = MakeDirs("basic", 2);
  WriteTable(dirs, shape);
  std::string error;
  const int cols = 6;
  auto store = RowTableStore::Open(BaseConfig(dirs, cols, 64, 4096), &error);
  ASSERT_NE(store, nullptr) << error;
  EXPECT_EQ(store->geometry().table_rows, shape.table_rows);
  EXPECT_EQ(store->geometry().rows_per_object, shape.rows_per_object);

  Requester req(store.get(), shape, cols);
  std::mt19937_64 rng(1);
  for (int round = 0; round < 20; ++round) {
    const int64_t positions = 1 + static_cast<int64_t>(rng() % 64);
    auto ids = RandomIds(rng, shape, positions, 0, 2, cols);
    if (positions > 2) ids[2 * 2 * cols] = -1;  // position 2 is padding
    ASSERT_TRUE(req.Post(ids, positions, 0, 2));
    req.ExpectRows(ids, 0);
    req.ExpectRows(ids, 1);
  }
  // One table of a request, and the last rows of a table (a short last object).
  std::vector<int64_t> tail(cols);
  for (int col = 0; col < cols; ++col)
    tail[col] = static_cast<int64_t>(shape.table_rows[1]) - 1 - col;
  ASSERT_TRUE(req.Post(tail, 1, 1, 1));
  req.ExpectRows(tail, 0);

  const RowTableStats before = store->Stats();
  ASSERT_TRUE(req.Post(tail, 1, 1, 1));
  const RowTableStats after = store->Stats();
  EXPECT_EQ(after.misses, before.misses) << "a repeated request reads nothing";
  EXPECT_EQ(after.lookups, before.lookups + cols);
  EXPECT_EQ(after.failed_reads, 0u);
  EXPECT_EQ(after.invalid_ids, 0u);
  store.reset();
  RemoveDirs(dirs);
}

TEST(RowTable, OnlyTheWantedTablesAreServed) {
  const Shape shape;
  const auto dirs = MakeDirs("wanted", 1);
  WriteTable(dirs, shape);
  std::string error;
  const int cols = 4;
  auto store = RowTableStore::Open(BaseConfig(dirs, cols, 16, 1024), &error);
  ASSERT_NE(store, nullptr) << error;
  Requester req(store.get(), shape, cols);
  std::mt19937_64 rng(2);
  const auto ids = RandomIds(rng, shape, 8, 0, 2, cols);
  ASSERT_TRUE(req.Post(ids, 8, 0, 2, /*wanted=*/1));
  req.ExpectRows(ids, 0);
  const auto* done = reinterpret_cast<const int64_t*>(store->pointers().done);
  EXPECT_EQ(done[0], req.seq());
  EXPECT_LT(done[1], req.seq());
  store.reset();
  RemoveDirs(dirs);
}

TEST(RowTable, FullSetsSpillIntoOverflowSlots) {
  const Shape shape;
  const auto dirs = MakeDirs("overflow", 2);
  WriteTable(dirs, shape);
  std::string error;
  const int cols = 8;
  // One set of 8 slots: a request with more distinct rows than that must be
  // served from the overflow area, and the next one must still be right.
  auto store = RowTableStore::Open(BaseConfig(dirs, cols, 32, 8), &error);
  ASSERT_NE(store, nullptr) << error;
  Requester req(store.get(), shape, cols);
  std::mt19937_64 rng(3);
  for (int round = 0; round < 10; ++round) {
    const auto ids = RandomIds(rng, shape, 32, 0, 2, cols);
    ASSERT_TRUE(req.Post(ids, 32, 0, 2));
    req.ExpectRows(ids, 0);
    req.ExpectRows(ids, 1);
  }
  store.reset();
  RemoveDirs(dirs);
}

TEST(RowTable, RowsWithoutSideData) {
  Shape shape;
  shape.aux_bytes = 0;
  shape.row_bytes = 5000;  // larger than a block
  shape.rows_per_object = 11;
  shape.table_rows = {300};
  const auto dirs = MakeDirs("noaux", 3);
  WriteTable(dirs, shape);
  std::string error;
  const int cols = 3;
  auto store = RowTableStore::Open(BaseConfig(dirs, cols, 16, 64), &error);
  ASSERT_NE(store, nullptr) << error;
  EXPECT_EQ(store->pointers().tables[0].aux, 0u);
  Requester req(store.get(), shape, cols);
  std::mt19937_64 rng(4);
  for (int round = 0; round < 10; ++round) {
    const auto ids = RandomIds(rng, shape, 16, 0, 1, cols);
    ASSERT_TRUE(req.Post(ids, 16, 0, 1));
    req.ExpectRows(ids, 0);
  }
  store.reset();
  RemoveDirs(dirs);
}

TEST(RowTable, ReadAheadSlotsAreTakenByTheRequest) {
  Shape shape;
  shape.table_rows = {20000, 500};
  const auto dirs = MakeDirs("readahead", 2);
  WriteTable(dirs, shape);
  std::string error;
  const int cols = 8;
  const int64_t positions = 1100;  // positions * cols is past the large-request threshold
  auto store = RowTableStore::Open(BaseConfig(dirs, cols, 2048, 65536), &error);
  ASSERT_NE(store, nullptr) << error;
  Requester req(store.get(), shape, cols);
  std::mt19937_64 rng(5);
  const auto ids = RandomIds(rng, shape, positions, 0, 2, cols);

  ASSERT_TRUE(store->Prefetch(ids.data(), positions, 0, 2));
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
  while (store->Stats().readahead_queued != 0) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "read-ahead did not finish";
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_EQ(store->Stats().readahead_rows, static_cast<uint64_t>(positions) * cols);

  ASSERT_TRUE(req.Post(ids, positions, 0, 2));
  req.ExpectRows(ids, 0);
  req.ExpectRows(ids, 1);
  const RowTableStats stats = store->Stats();
  EXPECT_EQ(stats.readahead_hits, static_cast<uint64_t>(positions));
  EXPECT_EQ(stats.failed_reads, 0u);

  // A different request afterwards, and the first one again once its read-ahead
  // has been retired by sixteen newer ones: still the right rows.
  for (int round = 0; round < 18; ++round) {
    const auto other = RandomIds(rng, shape, positions, 0, 2, cols);
    ASSERT_TRUE(store->Prefetch(other.data(), positions, 0, 2));
    ASSERT_TRUE(req.Post(other, positions, 0, 2));
    req.ExpectRows(other, 0);
  }
  ASSERT_TRUE(req.Post(ids, positions, 0, 2));
  req.ExpectRows(ids, 0);

  EXPECT_FALSE(store->Prefetch(ids.data(), 4096, 0, 2)) << "more positions than max_positions";
  EXPECT_FALSE(store->Prefetch(ids.data(), 1, 1, 2)) << "tables out of range";
  store.reset();
  RemoveDirs(dirs);
}

// A row held by two read-aheads stays in place when the first of them is
// retired: the slots the second one published must still hold its rows after
// everything that may be evicted has been.
TEST(RowTable, RowsOfALiveReadAheadSurviveTheRetirementOfAnother) {
  Shape shape;
  shape.table_rows = {20000};
  const auto dirs = MakeDirs("pins", 2);
  WriteTable(dirs, shape);
  std::string error;
  const int cols = 8;
  const int64_t positions = 1100;
  auto store = RowTableStore::Open(BaseConfig(dirs, cols, 1100, 4096), &error);
  ASSERT_NE(store, nullptr) << error;
  Requester req(store.get(), shape, cols);
  auto drain = [&] {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (store->Stats().readahead_queued != 0) {
      ASSERT_LT(std::chrono::steady_clock::now(), deadline);
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  };

  // Two jobs over the same 2000 rows, the second with every position's columns
  // rotated: the same rows, but positions the first job did not publish.
  std::mt19937_64 rng(7);
  std::vector<int64_t> first(positions * cols), second(positions * cols);
  for (int64_t p = 0; p < positions; ++p) {
    for (int col = 0; col < cols; ++col) first[p * cols + col] = static_cast<int64_t>(rng() % 2000);
    for (int col = 0; col < cols; ++col)
      second[p * cols + col] = first[p * cols + (col + 1) % cols];
  }
  ASSERT_TRUE(store->Prefetch(first.data(), positions, 0, 1));
  drain();
  ASSERT_TRUE(store->Prefetch(second.data(), positions, 0, 1));
  drain();
  // Fifteen small jobs elsewhere in the table: the ring entry of the first job
  // is reused by the last of them; the second job stays.
  for (int i = 0; i < 15; ++i) {
    std::vector<int64_t> small(4 * cols);
    for (auto& id : small) id = 10000 + static_cast<int64_t>(rng() % 10000);
    ASSERT_TRUE(store->Prefetch(small.data(), 4, 0, 1));
    drain();
  }
  // Requests over the rest of the table push out whatever is not held.
  for (int round = 0; round < 6; ++round) {
    std::vector<int64_t> churn(positions * cols);
    for (auto& id : churn) id = 10000 + static_cast<int64_t>(rng() % 10000);
    ASSERT_TRUE(req.Post(churn, positions, 0, 1));
    req.ExpectRows(churn, 0);
  }
  const uint64_t hits_before = store->Stats().readahead_hits;
  ASSERT_TRUE(req.Post(second, positions, 0, 1));
  EXPECT_GT(store->Stats().readahead_hits, hits_before) << "the second job's slots were used";
  req.ExpectRows(second, 0);
  store.reset();
  RemoveDirs(dirs);
}

void DrainReadAhead(RowTableStore* store) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
  while (store->Stats().readahead_queued != 0) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "read-ahead did not finish";
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

// Two jobs over the same positions: the positions stay published while the
// newer job is held, whatever became of the job that published them first.
TEST(RowTable, PositionsReadAheadAgainOutliveTheFirstJob) {
  Shape shape;
  shape.table_rows = {20000};
  const auto dirs = MakeDirs("republish", 2);
  WriteTable(dirs, shape);
  std::string error;
  const int cols = 8;
  const int64_t positions = 1100;  // positions * cols is past the large-request threshold
  auto store =
      RowTableStore::Open(BaseConfig(dirs, cols, static_cast<int>(positions), 65536), &error);
  ASSERT_NE(store, nullptr) << error;
  Requester req(store.get(), shape, cols);
  std::mt19937_64 rng(11);
  const auto ids = RandomIds(rng, shape, positions, 0, 1, cols);
  auto small_jobs = [&](int n) {
    for (int i = 0; i < n; ++i) {
      std::vector<int64_t> small(4 * cols);
      for (auto& id : small) id = 10000 + static_cast<int64_t>(rng() % 10000);
      ASSERT_TRUE(store->Prefetch(small.data(), 4, 0, 1));
      DrainReadAhead(store.get());
    }
  };

  ASSERT_TRUE(store->Prefetch(ids.data(), positions, 0, 1));
  DrainReadAhead(store.get());
  ASSERT_TRUE(store->Prefetch(ids.data(), positions, 0, 1));
  DrainReadAhead(store.get());
  // Fifteen more jobs: the ring entry of the first job is reused by the last
  // of them; the second job stays.
  small_jobs(15);
  RowTableStats before = store->Stats();
  ASSERT_TRUE(req.Post(ids, positions, 0, 1));
  req.ExpectRows(ids, 0);
  RowTableStats after = store->Stats();
  EXPECT_EQ(after.readahead_hits - before.readahead_hits, static_cast<uint64_t>(positions))
      << "the second job's slots were used";
  EXPECT_EQ(after.readahead_expired, before.readahead_expired);

  // Once the second job is retired too, the positions are found expired and
  // resolved the ordinary way.
  small_jobs(16);
  before = store->Stats();
  ASSERT_TRUE(req.Post(ids, positions, 0, 1));
  req.ExpectRows(ids, 0);
  after = store->Stats();
  EXPECT_EQ(after.readahead_hits, before.readahead_hits);
  // The last small job publishes its 4 positions after the second job retired:
  // they may take over ways of the retired entries in their buckets, and those
  // positions then miss without being counted as expired.
  const uint64_t expired = after.readahead_expired - before.readahead_expired;
  EXPECT_LE(expired, static_cast<uint64_t>(positions));
  EXPECT_GE(expired, static_cast<uint64_t>(positions - 4));
  store.reset();
  RemoveDirs(dirs);
}

// An urgent job runs right after the job in progress, ahead of the jobs that
// were queued before it.
TEST(RowTable, UrgentReadAheadGoesAheadOfQueuedJobs) {
  Shape shape;
  shape.table_rows = {20000};
  const auto dirs = MakeDirs("urgent", 2);
  WriteTable(dirs, shape);
  std::string error;
  const int cols = 8;
  const int64_t big = 4096, positions = 1100;
  // Room for every row of the table pinned at once, so that no position of the
  // urgent job goes unpublished for want of a slot.
  auto store = RowTableStore::Open(BaseConfig(dirs, cols, static_cast<int>(big), 1 << 17), &error);
  ASSERT_NE(store, nullptr) << error;
  Requester req(store.get(), shape, cols);
  std::mt19937_64 rng(13);

  // Six large jobs, then the urgent one.
  for (int i = 0; i < 6; ++i) {
    const auto later = RandomIds(rng, shape, big, 0, 1, cols);
    ASSERT_TRUE(store->Prefetch(later.data(), big, 0, 1));
  }
  const auto next = RandomIds(rng, shape, positions, 0, 1, cols);
  ASSERT_TRUE(store->Prefetch(next.data(), positions, 0, 1, /*urgent=*/true));
  // The urgent job is first or second of those still queued: it is done once
  // two of them are.
  const uint64_t queued = store->Stats().readahead_queued;
  ASSERT_GE(queued, 3u) << "the large jobs ran before the urgent one was queued";
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
  while (store->Stats().readahead_queued > queued - 2) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "read-ahead did not progress";
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  const uint64_t hits_before = store->Stats().readahead_hits;
  ASSERT_TRUE(req.Post(next, positions, 0, 1));
  req.ExpectRows(next, 0);
  EXPECT_EQ(store->Stats().readahead_hits - hits_before, static_cast<uint64_t>(positions))
      << "the urgent job was read ahead before the jobs queued in front of it";
  DrainReadAhead(store.get());
  store.reset();
  RemoveDirs(dirs);
}

TEST(RowTable, SharedCacheServesTheOtherSharersRows) {
  const Shape shape;
  const auto dirs = MakeDirs("shared", 2);
  WriteTable(dirs, shape);
  std::string error;
  const int cols = 6;
  RowTableConfig cfg = BaseConfig(dirs, cols, 32, 4096);
  cfg.shared_name = "ut" + std::to_string(getpid());
  cfg.sharer = 0;
  auto a = RowTableStore::Open(cfg, &error);
  ASSERT_NE(a, nullptr) << error;
  cfg.sharer = 1;
  auto b = RowTableStore::Open(cfg, &error);
  ASSERT_NE(b, nullptr) << error;

  Requester req_a(a.get(), shape, cols), req_b(b.get(), shape, cols);
  std::mt19937_64 rng(6);
  const auto ids = RandomIds(rng, shape, 32, 0, 2, cols);
  ASSERT_TRUE(req_a.Post(ids, 32, 0, 2));
  req_a.ExpectRows(ids, 0);
  ASSERT_TRUE(req_b.Post(ids, 32, 0, 2));
  req_b.ExpectRows(ids, 0);
  req_b.ExpectRows(ids, 1);
  EXPECT_GT(a->Stats().misses, 0u);
  EXPECT_EQ(b->Stats().misses, 0u) << "every row was already read by the other sharer";

  // Sharers must agree on the cache geometry.
  RowTableConfig other = cfg;
  other.sharer = 2;
  other.cache_rows = 8192;
  EXPECT_EQ(RowTableStore::Open(other, &error), nullptr);
  EXPECT_NE(error.find("shared row cache"), std::string::npos) << error;

  // A sharer that goes away and comes back joins the same cache.
  b.reset();
  cfg.sharer = 1;
  b = RowTableStore::Open(cfg, &error);
  ASSERT_NE(b, nullptr) << error;
  Requester again(b.get(), shape, cols);
  ASSERT_TRUE(again.Post(ids, 32, 0, 2));
  again.ExpectRows(ids, 1);
  EXPECT_EQ(b->Stats().misses, 0u);

  a.reset();
  b.reset();
  EXPECT_FALSE(fs::exists("/dev/shm/umbp_rowtable_" + cfg.shared_name + "_t0m"))
      << "the last sharer removes the shared memory objects";
  RemoveDirs(dirs);
}

TEST(RowTable, WrongInputIsReportedNotServed) {
  const Shape shape;
  const auto dirs = MakeDirs("errors", 2);
  std::string error;

  // No table yet, and a table that was never finished.
  EXPECT_EQ(RowTableStore::Open(BaseConfig(dirs, 4, 8, 64), &error), nullptr);
  EXPECT_FALSE(error.empty());
  WriteTable(dirs, shape, /*finish=*/false);
  EXPECT_EQ(RowTableStore::Open(BaseConfig(dirs, 4, 8, 64), &error), nullptr);
  EXPECT_NE(error.find("manifest"), std::string::npos) << error;
  WriteTable(dirs, shape);

  // Directories in another order than they were written with.
  EXPECT_EQ(RowTableStore::Open(BaseConfig({dirs[1], dirs[0]}, 4, 8, 64), &error), nullptr);
  EXPECT_NE(error.find("order"), std::string::npos) << error;

  const int cols = 4;
  auto store = RowTableStore::Open(BaseConfig(dirs, cols, 8, 64), &error);
  ASSERT_NE(store, nullptr) << error;
  Requester req(store.get(), shape, cols);
  std::vector<int64_t> ids(8 * cols, 1);
  ids[5] = static_cast<int64_t>(shape.table_rows[0]);  // one past the table
  ASSERT_TRUE(req.Post(ids, 8, 0, 1));
  EXPECT_EQ(store->Stats().invalid_ids, 1u);
  EXPECT_EQ(reinterpret_cast<const int32_t*>(store->pointers().slots)[5], 0)
      << "an id outside the table gets a valid slot, not a wild one";
  ids[5] = 1;
  ASSERT_TRUE(req.Post(ids, 8, 0, 1));
  req.ExpectRows(ids, 0);

  // Requests that do not fit are not acknowledged.
  EXPECT_FALSE(req.Post(ids, 9, 0, 1, 0, /*timeout_ms=*/200));
  EXPECT_FALSE(req.Post(ids, 4, 1, 2, 0, /*timeout_ms=*/200));
  EXPECT_EQ(store->Stats().bad_requests, 2u);
  ASSERT_TRUE(req.Post(ids, 8, 0, 1)) << "the store keeps serving after a bad request";
  req.ExpectRows(ids, 0);
  store.reset();
  RemoveDirs(dirs);
}

// ---- SSDTier read-only mode -------------------------------------------------

UMBPSsdConfig TierConfig() {
  UMBPSsdConfig cfg;
  cfg.capacity_bytes = 64ULL << 20;
  cfg.segment_size_bytes = 16ULL << 20;
  cfg.io.backend = UMBPIoBackend::Posix;
  return cfg;
}

std::vector<std::string> ListFiles(const std::string& dir) {
  std::vector<std::string> out;
  for (const auto& e : fs::directory_iterator(dir)) {
    out.push_back(e.path().filename().string() + ":" + std::to_string(fs::file_size(e.path())));
  }
  std::sort(out.begin(), out.end());
  return out;
}

TEST(SsdTierReadOnly, ReadsWithoutChangingTheDirectory) {
  const auto dirs = MakeDirs("ro", 1);
  const UMBPSsdConfig cfg = TierConfig();
  std::vector<char> value(100000);
  for (size_t i = 0; i < value.size(); ++i) value[i] = static_cast<char>(i * 31);
  {
    SSDTier writer(dirs[0], cfg.capacity_bytes, cfg);
    ASSERT_TRUE(writer.Write("a", value.data(), value.size()));
    ASSERT_TRUE(writer.Write("b", value.data(), 4096));
    ASSERT_TRUE(writer.Write("b", value.data(), 8192));  // leaves a dead record behind
  }
  const auto before = ListFiles(dirs[0]);

  SSDTier first(dirs[0], cfg.capacity_bytes, cfg, SSDAccessMode::ReadOnly);
  SSDTier second(dirs[0], cfg.capacity_bytes, cfg, SSDAccessMode::ReadOnly);
  for (SSDTier* tier : {&first, &second}) {
    EXPECT_TRUE(tier->read_only());
    EXPECT_TRUE(tier->Exists("a"));
    EXPECT_EQ(tier->Read("a"), value);
    std::vector<char> part(1000);
    const auto ok = tier->ReadBatchRangesIntoPtr(
        {"a"}, {{reinterpret_cast<uintptr_t>(part.data())}}, {{part.size()}}, {{5000}});
    ASSERT_TRUE(ok[0]);
    EXPECT_EQ(std::memcmp(part.data(), value.data() + 5000, part.size()), 0);

    EXPECT_FALSE(tier->Write("c", value.data(), 10));
    EXPECT_FALSE(tier->BatchWrite({"c"}, {value.data()}, {10})[0]);
    EXPECT_FALSE(tier->ReserveRecord("c", 10).has_value());
    EXPECT_FALSE(tier->Evict("a"));
    tier->Clear();
    EXPECT_TRUE(tier->Exists("a"));
  }
  EXPECT_EQ(ListFiles(dirs[0]), before);
  RemoveDirs(dirs);
}

TEST(SsdTierReadOnly, RefusesADirectoryWithNothingToRead) {
  const auto dirs = MakeDirs("ro_empty", 1);
  const UMBPSsdConfig cfg = TierConfig();
  EXPECT_THROW(SSDTier(dirs[0], cfg.capacity_bytes, cfg, SSDAccessMode::ReadOnly),
               std::runtime_error);
  EXPECT_TRUE(fs::is_empty(dirs[0])) << "a refused open leaves nothing behind";
  EXPECT_THROW(SSDTier(dirs[0] + "/missing", cfg.capacity_bytes, cfg, SSDAccessMode::ReadOnly),
               std::runtime_error);
  EXPECT_FALSE(fs::exists(dirs[0] + "/missing"));
  RemoveDirs(dirs);
}

TEST(SsdTierReadOnly, RefusesTheOffsetAllocatorLayout) {
  const auto dirs = MakeDirs("ro_offset", 1);
  UMBPSsdConfig cfg = TierConfig();
  std::vector<char> value(4096, 'x');
  {
    SSDTier writer(dirs[0], cfg.capacity_bytes, cfg);
    ASSERT_TRUE(writer.Write("a", value.data(), value.size()));
  }
  const auto before = ListFiles(dirs[0]);
  cfg.layout_mode = UMBPSsdLayoutMode::OffsetAllocator;
  EXPECT_THROW(SSDTier(dirs[0], cfg.capacity_bytes, cfg, SSDAccessMode::ReadOnly),
               std::runtime_error);
  EXPECT_EQ(ListFiles(dirs[0]), before);
  RemoveDirs(dirs);
}

// ssd.strict_io turns the two silent fallbacks into a failed open.
TEST(SsdTierStrictIo, RefusesToDegrade) {
  const auto dirs = MakeDirs("strict", 1);
  UMBPSsdConfig cfg = TierConfig();
  cfg.io.backend = UMBPIoBackend::IoUring;
  cfg.io.read_rings = 1;
  bool direct = false, uring = false;
  {
    SSDTier probe(dirs[0], cfg.capacity_bytes, cfg);
    direct = probe.direct_io_active();
    uring = probe.native_async_io();
  }
  cfg.strict_io = true;
  if (direct && uring) {
    SSDTier tier(dirs[0], cfg.capacity_bytes, cfg);
    EXPECT_TRUE(tier.direct_io_active());
    EXPECT_TRUE(tier.native_async_io());
  } else {
    EXPECT_THROW(SSDTier(dirs[0], cfg.capacity_bytes, cfg), std::runtime_error);
  }
  // Nothing was asked for that the host could refuse.
  cfg.direct_io = false;
  cfg.io.backend = UMBPIoBackend::Posix;
  EXPECT_NO_THROW(SSDTier(dirs[0], cfg.capacity_bytes, cfg));
  RemoveDirs(dirs);
}

// io_uring batch reads that poll for their completions return the same bytes.
TEST(SsdTierIoUring, PolledBatchReadsAreByteCorrect) {
  const auto dirs = MakeDirs("poll", 1);
  UMBPSsdConfig cfg = TierConfig();
  cfg.io.backend = UMBPIoBackend::IoUring;
  cfg.io.queue_depth = 64;  // below the batch size: the read goes in several rounds
  cfg.io.read_rings = 1;
  cfg.io.poll_completions = true;
  SSDTier tier(dirs[0], cfg.capacity_bytes, cfg);
  if (!tier.native_async_io()) {
    RemoveDirs(dirs);
    GTEST_SKIP() << "io_uring is not available here";
  }
  std::vector<char> value(1 << 20);
  for (size_t i = 0; i < value.size(); ++i) value[i] = static_cast<char>(i * 13 + (i >> 9));
  ASSERT_TRUE(tier.Write("v", value.data(), value.size()));

  const size_t n = 200, len = 4096;
  void* raw = nullptr;
  ASSERT_EQ(posix_memalign(&raw, 4096, n * len), 0);
  char* buf = static_cast<char*>(raw);
  std::vector<std::vector<uintptr_t>> dst(1);
  std::vector<std::vector<size_t>> size(1), offset(1);
  for (size_t i = 0; i < n; ++i) {
    dst[0].push_back(reinterpret_cast<uintptr_t>(buf + i * len));
    size[0].push_back(len);
    offset[0].push_back(((i * 37) % 250) * len);
  }
  for (int round = 0; round < 5; ++round) {
    std::memset(buf, 0, n * len);
    ASSERT_TRUE(tier.ReadBatchRangesIntoPtr({"v"}, dst, size, offset)[0]);
    for (size_t i = 0; i < n; ++i) {
      ASSERT_EQ(std::memcmp(buf + i * len, value.data() + offset[0][i], len), 0) << "range " << i;
    }
  }
  std::free(raw);
  RemoveDirs(dirs);
}

}  // namespace
}  // namespace mori::umbp
