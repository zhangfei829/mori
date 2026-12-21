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

// Row tables on SSD behind a DRAM row cache the GPU reads.
//
// For lookup tables too large to keep in host memory whose rows a GPU kernel
// gathers at random -- hashed embedding tables are the case this was built for:
// tens of GiB per table, a few hundred to a few thousand rows per forward pass,
// and a sub-millisecond budget between the row ids being known and the rows
// being needed.
//
// On disk (RowTableWriter): table t is a sequence of fixed-size rows, each
// `row_bytes` of payload followed by `aux_bytes` of side data (0 = none).  Rows
// are packed into SSD-tier objects of `rows_per_object` whole rows, object o of
// a table in directory `o % dirs.size()`, so a table spreads evenly over the
// drives.  A manifest object in every directory records the geometry.  The
// table is written once and then only read; any number of stores, in any number
// of processes, open it read-only at the same time.
//
// In memory (RowTableStore): per table a row cache of `cache_rows` slots,
// payload [slots, row_bytes] and side data [slots, aux_bytes], in host memory
// mapped for the GPU, so a kernel gathers rows from it by slot number exactly
// as it would from the whole table by row id.  The cache is 8-way set
// associative with LRU order inside a set.  With `shared_name` set it lives in
// POSIX shared memory and every process of the node that names it maps the same
// cache: a row one of them read is a hit for all.
//
// Request protocol, all through pinned host memory the GPU writes and reads
// directly (no host call on the request path):
//   1. the GPU writes ids [positions, k, cols] (int64; -1 in column 0 marks a
//      padding position) and then meta = {seq, positions, first_table, k,
//      tables_wanted, 0, 0, seq}, seq starting at 1 and increasing by one per
//      request.  The eight words are one cache line, written with one 64-byte
//      store; the store acts once words 0 and 7 both show the new seq (a header
//      written word by word must write word 0 and word 7 last);
//   2. the store resolves every id of each requested table to a cache slot,
//      reads the missing rows from SSD into their slots, writes slots
//      [positions, k, cols] (int32) and then done[table] = seq;
//   3. the GPU waits for done[table] >= seq, reads that table's slots and
//      gathers.
// The slots of a request stay valid until the same process posts its next one.
// A request the store cannot serve (more positions than max_positions, tables
// out of range) is not acknowledged: the requester's wait must be bounded.
//
// Read-ahead: Prefetch() queues ids that a later request will ask for (a
// request still waiting in a scheduler queue).  A separate thread with its own
// SSD-tier instances reads them into the cache, so read-ahead never sits
// between a request and its readers, and publishes the resolved slots per
// position; a request whose position carries the same ids takes the slots from
// there instead of resolving them again.  The slots of the last 16 jobs are
// kept; a position published again by a newer job moves over to it, so it
// stays as long as the newest job holding its rows.
//
// Read-ahead publishes slots for table 0 only, the table a forward pass needs
// first.
//
// Threads per store: one request thread (polls meta), one reader per directory
// (polling too unless busy_poll is off), one read-ahead thread (sleeps when
// idle).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mori::umbp {

struct RowTableConfig {
  // Table directories, one per drive, in the order the table was written with.
  std::vector<std::string> dirs;
  // Columns of an id array: ids per position per table.
  int cols = 0;
  // Most positions one request or one Prefetch() call carries.
  int max_positions = 0;
  // Slots of each table's cache.  Sharing processes must all pass the same.
  uint64_t cache_rows = 0;

  // Non-empty: the caches live in POSIX shared memory under this name and are
  // shared by every process on the node that opens the same table with the same
  // name.  At most kRowTableMaxSharers processes, told apart by `sharer`.
  std::string shared_name;
  int sharer = 0;

  // Readers poll for work instead of sleeping: no wake-up latency in front of
  // every read (tens of microseconds, and a scheduler quantum when the core
  // was given away), at the price of one busy core per directory.
  bool busy_poll = true;
  // Tables whose rows Prefetch() reads ahead, counted from a call's first
  // table.  The rows of later tables are needed later in the forward pass, when
  // an ordinary request has time to read them.
  int readahead_tables = 1;
  // Maps the request buffers and the caches for the GPU of the calling thread's
  // current device.  Off: plain host memory, for tests and CPU-side replay (the
  // SSD tier still asks the GPU runtime whether a read destination is device
  // memory).
  bool device_map = true;
  // Refuse to open on a directory whose SSD tier cannot read a batch in
  // parallel (see RowTableStore::Open).
  bool self_test = true;
  // Non-empty: one line per served table of every request is appended here
  // (see RowTableStore for the columns).
  std::string trace_path;
};

inline constexpr int kRowTableMaxSharers = 4;

// Geometry of a written table, from its manifest.
struct RowTableGeometry {
  uint32_t row_bytes = 0;
  uint32_t aux_bytes = 0;
  uint64_t rows_per_object = 0;
  uint32_t dirs = 0;
  std::vector<uint64_t> table_rows;  // rows of table t
};

// Addresses the GPU side works with: device addresses of host memory with
// device_map, plain host addresses without.
struct RowTablePointers {
  uint64_t ids = 0;    // int64 [max_positions, tables, cols], written by the requester
  uint64_t slots = 0;  // int32 [max_positions, tables, cols], written by the store
  uint64_t meta = 0;   // int64 [8]: seq, positions, first_table, k, tables_wanted (0 = k),
                       // two unused words, seq again
  uint64_t done = 0;   // int64 [tables]: seq of the last request served for the table
  uint64_t polls = 0;  // int64 [tables]: free for the requester (its wait-loop iteration
                       // count is copied into the trace)
  struct Table {
    uint64_t rows = 0;  // [slots, row_bytes]
    uint64_t aux = 0;   // [slots, aux_bytes]; 0 when aux_bytes == 0
  };
  std::vector<Table> tables;
};

struct RowTableStats {
  uint64_t requests = 0;
  uint64_t lookups = 0;         // ids resolved for requests
  uint64_t misses = 0;          // of those, rows read from SSD by the request
  uint64_t readahead_hits = 0;  // positions whose slots came from a read-ahead
  // Positions whose ids a read-ahead had published, but under a job retired
  // before the request came (resolved the ordinary way instead).
  uint64_t readahead_expired = 0;
  uint64_t readahead_rows = 0;  // ids resolved by read-ahead
  uint64_t readahead_reads = 0;
  uint64_t readahead_dropped = 0;  // ids read-ahead gave up on (set full of rows in use)
  uint64_t prefetch_rejected = 0;  // Prefetch() calls refused (queue full or malformed)
  uint64_t readahead_queued = 0;   // Prefetch() calls accepted and not finished yet
  uint64_t invalid_ids = 0;        // ids outside their table
  uint64_t failed_reads = 0;       // rows the SSD tier could not deliver
  uint64_t bad_requests = 0;       // requests not served because they did not fit
};

class RowTableStore {
 public:
  // nullptr and *error on any failure; nothing is left behind.  Fails, rather
  // than running slow, when the SSD tier of a directory
  //   * has no io_uring (RLIMIT_MEMLOCK too small for the rings, seccomp): it
  //     then reads one block at a time, 5-30x slower, or
  //   * cannot read a batch in parallel for any other reason,
  // as measured by a short self test (one block, then 32 at once).  A tier that
  // answers from the page cache (O_DIRECT refused by the filesystem) is reported
  // with a warning: correct, but the timings are not the drive's.
  static std::unique_ptr<RowTableStore> Open(const RowTableConfig& config, std::string* error);

  virtual ~RowTableStore() = default;

  virtual const RowTableGeometry& geometry() const = 0;
  virtual const RowTablePointers& pointers() const = 0;
  // Slots of one table's cache as the GPU sees it: cache_rows (rounded down to
  // a multiple of 8) plus the overflow area.
  virtual uint64_t table_slots() const = 0;

  // Queues ids [positions, k, cols] (copied) for read-ahead, the tables being
  // first_table .. first_table + k - 1.  Jobs run in the order queued, except
  // that an urgent one (ids the next request needs) goes behind the job in
  // progress and the urgent ones queued before it.  False when the queue is
  // full (urgent jobs have a bound of their own) or the shape does not fit the
  // configuration; the rows are then read by the request itself.
  virtual bool Prefetch(const int64_t* ids, int64_t positions, int first_table, int k,
                        bool urgent = false) = 0;

  virtual RowTableStats Stats() const = 0;
};

// Writes a table.  Not safe for concurrent use; one writer per table.
class RowTableWriter {
 public:
  // rows_per_object = 0 picks 4 MiB objects.  capacity_per_dir bounds the SSD
  // tier of each directory and must cover that directory's share of the table.
  static std::unique_ptr<RowTableWriter> Open(const std::vector<std::string>& dirs,
                                              uint32_t row_bytes, uint32_t aux_bytes,
                                              uint64_t rows_per_object, uint64_t capacity_per_dir,
                                              std::string* error);

  virtual ~RowTableWriter() = default;

  virtual uint64_t rows_per_object() const = 0;

  // Rows [first_row, first_row + n_rows) of `table`: payload [n_rows,
  // row_bytes], aux [n_rows, aux_bytes] (ignored when aux_bytes == 0).
  // first_row must be a multiple of rows_per_object(), and only the last call
  // for a table may carry a number of rows that is not.
  virtual bool Write(int table, uint64_t first_row, const void* rows, const void* aux,
                     uint64_t n_rows, std::string* error) = 0;

  // Records the geometry in every directory and flushes.  A table without it
  // cannot be opened.  table_rows = rows of each table, for a table whose row
  // objects were written by an earlier writer; empty = what this writer wrote.
  virtual bool Finish(const std::vector<uint64_t>& table_rows, std::string* error) = 0;
};

}  // namespace mori::umbp
