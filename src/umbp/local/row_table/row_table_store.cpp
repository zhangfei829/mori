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
#include <hip/hip_runtime_api.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>

#include "mori/utils/mori_log.hpp"
#include "row_cache.h"
#include "row_table_format.h"
#include "umbp/local/row_table/row_table.h"
#include "umbp/local/tiers/ssd_tier.h"

namespace mori::umbp {
namespace {

using row_table::CpuRelax;
using row_table::kBlock;
using row_table::Manifest;
using row_table::NowUs;
using row_table::RowCache;

// A row to read: its id and the cache slot it goes to.
struct RowRead {
  uint64_t row;
  uint32_t slot;
};

// Rows of one read call are staged this many at a time; arbitrary, a request
// rarely misses more per directory.
constexpr size_t kStageRows = 4096;
// A request this large (ids per table) is worth resolving on every reader
// thread even when waking them is not free, and is the kind read-ahead
// publishes slots for.  Measured on 24-column requests: decode steps stay
// below it, prefill batches of a few hundred positions are above.
constexpr int64_t kLargeRequestIds = 8192;
constexpr int64_t kReadaheadPositions = 128;  // per read-ahead step, so a step stays short
constexpr size_t kReadaheadQueue = 64;
// How long a request waits for rows another reader is filling before it reads
// them itself.  A row read takes well under a millisecond.
constexpr auto kPendingWait = std::chrono::seconds(1);

class Store final : public RowTableStore {
 public:
  ~Store() override { Shutdown(); }

  bool Init(const RowTableConfig& config, std::string* error);

  const RowTableGeometry& geometry() const override { return geometry_; }
  const RowTablePointers& pointers() const override { return pointers_; }
  uint64_t table_slots() const override { return caches_.empty() ? 0 : caches_[0]->slots(); }

  bool Prefetch(const int64_t* ids, int64_t positions, int first_table, int k,
                bool urgent) override;
  RowTableStats Stats() const override;

 private:
  // ---- set-up ----
  bool OpenTiers(std::string* error);
  bool LoadManifest(std::string* error);
  bool SelfTest(size_t tier_index, std::string* error);
  bool MapRequestBuffers(std::string* error);
  bool MapCaches(std::string* error);
  void* Pin(size_t bytes);
  uint64_t DeviceAddress(void* host) const;
  void Shutdown();

  // ---- reading ----
  uint64_t ObjectRows(int table, uint64_t object) const {
    return std::min(rows_per_object_, geometry_.table_rows[table] - object * rows_per_object_);
  }
  void ReadTier(int table, size_t tier_index, const std::vector<RowRead>& rows,
                std::vector<uint32_t>* failed_slots);
  void ReadMisses(int table, const std::vector<RowRead>& miss);
  void RunOnReaders(const std::function<void(size_t)>& fn);
  void ReaderLoop(size_t index);

  // ---- requests ----
  struct Part {
    std::vector<RowRead> miss;
    std::vector<RowRead> pending;
    int64_t lookups = 0, readahead_hits = 0, readahead_expired = 0, invalid = 0;
  };
  void RequestLoop();
  void Serve(int64_t seq);
  void ResolvePositions(int table, int64_t j, int64_t k, int64_t begin, int64_t end,
                        int64_t positions, uint32_t stamp, Part* out);

  // ---- read-ahead ----
  struct ReadaheadJob {
    std::vector<int64_t> ids;  // [positions, k, cols]
    int64_t positions = 0, k = 0, first_table = 0;
    int64_t at = 0, j = 0;  // cursor: position `at` of table index j
    size_t ring_index = 0;
    bool published = false;
    bool urgent = false;
    bool started = false;  // under queue_mu_; a started job stays first in the queue
  };
  // Slots resolved by read-ahead, kept per job.  Jobs live in a small ring;
  // reusing a ring entry bumps its generation, which invalidates what it
  // published (readers re-check it around their copy), then unpins its rows.
  // A position published again by a newer job is moved over to it, so the
  // entry lives as long as the newest job holding those rows.
  struct ResolvedJob {
    std::vector<int64_t> ids;    // [positions, cols], table 0
    std::vector<int32_t> slots;  // [positions, cols]; kNoSlot = not resolved
    std::vector<uint8_t> pinned;  // [positions, cols]; 1 = counted in pin_count_
    std::atomic<uint32_t> gen{1};
    std::atomic<int64_t> last_use{0};
    int64_t positions = 0;
  };
  // Published slots are found by content: two independent 64-bit hashes of a
  // position's ids.  4-way buckets holding the slots themselves, so a position
  // is found or given up on within one bucket; a full bucket loses an entry and
  // that position is resolved the ordinary way.
  static constexpr size_t kResolvedJobs = 16, kBucketWays = 4, kBuckets = size_t{1} << 17;
  struct BucketHead {
    uint64_t key[kBucketWays];  // 0 = empty, 2 = being written (real keys are odd)
    uint64_t key2[kBucketWays];
    uint32_t gen[kBucketWays];
    uint32_t job[kBucketWays];
    // Odd while the way is being written, +2 per write: a way taken over by a
    // newer job gets its keys back, so only this tells a reader the way changed.
    uint32_t ver[kBucketWays];
  };
  BucketHead* Bucket(uint64_t key1) const {
    return reinterpret_cast<BucketHead*>(buckets_ + ((key1 >> 1) & (kBuckets - 1)) * bucket_bytes_);
  }
  static int32_t* BucketSlots(BucketHead* b, size_t way, int cols) {
    return reinterpret_cast<int32_t*>(b + 1) + way * cols;
  }
  void PositionKeys(const int64_t* ids, uint64_t* key1, uint64_t* key2) const;
  bool TakeResolved(const int64_t* ids, int32_t* slots, int64_t seq, bool* expired);
  ResolvedJob* AcquireResolvedJob(size_t* index);
  void PublishResolved(size_t index, int64_t begin, int64_t end);
  void ReadaheadLoop();
  bool ReadaheadStep(int64_t last_seq);

  static void FutexWait(std::atomic<uint32_t>* word, uint32_t seen) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(word), FUTEX_WAIT_PRIVATE, seen, nullptr,
            nullptr, 0);
  }
  static void FutexWakeAll(std::atomic<uint32_t>* word) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(word), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr,
            nullptr, 0);
  }

  RowTableConfig config_;
  RowTableGeometry geometry_;
  RowTablePointers pointers_;
  uint64_t table_id_ = 0;
  int n_tables_ = 0, cols_ = 0;
  size_t n_dirs_ = 0;
  size_t row_bytes_ = 0, aux_bytes_ = 0, row_total_ = 0;
  uint64_t rows_per_object_ = 0;
  size_t window_max_ = 0;  // largest aligned window one row needs

  // [0, n_dirs): the request path, one reader thread each; [n_dirs, 2 n_dirs):
  // the read-ahead thread.
  std::vector<std::unique_ptr<SSDTier>> tiers_;
  std::vector<char*> stage_;  // per tier instance: kStageRows windows, block aligned
  std::vector<std::unique_ptr<RowCache>> caches_;
  std::vector<void*> registered_;  // host ranges registered with the GPU runtime
  std::vector<void*> pinned_;

  int64_t* ids_ = nullptr;
  int32_t* slots_ = nullptr;
  volatile int64_t* meta_ = nullptr;
  volatile int64_t* done_ = nullptr;
  volatile int64_t* polls_ = nullptr;

  std::atomic<bool> stop_{false};
  std::atomic<bool> readers_stop_{false};
  std::thread request_thread_;
  std::vector<std::thread> readers_;
  std::atomic<uint32_t> reader_gen_{0};
  std::atomic<size_t> reader_pending_{0};
  const std::function<void(size_t)>* reader_job_ = nullptr;

  std::thread readahead_thread_;
  mutable std::mutex queue_mu_;
  // Jobs by pointer: the read-ahead thread works on the first one without the
  // lock while an urgent job is inserted behind it.
  std::deque<std::unique_ptr<ReadaheadJob>> queue_;
  size_t urgent_waiting_ = 0;  // urgent jobs not started yet, right after the started one
  std::atomic<int64_t> last_seq_{0};
  std::unique_ptr<ResolvedJob> ring_[kResolvedJobs];
  // Table-0 rows pinned by this store's read-ahead, with the number of ring
  // jobs holding each: the cache has one pin per sharer, and a row is often in
  // several jobs.  Read-ahead thread only.
  std::unordered_map<uint64_t, uint32_t> pin_count_;
  size_t ring_next_ = 0;
  char* buckets_ = nullptr;
  size_t bucket_bytes_ = 0;

  FILE* trace_ = nullptr;
  std::atomic<uint64_t> requests_{0}, lookups_{0}, misses_{0}, readahead_hits_{0},
      readahead_expired_{0}, readahead_rows_{0}, readahead_reads_{0}, readahead_dropped_{0},
      prefetch_rejected_{0}, invalid_ids_{0}, failed_reads_{0}, bad_requests_{0};
};

// ---------------------------------------------------------------------------
// Set-up
// ---------------------------------------------------------------------------

bool Store::Init(const RowTableConfig& config, std::string* error) {
  config_ = config;
  cols_ = config.cols;
  n_dirs_ = config.dirs.size();
  if (n_dirs_ == 0 || cols_ <= 0 || config.max_positions <= 0 ||
      config.cache_rows < static_cast<uint64_t>(RowCache::kWays) || config.readahead_tables < 1) {
    *error = "row table: dirs, cols, max_positions, cache_rows (>= 8) and readahead_tables "
             "(>= 1) must all be set";
    return false;
  }
  if (!config.shared_name.empty() && (config.sharer < 0 || config.sharer >= kRowTableMaxSharers)) {
    *error = "row table: sharer must be in [0, " + std::to_string(kRowTableMaxSharers) + ")";
    return false;
  }
  if (!OpenTiers(error) || !LoadManifest(error)) return false;

  // A row starting anywhere in a block: its own bytes rounded up, plus a block.
  window_max_ = (row_total_ + kBlock - 1) / kBlock * kBlock + kBlock;
  for (size_t s = 0; s < tiers_.size(); ++s) {
    void* p = nullptr;
    if (posix_memalign(&p, kBlock, kStageRows * window_max_) != 0) {
      *error = "row table: out of memory for the read staging area";
      return false;
    }
    std::memset(p, 0, kStageRows * window_max_);
    stage_.push_back(static_cast<char*>(p));
  }
  for (size_t s = 0; s < tiers_.size(); ++s) {
    if (!SelfTest(s, error)) return false;
  }
  if (!MapRequestBuffers(error) || !MapCaches(error)) return false;

  bucket_bytes_ = (sizeof(BucketHead) + kBucketWays * cols_ * sizeof(int32_t) + 63) / 64 * 64;
  if (posix_memalign(reinterpret_cast<void**>(&buckets_), 64, kBuckets * bucket_bytes_) != 0) {
    buckets_ = nullptr;
    *error = "row table: out of memory for the read-ahead slot table";
    return false;
  }
  std::memset(buckets_, 0, kBuckets * bucket_bytes_);

  if (!config.trace_path.empty()) {
    trace_ = std::fopen(config.trace_path.c_str(), "a");
    if (!trace_) {
      *error = "row table: cannot open trace file " + config.trace_path;
      return false;
    }
  }

  for (size_t s = 0; s < n_dirs_; ++s) readers_.emplace_back([this, s] { ReaderLoop(s); });
  request_thread_ = std::thread([this] { RequestLoop(); });
  readahead_thread_ = std::thread([this] { ReadaheadLoop(); });
  MORI_UMBP_INFO(
      "[RowTable] open: {} tables, {} directories, rows {}+{}B, {} cache slots + {} overflow per "
      "table, shared '{}' sharer {}",
      n_tables_, n_dirs_, row_bytes_, aux_bytes_, caches_[0]->cache_rows(),
      static_cast<uint64_t>(config.max_positions) * cols_, config.shared_name, config.sharer);
  return true;
}

bool Store::OpenTiers(std::string* error) {
  const UMBPSsdConfig cfg = row_table::TierConfig();
  for (int instance = 0; instance < 2; ++instance) {
    for (const auto& dir : config_.dirs) {
      try {
        // The capacity bounds writes; a read-only tier makes none.
        tiers_.push_back(
            std::make_unique<SSDTier>(dir, uint64_t{1} << 40, cfg, SSDAccessMode::ReadOnly));
      } catch (const std::exception& e) {
        *error = std::string("row table: ") + e.what();
        return false;
      }
      const SSDTier& tier = *tiers_.back();
      if (!tier.native_async_io()) {
        const std::string what =
            "row table: " + dir +
            ": no io_uring for this tier (RLIMIT_MEMLOCK too small for its ring -- raise it, "
            "e.g. `--ulimit memlock=-1` for a container -- or io_uring is blocked by seccomp); "
            "it would read one block at a time";
        if (config_.self_test) {
          *error = what;
          return false;
        }
        MORI_UMBP_WARN("{}", what);
      }
      if (!tier.direct_io_active() && instance == 0) {
        MORI_UMBP_WARN(
            "[RowTable] {}: the filesystem refuses O_DIRECT; rows are read through the page "
            "cache, which then holds a second copy of every row read",
            dir);
      }
    }
  }
  return true;
}

bool Store::LoadManifest(std::string* error) {
  Manifest first;
  for (size_t d = 0; d < n_dirs_; ++d) {
    Manifest m;
    std::string why;
    if (!m.Decode(tiers_[d]->Read(row_table::kManifestKey), &why)) {
      *error = "row table: " + config_.dirs[d] + ": " + why +
               " (was the table finished with RowTableWriter::Finish?)";
      return false;
    }
    if (m.head.n_dirs != n_dirs_ || m.head.dir_index != d) {
      *error = "row table: " + config_.dirs[d] + " is directory " +
               std::to_string(m.head.dir_index) + " of " + std::to_string(m.head.n_dirs) +
               " of its table; pass the directories in the order they were written with";
      return false;
    }
    if (d == 0) {
      first = m;
    } else if (m.head.table_id != first.head.table_id || m.table_rows != first.table_rows ||
               m.head.row_bytes != first.head.row_bytes ||
               m.head.aux_bytes != first.head.aux_bytes ||
               m.head.rows_per_object != first.head.rows_per_object) {
      *error = "row table: " + config_.dirs[d] + " belongs to a different table than " +
               config_.dirs[0];
      return false;
    }
  }
  table_id_ = first.head.table_id;
  row_bytes_ = first.head.row_bytes;
  aux_bytes_ = first.head.aux_bytes;
  row_total_ = row_bytes_ + aux_bytes_;
  rows_per_object_ = first.head.rows_per_object;
  n_tables_ = static_cast<int>(first.head.n_tables);
  geometry_.row_bytes = first.head.row_bytes;
  geometry_.aux_bytes = first.head.aux_bytes;
  geometry_.rows_per_object = rows_per_object_;
  geometry_.dirs = first.head.n_dirs;
  geometry_.table_rows = first.table_rows;
  return true;
}

// One block alone, then 32 at once.  A tier that reads a batch in parallel
// finishes the 32 in a few singles' time; one that reads them one after the
// other needs 32.  The threshold is a share of 32 singles and not a multiple of
// one single: a lone read can take ~20 us on a drive whose burst of 32 takes
// ~200 us.
bool Store::SelfTest(size_t tier_index, std::string* error) {
  if (!config_.self_test) return true;
  constexpr size_t kBurst = 32, kStride = 13;  // apart, so the tier cannot merge them
  const size_t dir = tier_index % n_dirs_;
  const uint64_t need = ((kBurst * 2 - 1) * kStride + 1) * kBlock;
  std::string key;
  for (int t = 0; t < n_tables_ && key.empty(); ++t) {
    const uint64_t objects = (geometry_.table_rows[t] + rows_per_object_ - 1) / rows_per_object_;
    for (uint64_t o = dir; o < objects; o += n_dirs_) {
      if (ObjectRows(t, o) * row_total_ >= need) {
        key = row_table::ObjectKey(t, o);
        break;
      }
    }
  }
  if (key.empty()) {
    MORI_UMBP_INFO("[RowTable] {}: no object large enough for the read self test; skipped",
                   config_.dirs[dir]);
    return true;
  }
  auto read_blocks = [&](size_t n) {
    std::vector<std::vector<uintptr_t>> dst(1);
    std::vector<std::vector<size_t>> size(1), offset(1);
    for (size_t i = 0; i < n; ++i) {
      dst[0].push_back(reinterpret_cast<uintptr_t>(stage_[tier_index] + i * kBlock));
      size[0].push_back(kBlock);
      offset[0].push_back((i * 2 + 1) * kStride * kBlock);
    }
    const double begin = NowUs();
    const auto ok = tiers_[tier_index]->ReadBatchRangesIntoPtr({key}, dst, size, offset);
    return ok[0] ? NowUs() - begin : -1.0;
  };
  read_blocks(1);
  double one = 1e18, burst = 1e18;
  for (int i = 0; i < 5; ++i) one = std::min(one, read_blocks(1));
  for (int i = 0; i < 5; ++i) burst = std::min(burst, read_blocks(kBurst));
  if (one < 0 || burst < 0) {
    *error = "row table: " + config_.dirs[dir] + ": cannot read object " + key;
    return false;
  }
  if (burst > 0.6 * kBurst * one) {
    char text[256];
    std::snprintf(text, sizeof(text),
                  ": the SSD tier reads a batch one block at a time (1 block %.0f us, %zu blocks "
                  "%.0f us); refusing to serve rows at that speed",
                  one, kBurst, burst);
    *error = "row table: " + config_.dirs[dir] + text;
    return false;
  }
  // Below any NVMe drive's round trip: memory answered.
  if (one < 15 && tier_index < n_dirs_) {
    MORI_UMBP_WARN("[RowTable] {}: a block is read in {:.0f} us: the page cache, not the drive",
                   config_.dirs[dir], one);
  }
  return true;
}

void* Store::Pin(size_t bytes) {
  void* p = nullptr;
  if (!config_.device_map) {
    if (posix_memalign(&p, 4096, bytes) != 0) return nullptr;
  } else if (hipHostMalloc(&p, bytes, hipHostMallocCoherent | hipHostMallocMapped) != hipSuccess) {
    return nullptr;
  }
  std::memset(p, 0, bytes);
  pinned_.push_back(p);
  return p;
}

uint64_t Store::DeviceAddress(void* host) const {
  if (!config_.device_map) return reinterpret_cast<uint64_t>(host);
  void* device = nullptr;
  if (hipHostGetDevicePointer(&device, host, 0) != hipSuccess) return 0;
  return reinterpret_cast<uint64_t>(device);
}

bool Store::MapRequestBuffers(std::string* error) {
  const size_t ids = static_cast<size_t>(config_.max_positions) * n_tables_ * cols_;
  const size_t per_table = std::max<size_t>(64, n_tables_ * sizeof(int64_t));
  ids_ = static_cast<int64_t*>(Pin(ids * sizeof(int64_t)));
  slots_ = static_cast<int32_t*>(Pin(ids * sizeof(int32_t)));
  meta_ = static_cast<volatile int64_t*>(Pin(64));
  done_ = static_cast<volatile int64_t*>(Pin(per_table));
  polls_ = static_cast<volatile int64_t*>(Pin(per_table));
  if (!ids_ || !slots_ || !meta_ || !done_ || !polls_) {
    *error = "row table: cannot allocate the pinned request buffers";
    return false;
  }
  pointers_.ids = DeviceAddress(ids_);
  pointers_.slots = DeviceAddress(slots_);
  pointers_.meta = DeviceAddress(const_cast<int64_t*>(meta_));
  pointers_.done = DeviceAddress(const_cast<int64_t*>(done_));
  pointers_.polls = DeviceAddress(const_cast<int64_t*>(polls_));
  if (!pointers_.ids || !pointers_.slots || !pointers_.meta || !pointers_.done ||
      !pointers_.polls) {
    *error = "row table: the GPU runtime gave no device address for the request buffers";
    return false;
  }
  return true;
}

bool Store::MapCaches(std::string* error) {
  const uint64_t overflow = static_cast<uint64_t>(config_.max_positions) * cols_;
  // What sharers must agree on beyond the sizes the cache header checks itself.
  const uint64_t identity = table_id_ ^ (uint64_t{static_cast<uint32_t>(n_tables_)} << 48);
  for (int t = 0; t < n_tables_; ++t) {
    auto cache = std::make_unique<RowCache>();
    if (!cache->Init(config_.cache_rows, overflow, config_.sharer, config_.shared_name, t,
                     row_bytes_, aux_bytes_, identity, error)) {
      return false;
    }
    RowTablePointers::Table table;
    auto map = [&](char* host, size_t bytes) -> uint64_t {
      if (config_.device_map) {
        if (hipHostRegister(host, bytes, hipHostRegisterMapped) != hipSuccess) return 0;
        registered_.push_back(host);
      }
      return DeviceAddress(host);
    };
    table.rows = map(cache->rows(), cache->rows_bytes());
    if (aux_bytes_) table.aux = map(cache->aux(), cache->aux_map_bytes());
    caches_.push_back(std::move(cache));
    if (!table.rows || (aux_bytes_ && !table.aux)) {
      *error = "row table: cannot register the row cache of table " + std::to_string(t) +
               " with the GPU runtime";
      return false;
    }
    pointers_.tables.push_back(table);
  }
  return true;
}

void Store::Shutdown() {
  stop_.store(true);
  // The request thread first: it may be waiting for the readers to finish a
  // job, which they do until readers_stop_ is set.
  if (request_thread_.joinable()) request_thread_.join();
  readers_stop_.store(true);
  reader_gen_.fetch_add(1);
  FutexWakeAll(&reader_gen_);
  for (auto& t : readers_) t.join();
  if (readahead_thread_.joinable()) readahead_thread_.join();
  if (!caches_.empty()) {
    const RowTableStats s = Stats();
    MORI_UMBP_INFO(
        "[RowTable] close: {} requests, {} ids looked up, {} read by requests; read-ahead: {} "
        "positions taken, {} found retired, {} ids resolved, {} read, {} given up, {} calls "
        "refused; {} invalid ids, {} failed reads, {} requests refused",
        s.requests, s.lookups, s.misses, s.readahead_hits, s.readahead_expired, s.readahead_rows,
        s.readahead_reads, s.readahead_dropped, s.prefetch_rejected, s.invalid_ids, s.failed_reads,
        s.bad_requests);
    // Nothing of this process may keep a shared entry in use after it is gone.
    for (const auto& pin : pin_count_) caches_[0]->Unpin(pin.first, 0);
  }
  pin_count_.clear();
  for (void* host : registered_) (void)hipHostUnregister(host);
  for (auto& cache : caches_) cache->Release();
  caches_.clear();
  for (void* p : pinned_) {
    if (config_.device_map) {
      (void)hipHostFree(p);
    } else {
      std::free(p);
    }
  }
  for (char* p : stage_) std::free(p);
  std::free(buckets_);
  if (trace_) std::fclose(trace_);
  tiers_.clear();
}

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

// Each row is asked for as the block-aligned window around it, into this tier
// instance's staging area: an aligned window into an aligned host buffer is
// what the tier reads without a bounce buffer.  The row is then copied to its
// slot.  A window that would reach past the end of its object (the object's
// last block) goes the exact way: the row's ranges straight into the slot.
void Store::ReadTier(int table, size_t tier_index, const std::vector<RowRead>& rows,
                     std::vector<uint32_t>* failed_slots) {
  RowCache& cache = *caches_[table];
  struct Staged {
    const char* src;
    RowRead row;
    uint32_t key;
  };
  for (size_t begin = 0; begin < rows.size(); begin += kStageRows) {
    const size_t end = std::min(rows.size(), begin + kStageRows);
    std::unordered_map<uint64_t, size_t> key_of;
    std::vector<std::string> keys;
    std::vector<std::vector<uintptr_t>> dst;
    std::vector<std::vector<size_t>> size, offset;
    std::vector<Staged> staged, exact;
    size_t used = 0;
    for (size_t i = begin; i < end; ++i) {
      const uint64_t object = rows[i].row / rows_per_object_;
      auto it = key_of.find(object);
      if (it == key_of.end()) {
        it = key_of.emplace(object, keys.size()).first;
        keys.push_back(row_table::ObjectKey(table, object));
        dst.emplace_back();
        size.emplace_back();
        offset.emplace_back();
      }
      const size_t k = it->second;
      const size_t base = (rows[i].row % rows_per_object_) * row_total_;
      const size_t lo = base & ~(kBlock - 1);
      const size_t hi = (base + row_total_ + kBlock - 1) & ~(kBlock - 1);
      if (hi > ObjectRows(table, object) * row_total_) {
        dst[k].push_back(reinterpret_cast<uintptr_t>(cache.row_at(rows[i].slot)));
        size[k].push_back(row_bytes_);
        offset[k].push_back(base);
        if (aux_bytes_) {
          dst[k].push_back(reinterpret_cast<uintptr_t>(cache.aux_at(rows[i].slot)));
          size[k].push_back(aux_bytes_);
          offset[k].push_back(base + row_bytes_);
        }
        exact.push_back({nullptr, rows[i], static_cast<uint32_t>(k)});
        continue;
      }
      char* window = stage_[tier_index] + used;
      dst[k].push_back(reinterpret_cast<uintptr_t>(window));
      size[k].push_back(hi - lo);
      offset[k].push_back(lo);
      staged.push_back({window + (base - lo), rows[i], static_cast<uint32_t>(k)});
      used += hi - lo;
    }
    const std::vector<bool> ok = tiers_[tier_index]->ReadBatchRangesIntoPtr(keys, dst, size, offset);
    auto fail = [&](const Staged& s) {
      cache.Failed(s.row.slot);
      if (failed_slots) failed_slots->push_back(s.row.slot);
      const uint64_t n = failed_reads_.fetch_add(1, std::memory_order_relaxed) + 1;
      if (n <= 16 || n % 100000 == 0) {
        MORI_UMBP_ERROR("[RowTable] {}: reading row {} of table {} (object {}) failed; the "
                        "request it was read for gets undefined bytes [{} so far]",
                        config_.dirs[tier_index % n_dirs_], s.row.row, table, keys[s.key], n);
      }
    };
    for (const Staged& s : staged) {
      if (!ok[s.key]) {
        fail(s);
        continue;
      }
      std::memcpy(cache.row_at(s.row.slot), s.src, row_bytes_);
      if (aux_bytes_) std::memcpy(cache.aux_at(s.row.slot), s.src + row_bytes_, aux_bytes_);
      cache.Loaded(s.row.slot);
    }
    for (const Staged& s : exact) {
      if (ok[s.key]) {
        cache.Loaded(s.row.slot);
      } else {
        fail(s);
      }
    }
  }
}

void Store::ReadMisses(int table, const std::vector<RowRead>& miss) {
  if (miss.empty()) return;
  std::vector<std::vector<RowRead>> by_dir(n_dirs_);
  for (const RowRead& m : miss) by_dir[(m.row / rows_per_object_) % n_dirs_].push_back(m);
  RunOnReaders([&](size_t s) {
    if (!by_dir[s].empty()) ReadTier(table, s, by_dir[s], nullptr);
  });
}

void Store::RunOnReaders(const std::function<void(size_t)>& fn) {
  reader_job_ = &fn;
  reader_pending_.store(n_dirs_, std::memory_order_release);
  reader_gen_.fetch_add(1, std::memory_order_acq_rel);
  if (!config_.busy_poll) FutexWakeAll(&reader_gen_);
  while (reader_pending_.load(std::memory_order_acquire) != 0) CpuRelax();
}

void Store::ReaderLoop(size_t index) {
  uint32_t seen = 0;
  for (;;) {
    uint32_t gen;
    while ((gen = reader_gen_.load(std::memory_order_acquire)) == seen) {
      if (readers_stop_.load(std::memory_order_relaxed)) return;
      if (config_.busy_poll) {
        CpuRelax();
      } else {
        FutexWait(&reader_gen_, seen);
      }
    }
    seen = gen;
    if (readers_stop_.load(std::memory_order_relaxed)) return;
    (*reader_job_)(index);
    reader_pending_.fetch_sub(1, std::memory_order_acq_rel);
  }
}

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

void Store::RequestLoop() {
  int64_t last = 0;
  while (!stop_.load(std::memory_order_relaxed)) {
    const int64_t seq = meta_[0];
    // Word 7 repeats the sequence number.  The requester writes the eight words
    // with one 64-byte store (one cache line): both words new tells a whole new
    // header from the previous one.
    if (seq == last || meta_[7] != seq) {
      CpuRelax();
      continue;
    }
    // The other words and the ids are read only once the header is new.
    std::atomic_thread_fence(std::memory_order_acquire);
    last = seq;
    // Before the request resolves anything: Unpin reads it under a set lock the
    // request takes after this store.
    last_seq_.store(seq, std::memory_order_release);
    Serve(seq);
  }
}

void Store::ResolvePositions(int table, int64_t j, int64_t k, int64_t begin, int64_t end,
                             int64_t positions, uint32_t stamp, Part* out) {
  RowCache& cache = *caches_[table];
  const uint64_t table_rows = geometry_.table_rows[table];
  const bool take_resolved = table == 0 && positions * cols_ >= kLargeRequestIds;
  const int64_t stride = static_cast<int64_t>(cols_) * k;
  for (int64_t p = begin; p < end; ++p) {
    const int64_t* ids = ids_ + (p * k + j) * cols_;
    int32_t* slots = slots_ + (p * k + j) * cols_;
    if (take_resolved) {
      // The bucket of the position four ahead, while this one is handled.
      if (p + 4 < end && ids[4 * stride] >= 0) {
        uint64_t key1, key2;
        PositionKeys(ids + 4 * stride, &key1, &key2);
        const char* b = reinterpret_cast<const char*>(Bucket(key1));
        for (size_t i = 0; i < bucket_bytes_; i += 64) __builtin_prefetch(b + i);
      }
      bool expired = false;
      if (ids[0] >= 0 && TakeResolved(ids, slots, static_cast<int64_t>(stamp), &expired)) {
        out->lookups += cols_;
        ++out->readahead_hits;
        continue;
      }
      if (expired) ++out->readahead_expired;
    }
    if (p + 1 < end) {
      for (int col = 0; col < cols_; ++col) {
        cache.PrefetchSet(static_cast<uint64_t>(ids[stride + col]));
      }
    }
    if (ids[0] < 0) {  // padding position: any valid slot
      for (int col = 0; col < cols_; ++col) slots[col] = 0;
      continue;
    }
    for (int col = 0; col < cols_; ++col) {
      const uint64_t row = static_cast<uint64_t>(ids[col]);
      if (row >= table_rows) {
        slots[col] = 0;
        ++out->invalid;
        continue;
      }
      bool miss, pending;
      const uint32_t slot = cache.Resolve(row, stamp, false, &miss, &pending);
      slots[col] = static_cast<int32_t>(slot);
      if (miss) out->miss.push_back({row, slot});
      if (pending) out->pending.push_back({row, slot});
    }
    out->lookups += cols_;
  }
}

void Store::Serve(int64_t seq) {
  const double begin = NowUs();
  const int64_t positions = meta_[1], first = meta_[2], k = meta_[3], wanted = meta_[4];
  if (positions < 1 || positions > config_.max_positions || first < 0 || k < 1 ||
      first + k > n_tables_) {
    // Not acknowledged: slots for a request that does not fit would be wrong
    // rows, and the requester's wait runs into its own limit instead.
    const uint64_t n = bad_requests_.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 16) {
      MORI_UMBP_ERROR("[RowTable] request {} does not fit: positions {} (max {}), tables {}..{} "
                      "of {}; not served",
                      seq, positions, config_.max_positions, first, first + k - 1, n_tables_);
    }
    return;
  }
  const int64_t serve = wanted > 0 && wanted < k ? wanted : k;
  const uint32_t stamp = static_cast<uint32_t>(seq);
  requests_.fetch_add(1, std::memory_order_relaxed);
  std::vector<RowRead> miss, pending, takeover;
  for (int64_t j = 0; j < serve; ++j) {
    const int table = static_cast<int>(first + j);
    RowCache& cache = *caches_[table];
    cache.SetProtect(stamp);
    // Resolved on the reader threads, a slice of the positions each (the cache
    // is locked per set).  One thread for a small request when the readers
    // sleep: waking them costs more than it saves.
    const int64_t parts = (config_.busy_poll || positions * cols_ >= kLargeRequestIds)
                              ? static_cast<int64_t>(n_dirs_)
                              : 1;
    std::vector<Part> part(parts);
    auto slice = [&](size_t p) {
      const int64_t at = static_cast<int64_t>(p);
      ResolvePositions(table, j, k, positions * at / parts, positions * (at + 1) / parts,
                       positions, stamp, &part[p]);
    };
    if (parts == 1) {
      slice(0);
    } else {
      RunOnReaders(slice);
    }
    miss.clear();
    pending.clear();
    int64_t lookups = 0, hits = 0, expired = 0, invalid = 0;
    for (Part& o : part) {
      miss.insert(miss.end(), o.miss.begin(), o.miss.end());
      pending.insert(pending.end(), o.pending.begin(), o.pending.end());
      lookups += o.lookups;
      hits += o.readahead_hits;
      expired += o.readahead_expired;
      invalid += o.invalid;
    }
    const double read_begin = NowUs();
    ReadMisses(table, miss);
    // Rows another reader was filling.  One whose read failed or never ends
    // (its process died) is read here instead: the slot is this request's
    // either way.  One deadline for all of them.
    takeover.clear();
    const auto deadline = std::chrono::steady_clock::now() + kPendingWait;
    for (const RowRead& r : pending) {
      if (!cache.WaitLoaded(r.slot, deadline)) takeover.push_back(r);
    }
    ReadMisses(table, takeover);
    const double read_us = NowUs() - read_begin;
    // Counted before the acknowledgement: a requester that reads Stats() right
    // after its request sees that request.
    lookups_.fetch_add(lookups, std::memory_order_relaxed);
    misses_.fetch_add(miss.size() + takeover.size(), std::memory_order_relaxed);
    readahead_hits_.fetch_add(hits, std::memory_order_relaxed);
    if (expired) readahead_expired_.fetch_add(expired, std::memory_order_relaxed);
    if (invalid) {
      const uint64_t add = static_cast<uint64_t>(invalid);
      const uint64_t n = invalid_ids_.fetch_add(add, std::memory_order_relaxed) + add;
      if (n == add || n / 100000 != (n - add) / 100000) {
        MORI_UMBP_ERROR("[RowTable] request {}: {} row ids of table {} are past its {} rows; "
                        "their slots are 0 [{} so far]",
                        seq, invalid, table, geometry_.table_rows[table], n);
      }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    done_[table] = seq;
    if (trace_) {
      // seq positions first_table k table lookups misses readahead_hits read_us
      // done_us(since the request was seen) seen_us(monotonic) requester_polls
      std::fprintf(trace_, "%lld %lld %lld %lld %d %lld %zu %lld %.1f %.1f %.0f %lld\n",
                   static_cast<long long>(seq), static_cast<long long>(positions),
                   static_cast<long long>(first), static_cast<long long>(k), table,
                   static_cast<long long>(lookups), miss.size() + takeover.size(),
                   static_cast<long long>(hits), read_us, NowUs() - begin, begin,
                   static_cast<long long>(polls_[table]));
    }
  }
}

// ---------------------------------------------------------------------------
// Read-ahead
// ---------------------------------------------------------------------------

bool Store::Prefetch(const int64_t* ids, int64_t positions, int first_table, int k, bool urgent) {
  if (!ids || positions < 1 || positions > config_.max_positions || first_table < 0 || k < 1 ||
      first_table + k > n_tables_) {
    prefetch_rejected_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  auto job = std::make_unique<ReadaheadJob>();
  job->ids.assign(ids, ids + static_cast<size_t>(positions) * k * cols_);
  job->positions = positions;
  job->k = k;
  job->first_table = first_table;
  job->urgent = urgent;
  std::lock_guard<std::mutex> lock(queue_mu_);
  // Urgent jobs are bounded on their own: a queue full of jobs for later must
  // not refuse the one needed next.
  if ((urgent ? urgent_waiting_ : queue_.size()) >= kReadaheadQueue) {
    prefetch_rejected_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  if (urgent) {
    // Behind the job in progress, which keeps the first place, and behind the
    // urgent jobs queued before this one.
    const bool in_progress = !queue_.empty() && queue_.front()->started;
    queue_.insert(queue_.begin() + static_cast<std::ptrdiff_t>(in_progress + urgent_waiting_),
                  std::move(job));
    ++urgent_waiting_;
  } else {
    queue_.push_back(std::move(job));
  }
  return true;
}

void Store::PositionKeys(const int64_t* ids, uint64_t* key1, uint64_t* key2) const {
  uint64_t a = 0x9E3779B97F4A7C15ull, b = 0xC2B2AE3D27D4EB4Full;
  for (int col = 0; col < cols_; ++col) {
    a = (a ^ static_cast<uint64_t>(ids[col])) * 0x100000001B3ull;
    b = (b + static_cast<uint64_t>(ids[col])) * 0xFF51AFD7ED558CCDull;
    b ^= b >> 31;
  }
  a ^= a >> 29;
  *key1 = a | 1;
  *key2 = b;
}

// The request side: the slots of the position with these table-0 ids, if a
// read-ahead holds them.  *expired: the ids were published by a job that has
// been retired since (and by no newer one).
bool Store::TakeResolved(const int64_t* ids, int32_t* slots, int64_t seq, bool* expired) {
  uint64_t key1, key2;
  PositionKeys(ids, &key1, &key2);
  BucketHead* b = Bucket(key1);
  for (size_t way = 0; way < kBucketWays; ++way) {
    const uint32_t ver = __atomic_load_n(&b->ver[way], __ATOMIC_ACQUIRE);
    if (ver & 1) continue;  // being written: resolved the ordinary way
    if (__atomic_load_n(&b->key[way], __ATOMIC_ACQUIRE) != key1 || b->key2[way] != key2) continue;
    const uint32_t job = b->job[way], gen = b->gen[way];
    if (job >= kResolvedJobs) continue;
    ResolvedJob* held = ring_[job].get();
    if (!held || held->gen.load(std::memory_order_acquire) != gen) {
      *expired = true;
      continue;
    }
    // Marked in use before the generation is checked again: a reuse of the job
    // then unpins its rows with this stamp, so they stay in use for this request.
    if (held->last_use.load(std::memory_order_relaxed) != seq) {
      held->last_use.store(seq, std::memory_order_seq_cst);
    }
    if (held->gen.load(std::memory_order_seq_cst) != gen) {
      *expired = true;
      continue;
    }
    const int32_t* src = BucketSlots(b, way, cols_);
    for (int col = 0; col < cols_; ++col) slots[col] = src[col];
    // The way was not written during or since the reads above (its version is
    // unchanged; a way taken over by a newer job gets its keys back, so the keys
    // alone cannot tell), and its job still holds the rows.
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (__atomic_load_n(&b->ver[way], __ATOMIC_RELAXED) == ver &&
        held->gen.load(std::memory_order_seq_cst) == gen) {
      return true;
    }
  }
  return false;
}

// A ring entry for a new job; the job it held is retired first.
Store::ResolvedJob* Store::AcquireResolvedJob(size_t* index) {
  const size_t i = ring_next_++ % kResolvedJobs;
  if (!ring_[i]) {
    ring_[i] = std::make_unique<ResolvedJob>();
    ring_[i]->ids.resize(static_cast<size_t>(config_.max_positions) * cols_);
    ring_[i]->slots.resize(static_cast<size_t>(config_.max_positions) * cols_);
    ring_[i]->pinned.resize(static_cast<size_t>(config_.max_positions) * cols_);
  }
  ResolvedJob* job = ring_[i].get();
  job->gen.fetch_add(1, std::memory_order_seq_cst);
  // As used by the request being served now, or by the last one that took the
  // job's slots if that is later: a request that resolved a pinned row itself
  // left no stamp of its own on it.  Unpin raises it to the latest request seen
  // under the set's lock, which covers requests that arrive during this loop.
  const uint32_t stamp = static_cast<uint32_t>(
      std::max<int64_t>(job->last_use.load(std::memory_order_seq_cst),
                        last_seq_.load(std::memory_order_relaxed) + 1));
  const size_t used = static_cast<size_t>(job->positions) * cols_;
  for (size_t at = 0; at < used; ++at) {
    if (!job->pinned[at]) continue;
    const uint64_t row = static_cast<uint64_t>(job->ids[at]);
    auto pin = pin_count_.find(row);
    if (pin != pin_count_.end() && --pin->second == 0) {
      pin_count_.erase(pin);
      caches_[0]->Unpin(row, stamp, &last_seq_);
    }
  }
  job->positions = 0;
  job->last_use.store(0);
  *index = i;
  return job;
}

void Store::PublishResolved(size_t index, int64_t begin, int64_t end) {
  ResolvedJob* job = ring_[index].get();
  const uint32_t gen = job->gen.load();
  for (int64_t p = begin; p < end; ++p) {
    const int64_t* ids = job->ids.data() + static_cast<size_t>(p) * cols_;
    const int32_t* slots = job->slots.data() + static_cast<size_t>(p) * cols_;
    bool whole = true;
    for (int col = 0; col < cols_; ++col) {
      whole &= slots[col] != static_cast<int32_t>(RowCache::kNoSlot);
    }
    if (!whole) continue;
    uint64_t key1, key2;
    PositionKeys(ids, &key1, &key2);
    BucketHead* b = Bucket(key1);
    // The way holding these ids already, live or retired: this job takes it
    // over, so the position stays published as long as the newest job holding
    // its rows (the job being read ahead is always the newest).  Else a free
    // way, else, in a bucket of live entries, this one.
    size_t use = (key1 >> 40) & (kBucketWays - 1);
    bool same = false;
    for (size_t way = kBucketWays; way-- > 0;) {
      const uint64_t key = __atomic_load_n(&b->key[way], __ATOMIC_ACQUIRE);
      if (key == key1 && b->key2[way] == key2) {
        use = way;
        same = true;
        break;
      }
      const bool live = key != 0 && b->job[way] < kResolvedJobs && ring_[b->job[way]] &&
                        ring_[b->job[way]]->gen.load() == b->gen[way];
      if (!live) use = way;
    }
    if (same && b->job[use] == index && b->gen[use] == gen) continue;  // this job's own entry
    // One writer (this thread): odd version first, then the way, then even.
    const uint32_t ver = __atomic_load_n(&b->ver[use], __ATOMIC_RELAXED);
    __atomic_store_n(&b->ver[use], ver + 1, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __atomic_store_n(&b->key[use], uint64_t{2}, __ATOMIC_RELEASE);
    b->key2[use] = key2;
    b->gen[use] = gen;
    b->job[use] = static_cast<uint32_t>(index);
    std::memcpy(BucketSlots(b, use, cols_), slots, sizeof(int32_t) * cols_);
    __atomic_store_n(&b->key[use], key1, __ATOMIC_RELEASE);
    __atomic_store_n(&b->ver[use], ver + 2, __ATOMIC_RELEASE);
  }
}

void Store::ReadaheadLoop() {
  while (!stop_.load(std::memory_order_relaxed)) {
    if (!ReadaheadStep(last_seq_.load(std::memory_order_relaxed))) usleep(50);
  }
}

// One chunk of the oldest job; false when there is none.
bool Store::ReadaheadStep(int64_t last_seq) {
  ReadaheadJob* job;
  {
    std::lock_guard<std::mutex> lock(queue_mu_);
    if (queue_.empty()) return false;
    // Stays first, and valid, until this thread pops it: nothing is inserted
    // in front of a started job.
    job = queue_.front().get();
    if (!job->started) {
      job->started = true;
      if (job->urgent) --urgent_waiting_;
    }
  }
  const int table = static_cast<int>(job->first_table + job->j);
  RowCache& cache = *caches_[table];
  const uint64_t table_rows = geometry_.table_rows[table];
  // The slots of the latest request stay valid until the next one (row_table.h); read-ahead,
  // which runs beside the request thread, leaves the one before it alone as well.
  const uint32_t protect = last_seq > 1 ? static_cast<uint32_t>(last_seq - 1) : 1u;
  ResolvedJob* resolved = nullptr;
  if (table == 0) {
    if (job->at == 0) {
      resolved = AcquireResolvedJob(&job->ring_index);
      job->published = true;
      for (int64_t p = 0; p < job->positions; ++p) {
        std::memcpy(resolved->ids.data() + static_cast<size_t>(p) * cols_,
                    job->ids.data() + static_cast<size_t>(p) * job->k * cols_,
                    sizeof(int64_t) * cols_);
      }
    } else if (job->published) {
      resolved = ring_[job->ring_index].get();
    }
  }
  const uint32_t stamp =
      resolved ? RowCache::kPinned : static_cast<uint32_t>(std::max<int64_t>(last_seq, 1));
  std::vector<RowRead> miss, pending;
  cache.SetProtect(protect);
  const int64_t end = std::min(job->positions, job->at + kReadaheadPositions);
  uint64_t dropped = 0;
  for (int64_t p = job->at; p < end; ++p) {
    const int64_t* ids = job->ids.data() + (static_cast<size_t>(p) * job->k + job->j) * cols_;
    for (int col = 0; col < cols_; ++col) {
      const uint64_t row = static_cast<uint64_t>(ids[col]);
      uint32_t slot = RowCache::kNoSlot;
      if (row < table_rows) {
        bool is_miss, is_pending;
        slot = cache.Resolve(row, stamp, true, &is_miss, &is_pending);
        if (slot == RowCache::kNoSlot) {
          ++dropped;
        } else if (is_miss) {
          miss.push_back({row, slot});
        } else if (is_pending) {
          pending.push_back({row, slot});
        }
      }
      if (resolved) {
        const size_t at = static_cast<size_t>(p) * cols_ + col;
        resolved->slots[at] = static_cast<int32_t>(slot);
        resolved->pinned[at] = slot != RowCache::kNoSlot;
        if (slot != RowCache::kNoSlot) ++pin_count_[row];
      }
    }
  }
  readahead_rows_.fetch_add(static_cast<uint64_t>(end - job->at) * cols_,
                            std::memory_order_relaxed);
  readahead_reads_.fetch_add(miss.size(), std::memory_order_relaxed);
  if (dropped) readahead_dropped_.fetch_add(dropped, std::memory_order_relaxed);

  std::vector<uint32_t> failed;
  auto read = [&](const std::vector<RowRead>& rows) {
    std::vector<std::vector<RowRead>> by_dir(n_dirs_);
    for (const RowRead& m : rows) by_dir[(m.row / rows_per_object_) % n_dirs_].push_back(m);
    for (size_t d = 0; d < n_dirs_; ++d) {
      if (!by_dir[d].empty()) ReadTier(table, n_dirs_ + d, by_dir[d], &failed);
    }
  };
  read(miss);
  // A published slot is used without a look at its loading mark.
  std::vector<RowRead> takeover;
  const auto deadline = std::chrono::steady_clock::now() + kPendingWait;
  for (const RowRead& r : pending) {
    if (!cache.WaitLoaded(r.slot, deadline)) takeover.push_back(r);
  }
  if (!takeover.empty()) read(takeover);

  if (resolved) {
    if (!failed.empty()) {
      for (int64_t p = job->at; p < end; ++p) {
        int32_t* slots = resolved->slots.data() + static_cast<size_t>(p) * cols_;
        for (int col = 0; col < cols_; ++col) {
          if (std::find(failed.begin(), failed.end(), static_cast<uint32_t>(slots[col])) !=
              failed.end()) {
            slots[col] = static_cast<int32_t>(RowCache::kNoSlot);
          }
        }
      }
    }
    resolved->positions = end;
    PublishResolved(job->ring_index, job->at, end);
  }
  job->at = end;
  if (job->at >= job->positions) {
    job->at = 0;
    if (++job->j >= std::min<int64_t>(job->k, config_.readahead_tables)) {
      std::lock_guard<std::mutex> lock(queue_mu_);
      queue_.pop_front();
    }
  }
  return true;
}

RowTableStats Store::Stats() const {
  RowTableStats s;
  s.requests = requests_.load(std::memory_order_relaxed);
  s.lookups = lookups_.load(std::memory_order_relaxed);
  s.misses = misses_.load(std::memory_order_relaxed);
  s.readahead_hits = readahead_hits_.load(std::memory_order_relaxed);
  s.readahead_expired = readahead_expired_.load(std::memory_order_relaxed);
  s.readahead_rows = readahead_rows_.load(std::memory_order_relaxed);
  s.readahead_reads = readahead_reads_.load(std::memory_order_relaxed);
  s.readahead_dropped = readahead_dropped_.load(std::memory_order_relaxed);
  s.prefetch_rejected = prefetch_rejected_.load(std::memory_order_relaxed);
  s.invalid_ids = invalid_ids_.load(std::memory_order_relaxed);
  s.failed_reads = failed_reads_.load(std::memory_order_relaxed);
  s.bad_requests = bad_requests_.load(std::memory_order_relaxed);
  {
    std::lock_guard<std::mutex> lock(queue_mu_);
    s.readahead_queued = queue_.size();
  }
  return s;
}

}  // namespace

std::unique_ptr<RowTableStore> RowTableStore::Open(const RowTableConfig& config,
                                                   std::string* error) {
  std::string local;
  if (!error) error = &local;
  auto store = std::make_unique<Store>();
  if (!store->Init(config, error)) return nullptr;
  return store;
}

}  // namespace mori::umbp
