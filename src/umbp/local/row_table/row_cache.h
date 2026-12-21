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

// The row cache of one table: which row is in which slot.
//
// 8-way set associative, LRU order inside a set (way 0 = most recent).  Private
// to a process, or one cache in POSIX shared memory for every process of the
// node ("sharers", told apart by an index below kRowTableMaxSharers): a row any
// of them has read is a hit for all.
//
// What keeps a slot from being reused while a GPU still gathers from it: every
// entry carries, per sharer, the stamp (request sequence number) of that
// sharer's last use, and every sharer publishes a protect mark; an entry is in
// use by a sharer while its stamp is at or above that sharer's mark.  A set
// whose entries are all in use hands a request one of the sharer's overflow
// slots instead (uncached, valid for that request).
//
// Shared state is guarded per set by a spin lock.  A slot whose row is still
// being read is marked in `loading`; a sharer that hits such an entry waits for
// the mark to clear before it acknowledges its request.  Locks and marks carry
// their owner, so a sharer that restarts after dying mid-request can release
// what its previous life held (Recover).

#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <set>
#include <string>

#include "umbp/local/row_table/row_table.h"

namespace mori::umbp::row_table {

inline void CpuRelax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#endif
}

class RowCache {
 public:
  static constexpr int kWays = 8;
  static constexpr uint32_t kNoSlot = 0xFFFFFFFFu;
  // Stamp of an entry a read-ahead holds: in use whatever the protect mark.
  static constexpr uint32_t kPinned = 0xFFFFFFFFu;

  RowCache() = default;
  RowCache(const RowCache&) = delete;
  RowCache& operator=(const RowCache&) = delete;
  ~RowCache() { Close(); }

  // cache_rows: LRU slots (rounded down to whole sets); overflow_rows: per
  // sharer.  shared_name empty = private.  `identity` must be equal for the
  // processes that may share (table id and geometry); a segment left behind
  // under the same name by something else is refused, not reused.
  bool Init(uint64_t cache_rows, uint64_t overflow_rows, int sharer, const std::string& shared_name,
            int table, size_t row_bytes, size_t aux_bytes, uint64_t identity, std::string* error) {
    sets_ = std::max<uint64_t>(1, cache_rows / kWays);
    cache_rows_ = sets_ * kWays;
    overflow_ = overflow_rows;
    shared_ = !shared_name.empty();
    sharer_ = shared_ ? sharer : 0;
    row_bytes_ = row_bytes;
    aux_bytes_ = aux_bytes;
    if (slots() >= kNoSlot / 2) {  // slot numbers travel as int32
      *error = "row cache: " + std::to_string(slots()) + " slots do not fit a 32-bit slot number";
      return false;
    }
    const size_t off_lock = 4096;
    const size_t off_loading = off_lock + sets_;
    const size_t off_entries = (off_loading + cache_rows_ + 63) / 64 * 64;
    meta_bytes_ = RoundHuge(off_entries + cache_rows_ * sizeof(Entry));
    rows_bytes_ = RoundHuge(slots() * row_bytes_);
    aux_map_bytes_ = aux_bytes_ ? RoundHuge(slots() * aux_bytes_) : 0;
    static const char* const kPart[3] = {"m", "r", "a"};
    for (int i = 0; i < 3; ++i) {
      names_[i] = shared_ ? "/umbp_rowtable_" + shared_name + "_t" + std::to_string(table) + kPart[i]
                          : std::string();
    }
    // Two stores of one process under one index pass the pid check below and would release
    // each other's locks and stamps.
    if (shared_) {
      const std::string key = names_[0] + "#" + std::to_string(sharer_);
      if (!HeldInProcess(key, true)) {
        *error = "shared row cache " + names_[0] + ": sharer index " + std::to_string(sharer_) +
                 " is already open in this process";
        return false;
      }
      held_key_ = key;
    }

    char* meta = static_cast<char*>(Map(names_[0], meta_bytes_, &created_, error));
    if (!meta) return false;
    meta_ = meta;
    hdr_ = reinterpret_cast<Header*>(meta);
    lock_ = reinterpret_cast<std::atomic<uint8_t>*>(meta + off_lock);
    loading_ = reinterpret_cast<std::atomic<uint8_t>*>(meta + off_loading);
    entries_ = reinterpret_cast<Entry*>(meta + off_entries);

    if (created_) {
      for (uint64_t i = 0; i < cache_rows_; ++i) entries_[i].slot = static_cast<uint32_t>(i);
      for (auto& mark : hdr_->protect) mark.store(1);
      hdr_->sets = sets_;
      hdr_->overflow = overflow_;
      hdr_->row_bytes = row_bytes_;
      hdr_->aux_bytes = aux_bytes_;
      hdr_->identity = identity;
      hdr_->pid[sharer_].store(static_cast<int32_t>(getpid()));
    } else {
      // The creating process fills the header in, then maps the row areas.
      for (int i = 0; i < 600000 && !hdr_->ready.load(std::memory_order_acquire); ++i) usleep(1000);
      if (!hdr_->ready.load(std::memory_order_acquire)) {
        *error = "shared row cache " + names_[0] +
                 " was never finished by its creator; remove it from /dev/shm";
        return false;
      }
      if (hdr_->sets != sets_ || hdr_->overflow != overflow_ || hdr_->row_bytes != row_bytes_ ||
          hdr_->aux_bytes != aux_bytes_ || hdr_->identity != identity) {
        *error = "shared row cache " + names_[0] +
                 " belongs to a different table or configuration (a stale segment under "
                 "/dev/shm, or sharers that disagree on cache_rows / max_positions / cols)";
        return false;
      }
      // Two live processes under one index would release each other's locks. Two processes
      // that both find the index free race on the compare-exchange; only one of them wins.
      const int32_t self = static_cast<int32_t>(getpid());
      int32_t holder = hdr_->pid[sharer_].load();
      if (holder != self &&
          (Alive(holder) || !hdr_->pid[sharer_].compare_exchange_strong(holder, self))) {
        *error = "shared row cache " + names_[0] + ": sharer index " + std::to_string(sharer_) +
                 " is already held by process " + std::to_string(holder);
        return false;
      }
    }
    owner_ = true;
    bool ignored = false;
    rows_ = static_cast<char*>(Map(names_[1], rows_bytes_, &ignored, error));
    if (!rows_) return false;
    if (aux_bytes_) {
      aux_ = static_cast<char*>(Map(names_[2], aux_map_bytes_, &ignored, error));
      if (!aux_) return false;
    }
    if (created_) {
      hdr_->ready.store(1, std::memory_order_release);
    } else {
      Recover();
    }
    return true;
  }

  // An orderly exit: nothing this sharer stamped stays in use (every stamp is
  // below the mark; pins must be gone already), and the shared memory objects
  // are removed with the last sharer.  A cache left behind by a process that
  // died is taken over by Recover() when its index is opened again.
  void Release() {
    if (owner_ && hdr_) {
      hdr_->protect[sharer_].store(kPinned, std::memory_order_release);
      hdr_->pid[sharer_].store(0);
      owner_ = false;
      bool others = false;
      for (int r = 0; r < kRowTableMaxSharers; ++r) others |= Alive(hdr_->pid[r].load());
      if (!others) Unlink();
    }
    Close();
  }

  void Close() {
    if (hdr_) {
      if (owner_) hdr_->pid[sharer_].store(0);
      // Created here and never finished: nobody can use it, and a later open
      // would wait for it.
      if (created_ && !hdr_->ready.load(std::memory_order_acquire)) Unlink();
    }
    owner_ = false;
    hdr_ = nullptr;
    if (meta_) munmap(meta_, meta_bytes_);
    if (rows_) munmap(rows_, rows_bytes_);
    if (aux_) munmap(aux_, aux_map_bytes_);
    meta_ = rows_ = aux_ = nullptr;
    if (!held_key_.empty()) HeldInProcess(held_key_, false);
    held_key_.clear();
  }

  char* rows() const { return rows_; }
  char* aux() const { return aux_; }
  size_t rows_bytes() const { return rows_bytes_; }
  size_t aux_map_bytes() const { return aux_map_bytes_; }
  uint64_t cache_rows() const { return cache_rows_; }
  uint64_t slots() const { return cache_rows_ + (shared_ ? kRowTableMaxSharers : 1) * overflow_; }
  char* row_at(uint32_t slot) const { return rows_ + static_cast<size_t>(slot) * row_bytes_; }
  char* aux_at(uint32_t slot) const { return aux_ + static_cast<size_t>(slot) * aux_bytes_; }

  // Once per request, before its Resolve calls (not per row: the marks of all
  // sharers are on one cache line).
  void SetProtect(uint32_t protect_from) {
    hdr_->protect[sharer_].store(protect_from, std::memory_order_release);
  }

  // Slot of `row`, stamped `stamp` for this sharer.  *miss: the caller must
  // read the row into the slot and then call Loaded() or Failed().  *pending:
  // the slot's bytes are not there (another reader is filling it, or a read of
  // it failed); WaitLoaded() before the slot is used.  With no evictable entry
  // in the set a request gets an overflow slot (always a miss) and a read-ahead
  // (`readahead`) gets kNoSlot.
  uint32_t Resolve(uint64_t row, uint32_t stamp, bool readahead, bool* miss, bool* pending) {
    *pending = false;
    const uint64_t key = row + 1;
    const uint64_t set = SetOf(row);
    LockSet(set);
    Entry* way = &entries_[set * kWays];
    int i = 0;
    while (i < kWays && way[i].key != key) ++i;
    uint32_t slot;
    if (i < kWays) {
      Entry hit = way[i];
      hit.stamp[sharer_] = std::max(hit.stamp[sharer_], stamp);
      std::memmove(way + 1, way, sizeof(Entry) * i);
      way[0] = hit;
      *miss = false;
      *pending = loading_[hit.slot].load(std::memory_order_acquire) != 0;
      slot = hit.slot;
    } else {
      *miss = true;
      int victim = kWays - 1;
      for (; victim >= 0 && way[victim].key != 0; --victim) {
        if (!InUse(way[victim])) break;
      }
      if (victim < 0) {
        slot = readahead
                   ? kNoSlot
                   : static_cast<uint32_t>(
                         cache_rows_ + sharer_ * overflow_ +
                         overflow_next_.fetch_add(1, std::memory_order_relaxed) % overflow_);
      } else {
        Entry fresh{};
        fresh.key = key;
        fresh.slot = way[victim].slot;
        fresh.stamp[sharer_] = stamp;
        loading_[fresh.slot].store(Owner(), std::memory_order_release);
        std::memmove(way + 1, way, sizeof(Entry) * victim);
        way[0] = fresh;
        slot = fresh.slot;
      }
    }
    UnlockSet(set);
    return slot;
  }

  void PrefetchSet(uint64_t row) const {
    const uint64_t set = SetOf(row);
    const char* p = reinterpret_cast<const char*>(&entries_[set * kWays]);
    for (size_t i = 0; i < kWays * sizeof(Entry); i += 64) __builtin_prefetch(p + i, 1);
    __builtin_prefetch(&lock_[set], 1);
  }

  // An entry this sharer pinned goes back to the ordinary rule, as last used by
  // `stamp`, or by the request after the latest one seen under the set lock
  // (`latest`, if given) if that is later: a request that resolved the pinned
  // entry left no stamp of its own on it, and it took the same lock after
  // publishing its sequence number.
  void Unpin(uint64_t row, uint32_t stamp, const std::atomic<int64_t>* latest = nullptr) {
    const uint64_t key = row + 1;
    const uint64_t set = SetOf(row);
    LockSet(set);
    if (latest) {
      stamp = std::max(stamp, static_cast<uint32_t>(latest->load(std::memory_order_acquire) + 1));
    }
    Entry* way = &entries_[set * kWays];
    for (int i = 0; i < kWays; ++i) {
      if (way[i].key == key && way[i].stamp[sharer_] == kPinned) way[i].stamp[sharer_] = stamp;
    }
    UnlockSet(set);
  }

  // The reader of `slot` is done: its bytes are there, or (Failed) they are not
  // and whoever needs the row reads it again.  A failed entry keeps its stamps:
  // the sharers that were handed the slot still own it until their requests end.
  void Loaded(uint32_t slot) {
    if (slot < cache_rows_) loading_[slot].store(0, std::memory_order_release);
  }
  void Failed(uint32_t slot) {
    if (slot < cache_rows_) loading_[slot].store(kFailedMark, std::memory_order_release);
  }

  // True once the bytes of `slot` are there.  False when its read failed, or
  // when it is still not done at `deadline`: its reader is gone or stuck, and
  // the caller reads the row itself.
  bool WaitLoaded(uint32_t slot, std::chrono::steady_clock::time_point deadline) const {
    if (slot >= cache_rows_) return true;
    for (uint32_t spins = 0;; ++spins) {
      const uint8_t mark = loading_[slot].load(std::memory_order_acquire);
      if (mark == 0) return true;
      if (mark == kFailedMark) return false;
      if ((spins & 4095) == 4095 && std::chrono::steady_clock::now() > deadline) return false;
      CpuRelax();
    }
  }

 private:
  struct Entry {
    uint64_t key;  // row + 1; 0 = empty
    uint32_t slot;
    uint32_t pad;
    uint32_t stamp[kRowTableMaxSharers];
  };
  static_assert(sizeof(Entry) == 32, "a set is four cache lines");

  struct Header {
    std::atomic<uint32_t> ready;
    uint32_t pad;
    uint64_t sets;
    uint64_t overflow;
    uint64_t row_bytes;
    uint64_t aux_bytes;
    uint64_t identity;
    std::atomic<uint32_t> protect[kRowTableMaxSharers];
    std::atomic<int32_t> pid[kRowTableMaxSharers];  // process holding the sharer index; 0 = none
  };

  // loading_ values: 0 = loaded, 1..kRowTableMaxSharers = being read by that
  // sharer (Owner()), kFailedMark = the last read of the slot failed.
  static constexpr uint8_t kFailedMark = 0xFF;

  static size_t RoundHuge(size_t bytes) {
    const size_t huge = size_t{2} << 20;
    return (bytes + huge - 1) / huge * huge;
  }

  static bool Alive(int32_t pid) { return pid != 0 && (kill(pid, 0) == 0 || errno == EPERM); }

  void Unlink() {
    for (auto& name : names_) {
      if (!name.empty()) shm_unlink(name.c_str());
    }
  }

  // Zeroed memory of RoundHuge'd `bytes`: anonymous on transparent huge pages
  // when `name` is empty, else the POSIX shared memory object `name`, created
  // (*created) or joined.
  static void* Map(const std::string& name, size_t bytes, bool* created, std::string* error) {
    if (name.empty()) {
      void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (p == MAP_FAILED) {
        *error = "row cache: mmap of " + std::to_string(bytes) + "B failed: " + strerror(errno);
        return nullptr;
      }
      // With 4 KiB pages every random row the GPU gathers is an address
      // translation miss on the device side.
      madvise(p, bytes, MADV_HUGEPAGE);
      std::memset(p, 0, bytes);
      *created = true;
      return p;
    }
    int fd = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    *created = fd >= 0;
    if (fd >= 0) {
      // Allocated now: a /dev/shm too small for the cache must fail here, not
      // as a bus error at the first row written past its end.
      const int rc = posix_fallocate(fd, 0, static_cast<off_t>(bytes));
      if (rc != 0) {
        *error = "row cache: cannot allocate " + std::to_string(bytes) + "B for " + name +
                 " in /dev/shm: " + strerror(rc);
        close(fd);
        shm_unlink(name.c_str());
        *created = false;
        return nullptr;
      }
    } else {
      fd = shm_open(name.c_str(), O_RDWR, 0600);
      if (fd < 0) {
        *error = "row cache: cannot open " + name + ": " + strerror(errno);
        return nullptr;
      }
      struct stat st {};
      // The creating process sizes it right after creating it.
      for (int i = 0; i < 10000; ++i) {
        if (fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) >= bytes) break;
        usleep(1000);
      }
      if (static_cast<size_t>(st.st_size) != bytes) {
        *error = "row cache: " + name + " is " + std::to_string(st.st_size) + "B, expected " +
                 std::to_string(bytes) +
                 "B (a stale segment under /dev/shm, or sharers with different settings)";
        close(fd);
        return nullptr;
      }
    }
    // Populated up front: a first touch during a request is a page fault in the
    // middle of a read with a sub-millisecond deadline.
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
      *error = "row cache: mmap of " + name + " failed: " + strerror(errno);
      if (*created) shm_unlink(name.c_str());
      *created = false;
      return nullptr;
    }
    return p;
  }

  uint64_t SetOf(uint64_t row) const { return (row * 0x9E3779B97F4A7C15ull) % sets_; }
  uint8_t Owner() const { return static_cast<uint8_t>(sharer_ + 1); }

  // A holder that died with the lock (its process is gone) is not waited for.
  void LockSet(uint64_t set) {
    for (uint32_t spins = 1;; ++spins) {
      uint8_t holder = 0;
      if (lock_[set].compare_exchange_weak(holder, Owner(), std::memory_order_acquire,
                                           std::memory_order_relaxed)) {
        return;
      }
      if ((spins & 0xFFFFF) == 0 && holder >= 1 && holder <= kRowTableMaxSharers &&
          holder != Owner() && !Alive(hdr_->pid[holder - 1].load())) {
        if (lock_[set].compare_exchange_strong(holder, Owner(), std::memory_order_acquire)) return;
      }
      CpuRelax();
    }
  }
  void UnlockSet(uint64_t set) { lock_[set].store(0, std::memory_order_release); }

  // Not to be given to another row: a sharer still uses it, or it is being read.
  bool InUse(const Entry& e) const {
    bool in_use = false;
    for (int r = 0; r < kRowTableMaxSharers; ++r) {
      in_use |= e.stamp[r] >= hdr_->protect[r].load(std::memory_order_relaxed);
    }
    const uint8_t mark = loading_[e.slot].load(std::memory_order_relaxed);
    return in_use || (mark != 0 && mark != kFailedMark);
  }

  // The shared indexes this process has open (claim = true adds `key`, false removes it).
  static bool HeldInProcess(const std::string& key, bool claim) {
    static std::mutex mu;
    static std::set<std::string> held;
    std::lock_guard<std::mutex> lock(mu);
    if (claim) return held.insert(key).second;
    held.erase(key);
    return true;
  }

  // This sharer index joins an existing cache: whatever an earlier process with
  // the same index left behind is released.  Its locks first (it cannot hold
  // them any more), then per set its stamps -- its sequence numbers start over,
  // so old ones would read as in use for ever -- and the rows it never finished
  // reading, which become failed reads for whoever was handed their slots.
  // Only this index: what a dead process left under another index stays until
  // that index is opened again (its set locks are taken over by LockSet).
  void Recover() {
    for (uint64_t set = 0; set < sets_; ++set) {
      uint8_t mine = Owner();
      lock_[set].compare_exchange_strong(mine, 0, std::memory_order_acq_rel);
    }
    hdr_->protect[sharer_].store(1, std::memory_order_release);
    for (uint64_t set = 0; set < sets_; ++set) {
      LockSet(set);
      Entry* way = &entries_[set * kWays];
      for (int i = 0; i < kWays; ++i) {
        way[i].stamp[sharer_] = 0;
        uint8_t mine = Owner();
        loading_[way[i].slot].compare_exchange_strong(mine, kFailedMark,
                                                      std::memory_order_acq_rel);
      }
      UnlockSet(set);
    }
  }

  uint64_t sets_ = 1, cache_rows_ = 0, overflow_ = 0;
  int sharer_ = 0;
  bool shared_ = false;
  bool created_ = false;  // this process created the cache (always, when private)
  bool owner_ = false;    // holds hdr_->pid[sharer_]
  size_t row_bytes_ = 0, aux_bytes_ = 0;
  size_t meta_bytes_ = 0, rows_bytes_ = 0, aux_map_bytes_ = 0;
  char* meta_ = nullptr;
  Header* hdr_ = nullptr;
  std::atomic<uint8_t>* lock_ = nullptr;     // [sets]: 0 or the holder's Owner()
  std::atomic<uint8_t>* loading_ = nullptr;  // [cache_rows]
  Entry* entries_ = nullptr;                 // [cache_rows]
  char* rows_ = nullptr;
  char* aux_ = nullptr;
  std::string names_[3];
  std::string held_key_;  // this cache's entry in HeldInProcess
  std::atomic<uint64_t> overflow_next_{0};
};

}  // namespace mori::umbp::row_table
