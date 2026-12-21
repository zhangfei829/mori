# Row tables on SSD

`umbp/local/row_table/row_table.h` — `RowTableWriter`, `RowTableStore`;
Python: `mori.umbp.UMBPRowTableWriter`, `UMBPRowTableStore`.

## What it is for

A lookup table whose rows a GPU kernel gathers at random, and which is too
large to justify host memory: hashed n-gram embedding tables are the case it
was built for (two tables of ~90 GiB each per model, ~264-byte rows, a few
hundred rows per decode step and tens of thousands per prefill batch).

Kept in DRAM, such a table costs its full size on every node although a forward
pass touches a few MiB of it. Kept on SSD and read on demand, it costs a row
cache of a few GiB — if the rows arrive in time. "In time" is the hard part:
the first table is needed well under a millisecond after its row ids are
known.

The UMBP key-value client is the wrong shape for this: its unit is an object of
megabytes addressed by a string key, moved between tiers by policy. Here the
unit is a row of a few hundred bytes addressed by an integer, the set of rows
is fixed, and the request comes from a GPU kernel. The row table reuses the
layers below the client — the SSD tier's segment log and its ranged batch reads
— and adds what is specific to rows.

## On disk

`RowTableWriter` packs rows (`row_bytes` of payload + `aux_bytes` of side data)
into SSD-tier objects of `rows_per_object` whole rows (default: 4 MiB objects),
key `L<table>o<object>`, object `o` in directory `o % n_dirs`. A manifest object
in every directory (`rowtable.manifest`) records row sizes, rows per object, the
number of directories and this directory's position, rows per table, and a
random table id.

The table is written once. Stores open it with `SSDAccessMode::ReadOnly`
(below); nothing in the directories changes afterwards.

## The store

One `RowTableStore` per process (per GPU). Per table it owns a row cache:
payload `[slots, row_bytes]` and side data `[slots, aux_bytes]` in host memory,
registered with the GPU runtime (a private cache asks for 2 MiB pages with
`MADV_HUGEPAGE`; a shared one lives in `/dev/shm` and gets the page size of
that mount, 4 KiB unless tmpfs huge pages are enabled), so the kernel that gathered
rows from the whole table by row id gathers them from the cache by slot number
— same layout, different index.

### Request path

No host call sits on the request path. The requester (a GPU kernel) writes ids
and a sequence number into pinned host memory; the store's request thread polls
the sequence number, resolves every id to a slot, reads the missing rows, writes
the slots and acknowledges per table; the requester polls the acknowledgement
and gathers. See the protocol in `row_table.h`.

A request names several tables at once (`k`), and can ask for only the first
`tables_wanted` of them to be read: a caller that learns its ids early posts
them once for the table with the short deadline and again, with the forward
pass, for all of them — by then the first table is a cache hit.

### Row cache

8-way set associative, LRU inside a set, 32-byte entries (a set is four cache
lines). Resolving takes a per-set spin lock, so the reader threads resolve
slices of one request in parallel.

A slot must not be reused while a GPU still gathers from it. Every entry carries
the sequence number of its last use; the store publishes a protect mark per
request; entries at or above the mark are not evicted. A set with no evictable
entry gives the request an overflow slot instead (uncached, per request), so a
request is never refused.

`shared_name` puts the caches in POSIX shared memory: every process of the node
that opens the same table under that name maps one cache. Rows are the same for
every process, the processes of a tensor- or expert-parallel model ask for
overlapping rows, and one shared cache of N× the size misses less than N
private ones. Stamps and protect marks are per sharer (at most
`kRowTableMaxSharers`); locks and in-flight marks carry their owner. A set
lock held by a dead process is taken over by the next one to need it, and a
row whose reader died is read by whoever waits for it (after `kPendingWait`).
Stamps and protect marks of a dead process are released only when a process
opens the same sharer index again; until then the rows it last used stay
unevictable. The last sharer to close removes the shared memory objects.

### Reads

Missed rows are grouped by directory; each directory has a reader thread with
its own SSD-tier instance (its own io_uring). A row is requested as the
4 KiB-aligned window around it, read with `ReadBatchRangesIntoPtr` into an
aligned staging buffer — the form the tier reads without a bounce buffer — and
copied to its slot.

What made the difference, in the order found:

| Change | Why |
|---|---|
| Aligned windows instead of exact row ranges | an unaligned range bounces through a per-range buffer inside the tier |
| `tier_io_threads = 1` | the tier started and joined its copy-out threads around every ranged read |
| Polling for completions (`UMBPIoConfig::poll_completions`) | a blocking wait sleeps once per batch of completions and wakes a scheduler latency later; for a few hundred 4 KiB reads that was most of the read |
| Reader threads that poll for work (`busy_poll`) | the same wake-up latency, in front of every read |
| One shared cache instead of one per process | fewer misses for the same memory |

### Read-ahead

Ids that are known before the forward pass that needs them — a request waiting
in a scheduler queue — are handed to `Prefetch()`. A separate thread, with SSD
tier instances of its own so that it never queues in front of a request, reads
their rows into the cache, pins them, and publishes the resolved slots per
position in a content-addressed table (two 64-bit hashes of the position's
ids). A large request finds its positions there and takes the slots without
touching the cache; this is what keeps a prefill batch of tens of thousands of
ids inside the deadline, where resolving alone would not fit.

The slots of the last 16 jobs are kept; reusing a job's ring entry retires
what it published. Positions repeat a lot across jobs (a position's ids hash
the last few tokens), so a position published again by a newer job is moved
over to that job: it then stays published as long as the newest job holding
its rows, not the first. A request that finds a position's ids under a retired
job counts it in `Stats().readahead_expired` and resolves it the ordinary way.

Jobs run in the order queued, except urgent ones (`Prefetch(..., urgent)`:
the ids the next request needs): they go behind the job in progress and the
urgent jobs before them, so a job for later never stands in front of one for
now. Urgent jobs have a queue bound of their own. The store logs its
`Stats()` when it is closed.

### Failing loudly

The SSD tier degrades silently in ways that cost 5–30× here, so `Open()`
checks instead of trusting:

- no io_uring for a tier (the ring did not fit in `RLIMIT_MEMLOCK`, or seccomp)
  → the tier reads one block at a time → `Open()` fails with the reason;
- a short self test per tier instance (one block, then 32 at once) must show
  the batch running in parallel;
- O_DIRECT refused by the filesystem → a warning: rows are then also held by
  the page cache.

At run time, ids outside their table, rows the tier could not deliver and
requests that do not fit are counted in `Stats()` and logged. An id outside its
table gets slot 0. A failed read does not hold the request back: it is still
acknowledged, its slot holds undefined bytes for that request, and the slot is
marked so that whoever is handed that row next reads it again. A caller that
cannot accept that checks `failed_reads` (and `invalid_ids`) in `Stats()`.

## SSD tier changes this needs

- `SSDAccessMode::ReadOnly`: opens a finished log without creating, truncating
  or reclaiming anything, probes O_DIRECT by reading, and refuses a directory
  with nothing to read. Several tiers — per thread and per process — hold one
  directory at once, on a mount they cannot write to.
- `UMBPIoConfig::poll_completions`: io_uring batch reads watch the completion
  ring from user space (bounded: a read slower than 2 ms falls back to a
  blocking wait). Off by default.

## Limits

- At most `kRowTableMaxSharers` (4) processes share one cache; the entry size
  is tied to it.
- Read-ahead publishes slots for table 0 only.
- A table is immutable; replacing it means writing a new one.
- A process that is killed cannot remove the shared memory objects
  (`/dev/shm/umbp_rowtable_<shared_name>_t<table>{m,r,a}`). They stay, with
  their rows, until a process opens the same table under the same name — which
  takes the cache over, warm — or until they are deleted by hand.
- Sharers must see each other's pids: liveness is `kill(pid, 0)`, so processes
  in different PID namespaces cannot share a cache. A creator that dies before
  the header is ready makes every joiner wait 10 minutes and then fail.
- Each cache is registered with the GPU runtime as one range. It is not
  counted against the host-registration limit of the DRAM tier, and the kernel
  may migrate its pages (compaction), which stalls the process's GPU queues.
- Stamps are the request sequence number cut to 32 bits: a store serves fewer
  than 2^32 requests.
- Each store keeps one core busy in its request thread, plus one per directory
  with `busy_poll`.
