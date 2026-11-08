# Less-covered Mooncake and Linux investigations

Investigated on 2026-11-04 against Mooncake commit `e5ef0e427a49cd2f8ad5b4356b09435095030439`. Selected Linux v6.12 source was also inspected. This note records candidates and source evidence, not completed performance experiments or independently reproduced production failures.

## Recommendation

For the Linux term project, investigate the SSD staging arena's huge-page policy. It has a direct connection to kernel page pinning and registered-buffer metadata, and it can be tested without GPUs or RDMA. The possible benefit is unmeasured.

For a concrete correctness investigation, test whether a slow load can publish a staging buffer whose retention deadline has already expired. Source establishes the timing sequence; an end-to-end failure still needs a reproducer. This is primarily an application lifetime problem exposed by I/O and scheduling delays, not evidence of a Linux kernel defect.

## A. Does an older huge-page workaround prevent modern kernel optimizations?

### Source evidence

- [FileStorage construction](https://github.com/kvcache-ai/Mooncake/blob/e5ef0e427a49cd2f8ad5b4356b09435095030439/mooncake-store/src/file_storage.cpp#L42) creates the aligned staging allocator without selecting its huge-page option.
- [AlignedClientBufferAllocator](https://github.com/kvcache-ai/Mooncake/blob/e5ef0e427a49cd2f8ad5b4356b09435095030439/mooncake-store/include/aligned_client_buffer.h#L29) defaults that option to false. Its ordinary POSIX allocation path uses `posix_memalign` and touches the entire allocation with `memset`.
- [register_global_buffer](https://github.com/kvcache-ai/Mooncake/blob/e5ef0e427a49cd2f8ad5b4356b09435095030439/mooncake-store/src/uring_file.cpp#L979) then applies `MADV_NOHUGEPAGE`. Its comment explains a Linux 5.15 long-term-pinning workaround. That comment is not proof that every newer kernel requires the workaround.
- [Linux v6.12 registration](https://github.com/torvalds/linux/blob/v6.12/io_uring/rsrc.c#L953) pins the supplied pages, invokes `io_try_coalesce_buffer`, and allocates the registration's `bvec` array using the resulting descriptor count. When the huge-page layout meets its conditions, it uses fewer descriptors and records the larger folio shift.

The hypothesis is that deliberately allocating a suitable huge-page-backed staging arena on newer kernels can reduce registration metadata and some CPU work. Merely deleting `MADV_NOHUGEPAGE` does not establish this: THP policy, alignment, and first-touch timing affect whether huge pages exist. Applying `MADV_NOHUGEPAGE` after allocation also does not by itself prove that already-present huge pages were split. Verify actual mappings.

On a 4 KiB-base-page system with uniform 2 MiB huge pages, there are 512 base pages per huge page. This gives a possible 512-fold difference in descriptor count for the same payload after successful coalescing. It is not a prediction of a 512-fold speedup, and it is not necessarily the reduction in all registration costs. The kernel initially obtains page references before coalescing them.

### Related work and remaining distinction

[PR #5151](https://github.com/kvcache-ai/Mooncake/pull/5151) requests THP for NUMA-segmented global Store memory. [PR #4564](https://github.com/kvcache-ai/Mooncake/pull/4564) concerns EFA memory-registration budgeting. These demonstrate related work on huge pages, but they do not establish the benefit of changing the SSD staging arena's io_uring registration policy.

[PR #4788](https://github.com/kvcache-ai/Mooncake/pull/4788) already proposes sharing one registration across rings. Include that design as a comparison. Otherwise, a large metadata reduction caused by fixing repeated registrations could be mistakenly credited to huge pages.

Targeted issue/PR searches for THP, huge pages, io_uring, and MADV_NOHUGEPAGE did not find a dedicated comparison of this staging policy on modern kernels. Search coverage is incomplete and indexed text can lag. This is a less-covered question, not a proven original discovery.

### Experiment and rejection conditions

Use an anonymous, suitably aligned 32–256 MiB arena initially. Compare base pages with verified huge-page backing. Record kernel version, architecture, base page size, THP configuration, locked-memory limits, registration result, and mapping information from `/proc/self/smaps`.

Measure registration CPU and wall time. Instrument the selected kernel version to record `io_mapped_ubuf::nr_bvecs` after coalescing. Measure registration metadata allocations and steady-state read CPU separately. Vary the number of independent rings, then compare against shared registration where supported. Keep direct I/O mode, useful bytes, and queue depth constant.

Count allocation and compaction costs in the end-to-end result. Reject the performance hypothesis if descriptor savings are small, registration is infrequent enough to be irrelevant, or huge-page allocation introduces worse delays or failure behavior. Favor an existing suitable huge-page allocation method before inventing a new kernel mechanism.

## B. A staging buffer can reach publication with an old deadline

### Source evidence

In the inspected source:

1. [AllocateBatch](https://github.com/kvcache-ai/Mooncake/blob/e5ef0e427a49cd2f8ad5b4356b09435095030439/mooncake-store/src/file_storage.cpp#L1421) computes a deadline using the time before allocation and stores it in the new batch.
2. [LoadBatch](https://github.com/kvcache-ai/Mooncake/blob/e5ef0e427a49cd2f8ad5b4356b09435095030439/mooncake-store/src/file_storage.cpp#L230) then performs the disk load.
3. [BatchGet](https://github.com/kvcache-ai/Mooncake/blob/e5ef0e427a49cd2f8ad5b4356b09435095030439/mooncake-store/src/file_storage.cpp#L329) publishes the batch in the GC table and returns numeric pointers and a batch ID. The return object does not carry shared ownership of the allocation.
4. [Periodic GC](https://github.com/kvcache-ai/Mooncake/blob/e5ef0e427a49cd2f8ad5b4356b09435095030439/mooncake-store/src/file_storage.cpp#L1497), and an eager GC pass during allocation pressure, erase entries at their deadline. Erasing the last shared owner releases the allocation back to the staging pool.

The configured default retention period is 5000 ms. A load taking longer than its retention period can therefore publish an already-expired entry. A later GC pass can release it before a remote consumer finishes reading the returned pointer. The important failure would be reuse of still-needed bytes, not merely a slow response. A local path returning an owning `LocalBatchResult` is different and should be a control case.

### What nearby proposals do and do not resolve

- [PR #4795](https://github.com/kvcache-ai/Mooncake/pull/4795) includes a newer adjustment that starts the retention period after waiting for allocation. Disk loading still follows allocation; that adjustment alone does not give a fresh retention period at publication.
- [PR #2357](https://github.com/kvcache-ai/Mooncake/pull/2357) changes shared staging and alias lifetimes. In the downloaded patch, the leader's deadline is computed before `LoadBatch`; aliases receive a later deadline. The slow-load case deserves an independent test rather than assuming request sharing fixes it.
- [PR #5197](https://github.com/kvcache-ai/Mooncake/pull/5197) checks the master's object lease on LOCAL_DISK reads. That is distinct from this local staging-allocation retention period.

Searches for staging expiration and lease/load timing did not identify a dedicated report establishing this exact slow-load failure. This remains a source-derived candidate until tested. In particular, do not claim it explains [issue #4746](https://github.com/kvcache-ai/Mooncake/issues/4746), the reported SSD-enabled hit-rate regression; that report lacks the data needed to make the connection.

### Deterministic reproducer design

Use the existing FileStorage test fixture with a delayed storage-backend implementation. Choose a small arena that holds one large batch but not two. Set retention to 50 ms and delay one successful disk load beyond 100 ms. Do not start a remote copy yet. After BatchGet returns, request another allocation large enough to invoke eager GC. Check whether the first batch remains owned and whether its bytes can be reused before ReleaseBuffer.

The test should fail on premature reuse, not depend on winning a race with the periodic GC thread. Add controls for an immediate load, explicit ReleaseBuffer, the local owning-result path, and ranged remote reads. Repeat against the relevant proposed fixes. Only then change deadline placement or introduce explicit transfer ownership.

Linux I/O queueing, reclaim, page pinning, or CPU scheduling can consume this time budget. A controlled backend delay proves the lifetime mechanism; a separate Linux tracing experiment is required to attribute real delays to any kernel mechanism. Increasing a timeout alone does not establish safe ownership for arbitrarily stalled transfers.

## Candidates excluded because work already exists

- Size limits and repeated buffer registration: #4788 and #4862.
- Buffer pins surviving FileStorage teardown or stale registrations after address reuse: later commits in #4788 explicitly add teardown and generation tracking.
- Cross-bucket reads and whole-group waits: #4995 and #5204.
- Synchronous physical-usage scans holding the bucket lock: the newer #5020 proposal already includes a background scanner.
- Shared-arena allocation exhaustion: #4758 and #4795.
- Wrong locality for untouched RDMA memory: #4322 already explains the order of locality detection versus registration. Repeating that explanation would not be a new diagnosis.

## Execution status

No issue, PR, or external message was posted. The Mooncake checkout was not changed. Candidate A is an unmeasured performance hypothesis; Candidate B has source evidence for the deadline ordering but has not been reproduced in the complete application.

The UTM Linux VM was initially stopped. A brief attempt to use it found that the QEMU guest agent is unavailable, so guest command execution was not possible through utmctl. A graceful shutdown was requested and the VM was verified stopped again. No guest benchmark was run. These candidates are suitable next experiments, not completed optimizations.
