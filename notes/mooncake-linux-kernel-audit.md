# Mooncake and Linux: source audit and term-project options

Investigated on 2026-11-04. Hardware available to the student: a Mac running Linux under UTM, without RDMA hardware.

This is a source audit and experiment design. No Mooncake performance experiments or Linux kernel modifications were performed. Measurements below belong to upstream contributors and have not been independently reproduced.

## Versions and evidence

Mooncake was inspected at commit `e5ef0e427a49cd2f8ad5b4356b09435095030439`, dated 2026-11-03. A read-only checkout is at `/tmp/mooncake-kernel-study-20261104`. Selected Linux v6.12 sources are at `/tmp/mooncake-linux-kernel-v6.12`. Those temporary directories are not permanent deliverables; the source links below identify the inspected versions.

- [Mooncake snapshot](https://github.com/kvcache-ai/Mooncake/tree/e5ef0e427a49cd2f8ad5b4356b09435095030439)
- [Linux v6.12 buffer registration](https://github.com/torvalds/linux/blob/v6.12/io_uring/rsrc.c)

## Which Linux components Mooncake uses

| Mooncake operation | Linux interface and subsystem | Suggested kernel reading |
| --- | --- | --- |
| Allocate and populate host memory | Allocation, anonymous page faults, optional huge pages and NUMA policy | `mm/memory.c`, `mm/mempolicy.c`, `mm/huge_memory.c` |
| Register an SSD staging buffer | `io_uring_register`, long-term page pinning, locked-memory accounting | `io_uring/register.c`, `io_uring/rsrc.c`, `io_uring/memmap.c`, `mm/gup.c` |
| Submit and finish SSD reads | `io_uring_enter`, filesystem read methods, direct I/O, block queues | `io_uring/rw.c`, `fs/ext4/file.c`, `fs/iomap/direct-io.c`, `block/blk-mq.c` |
| Save bucket files | Buffered writes and data synchronization | `mm/filemap.c`, `mm/page-writeback.c`, `fs/ext4/fsync.c` |
| Open, scan, and evict bucket files | File lookup, directory iteration, attributes, unlink | `fs/namei.c`, `fs/readdir.c`, filesystem implementations |
| Register memory for RDMA | Userspace verbs, driver memory registration, page pinning | `drivers/infiniband/core/`, device-specific drivers, `mm/gup.c` |
| Transfer over TCP | Socket operations and TCP | `net/socket.c`, `net/ipv4/tcp.c` |

Exact function names and paths should be checked against the kernel running in UTM. For example, the v6.12 direct-read path on ext4 includes `ext4_file_read_iter`, `ext4_dio_read_iter`, and `iomap_dio_rw`.

RDMA is an important boundary. Linux manages resources and registration, but ordinary userspace RDMA transfers generally access hardware directly without a system call for each transfer. It would be misleading to draw every Mooncake RDMA transfer through the Linux TCP stack. See [Linux userspace verbs documentation](https://docs.kernel.org/infiniband/user_verbs.html).

## Candidate A: registration size limits and repeated page pinning

This is the best starting point for a kernel-focused project on UTM.

### Confirmed source behavior

In [uring_file.cpp](https://github.com/kvcache-ai/Mooncake/blob/e5ef0e427a49cd2f8ad5b4356b09435095030439/mooncake-store/src/uring_file.cpp#L75), every thread-local ring registers the entire process-wide staging arena as one `iovec`. Failure permanently selects ordinary, non-fixed-buffer I/O for that ring. The default staging arena in `include/storage_backend.h` is 1280 MiB.

Linux v6.12 `io_buffer_validate` rejects an individual registered buffer larger than 1 GiB. Consequently, the default arena and this particular kernel/API combination cannot use the intended single-buffer registration. This is a compatibility fact verified in source, not a claim that all Linux versions have the same limit.

Splitting the arena into legal entries fixes the size problem but exposes another cost: registering the same arena independently on every reader thread repeats page pinning and registration metadata work. It can also repeat locked-memory accounting. This does not allocate another complete physical copy of the payload for every ring.

The same file calls `MADV_NOHUGEPAGE` with a comment explaining an older-kernel pinning workaround. Treat that comment as a reason to investigate version-specific behavior, not proof that transparent huge pages must always be disabled. Linux v6.12 registration explicitly tries to coalesce huge-page buffer descriptors.

### Existing work and impact

[PR #4788](https://github.com/kvcache-ai/Mooncake/pull/4788), open when checked, proposes registering once and cloning the registration into other rings. Its author reports that about 19% of steady-state CPU profile samples spent on per-I/O page pinning disappear, while storage throughput remains essentially unchanged in the measured saturated-device case. That supports a CPU-efficiency opportunity, not a general throughput-speedup claim.

[PR #4862](https://github.com/kvcache-ai/Mooncake/pull/4862), also open when checked, proposes splitting registration into smaller entries. [RFC #4995](https://github.com/kvcache-ai/Mooncake/issues/4995) reports large startup penalties from repeated registration on a kernel 5.10 deployment.

Linux's base `io_uring_clone_buffers` operation is documented from kernel 6.12; the existing Mooncake proposal describes a stricter version requirement for its implementation. Check the actual feature and library requirements before choosing the guest kernel. [API documentation](https://man7.org/linux/man-pages/man3/io_uring_clone_buffers.3.html)

### UTM experiment

Use a small standalone Linux program before building all of Mooncake. Compare a single buffer entry, several smaller entries, independent registrations across rings, and a shared registration. Vary arena size and reader-thread count. Test the 1 GiB boundary only if the guest has sufficient RAM and locked-memory allowance; smaller arenas can demonstrate repeated registration and accounting.

Measure registration wall time and CPU time, success/error codes, `VmPin` where meaningful, and kernel allocation overhead. Later compare registered versus ordinary direct reads while keeping file data, queue depth, and chunk sizes equal. A registration failure is not evidence of a size cap until memory limits and the exact error path are checked.

Ordinary direct I/O can still transfer data directly into user buffers. Avoid describing non-fixed I/O as necessarily adding a payload copy. Its relevant extra cost here is preparing and pinning pages for individual requests.

## Candidate B: the read queue drains between groups and bucket files

This has the clearest existing evidence of a sustained SSD-loading opportunity.

In [batch_read](https://github.com/kvcache-ai/Mooncake/blob/e5ef0e427a49cd2f8ad5b4356b09435095030439/mooncake-store/src/uring_file.cpp#L151), a thread submits at most 32 reads and collects the entire group before submitting the next group. In [ReadBucketValues](https://github.com/kvcache-ai/Mooncake/blob/e5ef0e427a49cd2f8ad5b4356b09435095030439/mooncake-store/src/storage_backend.cpp#L1921), it performs that blocking operation separately for each bucket file.

With few requested keys per bucket, one call may expose little concurrency despite using an asynchronous I/O API. Other caller threads can still issue I/O, so this is a per-call limitation, not proof that the entire device runs at queue depth one.

[RFC #4995](https://github.com/kvcache-ai/Mooncake/issues/4995) describes this same behavior and proposes keeping a window of reads outstanding across files. Its author reports about 3.0 GB/s for the baseline at one concurrent batch and 3.6–3.8 GB/s for a combined change. At four concurrent batches, both versions approach the device limit. The combined change also includes read-worker and registration changes; its results do not isolate the benefit of cross-file batching alone.

In UTM, compare one file against many files with identical useful bytes, request lengths, and total offered concurrency. Instrument outstanding requests and submission/completion timing. A Linux `null_blk` device with controlled completion delay can demonstrate queue behavior, but its results must be labeled a synthetic mechanism experiment. Physical NVMe and inference tests are required for a production-impact claim.

The application can change how it submits work through existing kernel APIs. This does not establish a defect in Linux's block scheduler.

## Candidate C: repeated direct reads of the same KV object

[PR #2357](https://github.com/kvcache-ai/Mooncake/pull/2357), open when checked, proposes sharing one pending SSD read and staging allocation among simultaneous requests for the same key. It reports large improvements for a deliberately synchronized same-key burst.

This is a useful Linux comparison: buffered reads can reuse file pages in RAM, whereas `O_DIRECT` bypasses that cache and does not automatically provide object-level request sharing. Confirm actual block-device bytes and commands rather than treating application read-call counts as physical SSD reads. Linux or the device may still merge or cache some work.

This may have substantial impact on shared-prefix bursts, but the main change belongs in Mooncake's request coordination. It is less suitable as a kernel modification project. The existing proposal also has limits around multi-key batches; further work would need to inspect those semantics and existing discussion before claiming a new contribution.

## Lower-priority questions

- Buffered bucket writes leave file data in the page cache while io_uring bucket reads use `O_DIRECT`. Study whether retained pages provide reuse or consume useful RAM. Compare memory and total I/O before suggesting cache eviction.
- Current bucket writes call data synchronization before publishing metadata. Preserve crash-recovery ordering in any optimization. Do not improve measured speed by removing required synchronization.
- Modern-kernel huge-page policy may reduce registration descriptors or translation work. The old workaround and actual allocation timing require controlled testing; simply deleting `MADV_NOHUGEPAGE` is not an established optimization.

## Recommended project

Suggested title: **Linux Page Pinning and Asynchronous I/O in Mooncake KV-Cache Offloading**.

Start with Candidate A because it directly exposes kernel source, is testable without RDMA or GPUs, and distinguishes registration startup cost from steady-state CPU cost. Add Candidate B if a reproducible storage experiment is available. Existing upstream proposals provide comparisons; they must be credited.

For a kernel source-analysis submission, explain the source paths and verify their behavior experimentally. If choosing the course's kernel-performance-improvement option, an application-only Mooncake change is insufficient: a measured kernel-code improvement would still be required. No such kernel improvement has been established by this audit.

Record the guest kernel, CPU architecture, base page size, RAM, memory limits, virtual disk/controller, guest filesystem, and host backing storage. Use a normal Linux filesystem on the guest disk for the initial study. A host-shared folder can involve a different filesystem path. Guest `O_DIRECT` bypasses the guest page cache; it does not guarantee bypassing caches elsewhere in the virtual storage stack.

Deliver a source walkthrough, a small reproducer, measurements with one variable changed at a time, a comparison with relevant existing proposals, and a clearly bounded statement of what UTM results establish. Production-scale benefit remains a later validation step.
