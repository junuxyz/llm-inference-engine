# How Linux memory management affects Mooncake KV-cache loading

## Project scope

Analyze how Mooncake loads SSD-resident KV-cache data into host memory, with particular attention to Linux page pinning and io_uring registered buffers. Explain why these mechanisms matter when an inference request restores a cached prefix instead of computing it again.

This is a kernel source-analysis project. A new optimization, a kernel patch, and proof of research novelty are not required outcomes. Existing fixes and proposals are useful comparison cases and must be credited. Less-covered questions remain useful experiments, but they are not prerequisites for completion.

The student's available hardware is a Mac with Linux under UTM, without GPUs or RDMA. Measurements will describe the Linux guest and its virtual storage environment. They will not establish production NVMe throughput, RDMA behavior, or end-to-end inference speedups.

## Main question

What work does Linux perform when Mooncake restores a KV-cache block from SSD into host memory, and how does buffer registration change that work?

Supporting questions:

- Why does direct I/O need the kernel to prepare and pin user-memory pages?
- What preparation can registered buffers reuse across reads?
- What are the costs and restrictions of registering a large arena?
- How do base pages and huge pages affect registration metadata?
- Which costs occur once at initialization, once per reader thread, or once per I/O?
- When could those costs delay inference, and when could prefetching or another bottleneck hide them?

## Source walkthrough

Use Mooncake commit `e5ef0e427a49cd2f8ad5b4356b09435095030439` for a reproducible initial walkthrough. Record the actual guest kernel version before selecting the corresponding Linux source. Linux v6.12 is a reference examined during the preliminary audit, not an assumption about the installed guest.

| Step | Mooncake source | Linux topic |
| --- | --- | --- |
| Allocate the staging arena | `aligned_client_buffer.cpp`, `FileStorage` constructor | Memory allocation, page faults, page size |
| Publish/register the arena | `UringFile::register_global_buffer`, `SharedUringRing::ensure_buf_registered` | io_uring resource registration, pinning, memory accounting |
| Plan a KV load | `FileStorage::LoadBatch`, `BucketStorageBackend::ReadBucketValues` | User buffers, file offsets, alignment |
| Submit reads | `SharedUringRing::batch_read` | Ordinary versus fixed-buffer io_uring reads |
| Read through the filesystem | Relevant filesystem's read method | Direct I/O and block submission |
| Finish and retain the result | Completion handling and staging ownership | Completion and buffer lifetime |

On Linux v6.12, begin with `io_uring/register.c`, `io_uring/rsrc.c`, `io_uring/rw.c`, `io_uring/memmap.c`, and `mm/gup.c`. If the guest uses ext4, follow its direct-read path into iomap. Select actual functions from the installed kernel version rather than assuming all versions match.

The SSD-to-host path is the measured scope. Explain host-to-GPU transfer as the following inference step without claiming to have tested it. Also distinguish SSD prefix restoration from streaming the entire KV cache off disk on every generated token.

## Minimum experiment

Compare ordinary direct reads with registered-buffer direct reads using the same data, buffer size, request sizes, and queue depth. Use a small standalone Linux program initially so that building a complete inference stack does not become the main task.

Record:

- Registration success, time, and error codes.
- Initialization CPU cost separately from steady-state read CPU cost.
- Read latency and useful bytes transferred.
- Kernel activity supporting the source explanation, using available tracing or profiling tools.
- Guest memory limits, locked-memory allowance, filesystem, virtual controller, and backing disk details.

Use a normal filesystem on the guest disk for the initial experiment. A host-shared folder may follow a different filesystem path. Guest direct I/O bypasses the guest page cache, not necessarily every cache in the host storage stack.

A valid result can be that registration saves CPU without improving throughput, or that its benefit is too small to measure in this environment. Explain that result using the source and evidence. Do not force the experiment to produce a speedup.

## Optional experiment

Compare verified base-page and huge-page backing for the staging arena. Investigate the interaction between Mooncake's `MADV_NOHUGEPAGE` workaround and the chosen kernel's registered-buffer descriptor coalescing.

Check actual mappings before interpreting results. Include huge-page allocation and compaction costs. Compare against shared registration where supported so that separate optimizations are not confused. This experiment is optional if the kernel or VM cannot support a clean comparison.

## Deliverables

- One diagram connecting an inference prefix-cache hit to Mooncake's SSD load and the relevant Linux functions.
- An explanation of page pinning and registered-buffer lifetime grounded in the selected kernel source.
- One reproducible experiment with a small number of interpretable graphs.
- A discussion of initialization cost, per-I/O cost, and limits on applying VM results to production.
- Presentation slides organized around the mechanism and evidence. Keep extra source detail in an appendix.

For a ten-minute talk, spend about one minute on inference motivation, two on the Mooncake path, three on Linux internals, three on the experiment, and one on findings and limitations.

## Sources and prior investigations

- [Mooncake source snapshot](https://github.com/kvcache-ai/Mooncake/tree/e5ef0e427a49cd2f8ad5b4356b09435095030439)
- [Linux v6.12 registered-buffer implementation](https://github.com/torvalds/linux/blob/v6.12/io_uring/rsrc.c)
- [Linux page-pinning documentation](https://docs.kernel.org/core-api/pin_user_pages.html)
- [io_uring registered buffers](https://man7.org/linux/man-pages/man3/io_uring_register_buffers.3.html)
- [Existing shared-registration proposal, PR #4788](https://github.com/kvcache-ai/Mooncake/pull/4788)
- [Existing SSD read-path proposal, RFC #4995](https://github.com/kvcache-ai/Mooncake/issues/4995)
- Preliminary local notes: `mooncake-linux-kernel-audit.md` and `mooncake-less-covered-investigations.md` in this directory.

The source audit is complete enough to choose this scope. Linux guest experiments have not been run. utmctl cannot execute guest commands until a QEMU guest agent is available; interactive work inside the VM is another possible route.
