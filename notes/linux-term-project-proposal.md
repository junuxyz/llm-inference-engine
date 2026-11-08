# Project proposal

## Title

**Analyzing Linux Page Pinning and Registered Buffers for Asynchronous Direct I/O**

## Project category

Linux kernel source-code analysis, focusing on memory management and file I/O.

The course overview permits analysis of kernel memory-management and file/storage components. It specifies a ten-minute presentation and slides, and does not require source-code submission for the analysis option. We will nevertheless keep the experiment program and commands available for reproducibility. Submission is before class begins in week 15; the calendar date should be confirmed from the class schedule.

## Proposal abstract

Applications that repeatedly read large data blocks into memory can spend CPU time preparing user buffers for direct I/O. Linux io_uring provides registered buffers that allow some of this preparation to be reused across requests. This project analyzes the kernel implementation of buffer registration, page pinning, direct-read submission, and buffer release. KV-cache restoration in LLM inference provides the motivating workload, with Mooncake used briefly as an application example. The required deliverable is a source-code walkthrough. A small comparison program and measurements are optional supporting work.

## Main research question

**How does io_uring buffer registration change the memory-management work Linux performs for repeated direct reads?**

The analysis will answer:

1. How does Linux locate and pin the physical pages behind a user buffer?
2. What registration metadata does the kernel retain, and how do later reads reuse it?
3. Which work occurs at registration and which work remains for each I/O request?
4. How do buffer size, page size, and locked-memory limits affect registration?
5. What releases the page references, and what lifetime rules must the application follow?

## Exact source scope

Begin with one kernel version matching the Linux guest. Linux v6.12 was examined during the preliminary audit and is a reference, not an assumption about the installed version.

| Component | What we will analyze | Initial source files |
| --- | --- | --- |
| Buffer registration | System-call dispatch, validation, memory accounting, construction of registered-buffer descriptors | `io_uring/register.c`, `io_uring/rsrc.c` |
| Page pinning | Obtaining page references and keeping pages available for device I/O | `io_uring/memmap.c`, `mm/gup.c` |
| Read submission | How an ordinary read supplies its user buffer and how a fixed-buffer read uses an existing registration | `io_uring/rw.c`, `io_uring/rsrc.c` |
| Release | Unregistering buffers and dropping page references | `io_uring/rsrc.c`, `mm/gup.c` |

The primary code is the registered-buffer path and the page-pinning functions it calls. Follow the filesystem direct-read path only far enough to explain how the supplied buffer reaches device I/O. This keeps the project small enough for a ten-minute presentation.

For the v6.12 reference, useful functions include `io_sqe_buffers_register`, `io_sqe_buffer_register`, `io_import_fixed`, and `pin_user_pages_fast`. Confirm their actual call relationships and names against the selected version.

## Application motivation

An LLM server may restore saved attention state, called a KV cache, from storage to avoid recomputing a long prompt. This involves repeated reads into reusable host-memory buffers. Mooncake's storage code provides a concrete example of buffer allocation, registration, and loading.

Use approximately one minute of the presentation for this motivation. The main analysis and measurements concern Linux. A GPU, model download, distributed Mooncake deployment, and RDMA hardware are unnecessary for the planned experiment. We will not claim to measure end-to-end inference latency.

## Optional experiment 1: registration cost

Allocate and touch an aligned anonymous arena, then register and unregister it with io_uring. Start with 16, 64, and 256 MiB arenas, reducing sizes if guest RAM or locked-memory limits require it. Repeat each configuration five times.

Measure registration time, process CPU time, return/error codes, and the guest's available pinned-memory accounting. Separate allocation and first-touch time from registration time. If time permits, compare one ring with four rings registering the same arena. Repeated registration does not imply repeated physical copies of the payload.

This experiment tests how setup cost scales with memory size and reader contexts.

## Optional experiment 2: repeated direct reads

Use a small C or C++ program with liburing on a regular file in the guest filesystem. Compare:

- **Ordinary buffers:** `O_DIRECT` plus ordinary io_uring reads.
- **Registered buffers:** the same file and I/O pattern with `O_DIRECT` plus fixed-buffer reads.

Keep the arena, data, file offsets, number of requests, and queue depth identical. Begin with 64 KiB and 1 MiB requests at queue depth eight. Use a repeatable offset sequence and verify the returned data. Perform an untimed preparation phase, then five measured runs per configuration. Record registration separately from the read loop; also report combined time when discussing short-lived workloads.

Measure useful-byte throughput, median and 95th-percentile request latency, and CPU time per MiB. Use available perf or tracing tools to connect the measurements to kernel functions. Profiling should run separately from the primary timing runs if it adds noticeable overhead.

The interpretation must distinguish CPU savings from throughput gains. If the virtual disk is the limiting factor, registered buffers may reduce CPU work without increasing throughput. A small or absent performance difference is an acceptable result when the source explanation and experimental controls support it.

## Optional extension: huge pages

If time remains after the source walkthrough, compare verified base-page and huge-page backing. Analyze whether the selected kernel combines registered-buffer descriptors for huge pages, and examine the older huge-page workaround in the application example. Include allocation and compaction costs if measuring performance. This extension is not required for the main project to succeed.

## Environment and limitations

Run inside Linux under UTM on the student's Mac. Record the kernel version, CPU architecture, base page size, assigned RAM, locked-memory limits, guest filesystem, and virtual storage configuration. Use the guest disk initially rather than a host-shared directory.

Guest O_DIRECT bypasses the guest page cache; caches may remain elsewhere in the virtual storage stack. Results support explanations of the tested Linux mechanisms and this environment. They do not establish physical NVMe, RDMA, GPU-transfer, or production-inference performance.

The guest agent was unavailable during the preliminary investigation, so no guest experiments have been run. Interactive terminal access inside the VM is a possible way to carry out the experiment.

## Work plan

1. Select the guest kernel version and draw the registration/read/release call paths.
2. Read the relevant kernel functions and connect them to a short application example.
3. Divide the lifecycle into registration and pinning, read execution, and completion and deregistration. Use `linux-buffer-lifecycle-team-map.md` for the three-person division.
4. Prepare the presentation and source-reference appendix. Run optional experiments only if time remains.

## Deliverables and success criteria

- A diagram of the ordinary and registered-buffer direct-read paths.
- A kernel source walkthrough covering registration, pinning, reuse, and release.
- A comparison explaining the kernel work in ordinary and registered-buffer reads.
- Optional supporting graphs and experiment program, if time permits.
- A ten-minute slide presentation with the main findings and limitations.

Success means explaining which kernel work registration reuses and supporting that explanation with the selected source code. Experiments, a new bug, a speedup, a kernel patch, and proof of research novelty are not required.

## Initial references

- Course requirements: `1. CourseOverview.pdf`, slides 8 and 11.
- [Linux page-pinning documentation](https://docs.kernel.org/core-api/pin_user_pages.html)
- [Registered-buffer API documentation](https://man7.org/linux/man-pages/man3/io_uring_register_buffers.3.html)
- [Linux v6.12 registered-buffer source](https://github.com/torvalds/linux/blob/v6.12/io_uring/rsrc.c)
- [Pinned Mooncake application example](https://github.com/kvcache-ai/Mooncake/blob/e5ef0e427a49cd2f8ad5b4356b09435095030439/mooncake-store/src/uring_file.cpp)
