# Linux registered-buffer lifecycle and three-person division

Reference: Linux v6.12 and liburing 2.9. These versions make the function names reproducible; they are not a claim about the installed UTM guest. This is a source-derived walkthrough, not a captured runtime trace.

Scope: an ordinary anonymous user buffer, basic buffer registration, fixed-buffer reads of a regular file opened with O_DIRECT, and explicit buffer unregistration. Use ext4 as the filesystem example. The ring already exists. SQPOLL, IOPOLL, buffer updates, registration cloning, linked requests, and vendor device drivers are extensions outside the main presentation.

The overview shows the lifecycle. Indented trees below show direct calls and opcode/callback dispatch. Preparing a request, asynchronous completion, and application cleanup happen at different times; they are not one synchronous function call.

## Overview

```text
Application allocates buffer and creates io_uring
                       |
                       v
+------------------------------------------------------+
| PERSON 1: REGISTER AND PIN                            |
| user address -> pinned pages -> registered descriptors|
+------------------------------------------------------+
                       |
       ctx->user_bufs[index] points to io_mapped_ubuf
                       |
                       v
+------------------------------------------------------+
| PERSON 2: PREPARE AND ISSUE READS                     |
| buffer index -> saved page descriptors -> device I/O |
+------------------------------------------------------+
                       |
                outstanding I/O request
                       |
                       v
+------------------------------------------------------+
| PERSON 3: COMPLETE AND DEREGISTER                     |
| finish requests -> quiesce users -> release page pins|
+------------------------------------------------------+
                       |
                       v
Application frees buffer; ring can be destroyed separately
```

Repeated reads reuse the registration. Completing a read does not unregister its buffer. Unpinning releases this registration's ownership; it does not imply that no other subsystem still holds a pin.

## Person 1: registration, pinning, and metadata

Question: how does a userspace address become a reusable kernel registration?

```text
USERSPACE: liburing
io_uring_register_buffers(ring, iovecs, count)
  -> do_register(..., IORING_REGISTER_BUFFERS, ...)
     -> __sys_io_uring_register(...)

KERNEL: io_uring/register.c
io_uring_register syscall
  -> io_uring_register_get_file(...)
  -> acquire ctx->uring_lock
  -> __io_uring_register(...)
     -> [IORING_REGISTER_BUFFERS dispatch]
        io_sqe_buffers_register(...)              [rsrc.c]
          |-> io_rsrc_data_alloc(...)
          |-> io_buffers_map_alloc(...)
          |-> for each iovec:
          |     |-> iovec_from_user(...)
          |     |-> io_buffer_validate(...)
          |     `-> io_sqe_buffer_register(...)
          |           |-> io_pin_pages(...)       [memmap.c]
          |           |     `-> pin_user_pages_fast(...)
          |           |           flags: FOLL_WRITE | FOLL_LONGTERM
          |           |           [adds FOLL_PIN internally]
          |           |           `-> gup_fast_fallback(...) [mm/gup.c]
          |           |                 |-> gup_fast(...)
          |           |                 `-> slow fallback if needed:
          |           |                     __gup_longterm_locked(...)
          |           |-> io_try_coalesce_buffer(...)
          |           |-> allocate io_mapped_ubuf and bvec array
          |           |-> io_buffer_account_pin(...)
          |           |     `-> io_account_mem(...)
          |           `-> fill page/offset/length descriptors
          `-> publish ctx->buf_data
  -> release ctx->uring_lock
  -> return registration result
```

`io_pin_pages` obtains references to the physical pages behind the user address range. The registration retains an `io_mapped_ubuf` containing the original address, length, page descriptors, and accounting information. A `bio_vec`, abbreviated bvec, describes a memory region using a page reference, offset, and length. Suitable huge pages may permit fewer descriptors.

Explain the distinction between FOLL_PIN and FOLL_LONGTERM, the fast page-table lookup and slow fallback, memory accounting, and failure cleanup. A partial or failed registration must release resources already acquired. Stop at the page-pinning mechanism; explaining every architecture's page-table helper is unnecessary.

Output for Person 2: `ctx->user_bufs[index]`, a valid registration with pinned pages.

Suggested slides: why pinning is needed; the registration tree; the retained data structure and limits.

## Person 2: fixed-buffer preparation and direct-read execution

Question: how does a read reuse Person 1's registration?

```text
USERSPACE: liburing
io_uring_get_sqe(...)
  -> io_uring_prep_read_fixed(..., buf_index)
     [fills an SQE with IORING_OP_READ_FIXED; no syscall yet]
io_uring_submit(...)
  -> publish submission queue entries
  -> io_uring_enter syscall

KERNEL: io_uring/io_uring.c
io_uring_enter
  -> io_submit_sqes(...)
     -> io_submit_sqe(...)
        |-> io_init_req(...)
        |     `-> [opcode prep dispatch via io_issue_defs]
        |         io_prep_read_fixed(...)           [rw.c]
        |           `-> io_prep_rw_fixed(...)
        |                 |-> validate buf_index
        |                 |-> req->imu = ctx->user_bufs[index]
        |                 |-> io_req_set_rsrc_node(...) [rsrc.h]
        |                 `-> io_import_fixed(...)  [rsrc.c]
        |                       |-> validate address and length
        |                       `-> iov_iter_bvec(...)
        `-> io_queue_sqe(...)
              `-> io_issue_sqe(...)
                    `-> [opcode issue dispatch]
                        io_read(...)               [rw.c]
                          `-> __io_read(...)
                                |-> io_rw_init_file(...)
                                `-> io_iter_do_read(...)
                                      `-> file->f_op->read_iter(...)

EXAMPLE FILESYSTEM: ext4, supported aligned direct read
ext4_file_read_iter(...)                            [fs/ext4/file.c]
  -> ext4_dio_read_iter(...)
     -> iomap_dio_rw(...)                           [fs/iomap/direct-io.c]
        -> __iomap_dio_rw(...)
           -> extent iteration and mapped-data dispatch
              -> iomap_dio_bio_iter(...)
                 |-> bio_iov_iter_get_pages(...)   [block/bio.c]
                 |     `-> bvec case: use existing page descriptors
                 `-> iomap_dio_submit_bio(...)
                       -> submit_bio(...)
                          -> block layer and selected device driver
```

An SQE is a submission queue entry describing an operation. A CQE is a completion queue entry describing its result. `io_issue_defs` connects the READ_FIXED operation to its preparation and execution functions; it is not a function named READ_FIXED.

The central comparison is at `bio_iov_iter_get_pages`. A fixed-buffer request supplies an iterator over already-referenced pages. Ordinary user-buffer I/O instead needs the appropriate user-memory preparation. The registered case avoids acquiring the same user-page pins again for every request; it still performs filesystem and device I/O.

The ext4 branch assumes direct I/O is supported for the file and request. Unsupported features can cause a buffered fallback. A nonblocking issue attempt can also need an io-wq worker retry. Both are side paths to acknowledge, not additional full subsystems to explain. UTM's virtual device driver may differ from a production NVMe driver.

Output for Person 3: a request whose registration is protected by a resource-node reference, plus a completion callback or an immediate result.

Suggested slides: SQE and buffer-index lookup; saved descriptors versus ordinary user buffers; the filesystem/device boundary.

## Person 3: completion, outstanding users, and deregistration

Question: when is it safe to release a registration's page references?

First explain read completion and the request's temporary resource reference.

```text
ASYNCHRONOUS COMPLETION, representative direct-I/O path
device/block layer completes a bio
  -> iomap_dio_bio_end_io(...)                      [direct-io.c]
     -> selected completion route
        [inline work, queued work, or caller-context completion]
        -> kiocb->ki_complete(...) = io_complete_rw [rw.c]
           -> schedule io_req_rw_complete as task work
              -> io_req_rw_complete(...)
                 -> cleanup/finalize read result as needed
                 -> io_req_task_complete(...)       [io_uring.c]
                    -> io_req_complete_defer(...)
                       -> later: __io_submit_flush_completions(...)
                          |-> write completion queue entry
                          `-> io_free_batch_list(...)
                                `-> io_put_rsrc_node(...)
                                    [drop this request's resource reference]

USERSPACE
observe CQE -> consume read result -> mark CQE consumed
[buffer registration remains available for another read]
```

Completion routes vary. For example, caller-context completion can finish iomap's remaining work inside `io_req_rw_complete`; an immediate successful read can take `kiocb_done` instead of receiving a later device callback. The invariant is that the request protects the resources it still needs. CQE consumption by the application is not itself the action that releases the registration.

Then trace explicit unregistration.

```text
USERSPACE: liburing
io_uring_unregister_buffers(ring)
  -> do_register(..., IORING_UNREGISTER_BUFFERS, NULL, 0)
     -> __sys_io_uring_register(...)

KERNEL
io_uring_register syscall                            [register.c]
  -> __io_uring_register(...)
     -> io_sqe_buffers_unregister(...)               [rsrc.c]
        |-> temporarily set ctx->nr_user_bufs = 0
        |   [prevent new preparations from using the table]
        |-> io_rsrc_ref_quiesce(...)
        |   [wait for existing resource users; may sleep/run task work]
        |-> restore count for cleanup
        `-> on success: __io_sqe_buffers_unregister(...)
              |-> for each registration: io_buffer_unmap(...)
              |     |-> drop io_mapped_ubuf reference
              |     `-> if last owner:
              |           |-> unpin_user_page(...)  [mm/gup.c]
              |           |     `-> gup_put_folio(..., FOLL_PIN)
              |           |-> io_unaccount_mem(...)
              |           `-> kvfree(io_mapped_ubuf)
              `-> free buffer table and registration metadata
  -> return result

USERSPACE
after requests finish and unregistration succeeds:
  free or unmap application allocation
```

Unregistration is not an I/O-cancellation request. If resource users remain, quiescing may wait for them; interruptions or other errors must be handled. Explain why page references outlive an individual read, why they cannot be dropped while a request still needs them, and why unregistration does not itself free the application's allocation.

Also cover error cleanup from a partially completed registration and ring destruction as alternative cleanup entry points. Shared registrations can retain references in other rings; that extension does not change the main lifecycle.

Suggested slides: completion versus registration lifetime; waiting for existing users; unpinning/accounting and application free.

## Division and presentation timing

| Person | Main responsibility | Main handover | Approximate talk time |
| --- | --- | --- | --- |
| 1 | Registration, pinning, descriptors, accounting | Registered buffer index and io_mapped_ubuf | 3 minutes |
| 2 | Preparing and issuing reads, reuse of saved pages | Outstanding request with resource reference | 3 minutes |
| 3 | Completion, quiescing, unregistration, unpinning | Registration released; application can finish cleanup | 3 minutes |

Reserve one shared minute for motivation and the lifecycle overview. Each person should prepare two or three main slides and keep extra functions in backup material. Error handling belongs beside the mechanism it protects, not in a fourth independent section.

Agree on these names together: `io_ring_ctx`, `io_mapped_ubuf`, `bio_vec`, `io_kiocb`, and `io_rsrc_node`. Otherwise each section may use different words for the same data.

## Scope rules

- This is a source-analysis deliverable. Experiments are optional supporting work.
- The tree is the selected source path, not every possible kernel execution path.
- Buffer registration does not register a file descriptor. Fixed buffers and fixed files are separate features.
- Pinning is not a full payload copy. Ordinary and fixed-buffer direct I/O should not be described simply as copying versus zero-copy.
- Freeing the application's allocation, removing an io_uring registration, finishing a request, and destroying a ring are separate actions.
- Mooncake can be a short motivation example. The diagram stands on its own without a Mooncake deployment.

## Primary source files

- [liburing registration wrappers](https://github.com/axboe/liburing/blob/liburing-2.9/src/register.c)
- [Linux registration syscall dispatch](https://github.com/torvalds/linux/blob/v6.12/io_uring/register.c)
- [Registered-buffer structures and resource references](https://github.com/torvalds/linux/blob/v6.12/io_uring/rsrc.h)
- [Registration, buffer import, and unregistration](https://github.com/torvalds/linux/blob/v6.12/io_uring/rsrc.c)
- [io_uring page pinning](https://github.com/torvalds/linux/blob/v6.12/io_uring/memmap.c)
- [Memory-management page pinning](https://github.com/torvalds/linux/blob/v6.12/mm/gup.c)
- [SQE processing and request completion](https://github.com/torvalds/linux/blob/v6.12/io_uring/io_uring.c)
- [Read preparation and completion](https://github.com/torvalds/linux/blob/v6.12/io_uring/rw.c)
- [Opcode dispatch table](https://github.com/torvalds/linux/blob/v6.12/io_uring/opdef.c)
- [ext4 read methods](https://github.com/torvalds/linux/blob/v6.12/fs/ext4/file.c)
- [iomap direct I/O](https://github.com/torvalds/linux/blob/v6.12/fs/iomap/direct-io.c)
- [bio page handling](https://github.com/torvalds/linux/blob/v6.12/block/bio.c)
