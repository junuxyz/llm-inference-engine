# Part 3: read completion and safe buffer deregistration

Your section asks: **How does Linux know that a registered buffer is no longer in use, and when can it release the page pins?**

Use Linux v6.12 consistently with the team call-path diagram. The goal is approximately three minutes of source analysis with three slides. Experiments, kernel changes, and production inference deployment are not required.

## 1. Agree on your starting point with Person 2

Person 2 should hand over a submitted READ_FIXED request with these facts established:

- The request points to its registered buffer through `req->imu`.
- `io_req_set_rsrc_node` has attached the relevant resource node to the request.
- Direct I/O is either outstanding or has produced an immediate result.

You begin at the completion callback or the immediate-result handling. The device-driver and interrupt implementation stay outside your section.

Ask Person 1 to explain what was pinned, but leave unpinning and registration cleanup to you. This avoids duplicating their registration walkthrough.

## 2. Understand the three lifetimes

Draw this before reading individual functions:

```text
Application allocation:  [------------------------------------------]
Buffer registration:        [==================================]
Read request A:                  [-----]
Read request B:                           [--------]
                            register                 unregister
                                                               free
```

The allocation, its registration, and each read request have different lifetimes. Finishing a request does not remove the registration. Unregistration does not free the application's allocation.

Two reference counts have different roles:

| Data | Role |
| --- | --- |
| `io_rsrc_node.refs` | Tracks outstanding users of a resource-node generation; a read request holds such a reference |
| `io_mapped_ubuf.refs` | Tracks ownership of the registered-buffer mapping; sharing registrations can leave additional owners |

Do not describe these as a single counter, or claim that every read directly increments `io_mapped_ubuf.refs`.

## 3. Read deregistration first

This is the clearest route to your section's main safety question.

Read [io_sqe_buffers_unregister](https://github.com/torvalds/linux/blob/v6.12/io_uring/rsrc.c#L771). Annotate:

1. The check for a registered buffer table.
2. Setting `ctx->nr_user_bufs` to zero so new request preparations cannot use it while waiting releases the lock.
3. Calling `io_rsrc_ref_quiesce`.
4. Restoring the count for cleanup.
5. Cleaning up only if quiescing succeeds.

Then read [io_rsrc_ref_quiesce](https://github.com/torvalds/linux/blob/v6.12/io_uring/rsrc.c#L194). Explain its goal before its implementation: wait until outstanding resource users have finished. It switches the current resource node, can run pending task work, drops the ring lock while waiting, and resumes after references drain. Unregistration does not itself cancel reads.

You do not need to explain every scheduler helper. Be able to explain why holding the ring lock throughout the wait would obstruct progress, and why the code prevents new users before releasing that lock.

Output: a short diagram with "prevent new users", "wait for existing users", and "release registration".

## 4. Trace how completion releases the request's reference

Read these source sections in order:

- [io_complete_rw and io_req_rw_complete](https://github.com/torvalds/linux/blob/v6.12/io_uring/rw.c#L509): the result reaches io_uring, completion task work runs, and the request moves toward completion.
- [io_req_task_complete](https://github.com/torvalds/linux/blob/v6.12/io_uring/io_uring.c#L1574): this path defers request completion.
- [__io_submit_flush_completions](https://github.com/torvalds/linux/blob/v6.12/io_uring/io_uring.c#L1433): completion entries are published and the completed request batch is cleaned up.
- [io_free_batch_list](https://github.com/torvalds/linux/blob/v6.12/io_uring/io_uring.c#L1397): find `io_put_rsrc_node(ctx, req->rsrc_node)`.
- [Resource-node references](https://github.com/torvalds/linux/blob/v6.12/io_uring/rsrc.h): connect the decrement to `io_rsrc_node_ref_zero` and the quiescing wait queue.

This is a representative deferred completion route, not every possible io_uring completion route. Immediate results and other modes can take different branches. Keep the presentation focused on the common safety rule rather than enumerating those modes.

Output: an arrow from "request cleanup drops resource reference" to "deregistration can finish waiting".

## 5. Follow the actual page release

Read [__io_sqe_buffers_unregister](https://github.com/torvalds/linux/blob/v6.12/io_uring/rsrc.c#L759) and [io_buffer_unmap](https://github.com/torvalds/linux/blob/v6.12/io_uring/rsrc.c#L113).

Explain the cleanup order:

```text
__io_sqe_buffers_unregister()
  -> io_buffer_unmap() for each registration
     -> decrement mapping ownership
     -> if the last owner:
        -> unpin_user_page() for the saved page descriptors
        -> io_unaccount_mem()
        -> free io_mapped_ubuf
  -> free the registered-buffer table and metadata
```

Finally read [unpin_user_page](https://github.com/torvalds/linux/blob/v6.12/mm/gup.c#L186). It releases the pin through `gup_put_folio` using FOLL_PIN. The page may still have references from the application or another subsystem; releasing this pin is not equivalent to freeing the physical page.

Output: an annotated cleanup tree showing what belongs to Linux registration metadata and what remains the application's allocation.

## 6. Analyze two cases

### Case A: no outstanding users

The application completes its reads, then unregisters. Quiescing has no outstanding users to wait for, so cleanup can proceed.

### Case B: a read still holds a resource reference

```text
Reader                                      Unregister caller
  | read is outstanding                       |
  |                                           | prevent new users
  |                                           | wait for existing users
  | read completes                            |
  | request cleanup drops reference ---------->|
  |                                           | release registration pins
```

Explain what would be unsafe about releasing the registration while the request still uses it. Also note that errors or interruption during unregister must be handled; success cannot be assumed merely because the API was called.

Use these as source-based scenarios. No running benchmark is necessary.

## Three-slide outline

1. **Read completion and buffer lifetime.** Show the three lifetimes and the representative completion path. Main point: one read finishing does not deregister its buffer.
2. **Waiting for outstanding users.** Show `io_sqe_buffers_unregister`, the temporary zero count, and `io_rsrc_ref_quiesce`. Main point: prevent new users, then wait for existing users.
3. **Unpinning and cleanup.** Show `io_buffer_unmap`, `unpin_user_page`, accounting cleanup, and application free as a separate action. Main point: a pin and an allocation are different resources.

Put the two reference-count structures and uncommon error paths in backup material if they make the main slides too dense.

## Completion checklist

You are ready when you can explain:

- Why CQE observation does not itself deregister the buffer.
- Which reference prevents registration cleanup while a request still needs resources.
- Why unregistration can wait and is not cancellation.
- What `unpin_user_page` releases.
- Why the application still has to free its allocation separately.

For the LLM connection, one sentence is enough: KV-cache loading may reuse the same registered staging arena across many reads, so the arena registration must outlive each individual read and be released safely during teardown.
