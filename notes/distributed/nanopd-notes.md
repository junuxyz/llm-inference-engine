
### Block Manager

1. Why `len(self.logical_token_blocks)`?

```
    def _append_new_logical_block(self):
        block = LogicalTokenBlock(
            block_num=len(self.logical_token_blocks),
            block_size=self.block_size,
        )
```

=> why `len(self.logical_token_blocks)`? 각 sequence는 무조건 0, 1, 2, 3,... 0-based index이니까 ?  yes

2. Represents a **GPU physical memory page**. `block_num` is the actual index the Attention kernel uses when accessing KV-Cache. `ref_cout` implements CoW reference-counting semantics:

- `ref_cout == 1` — the block is exclusively owned by one sequence; writes are safe in-place;
- `ref_cout > 1` — the block is shared (via `fork`); a write must copy the block first (CoW).
=>  what exactly is copy on write?


Copy-on-Write is - share memory while everybody is only reading it. Make a private copy only when somebody needs to modify it. so copy is delayed until the first write.

```
A block table: [physical 8, physical 3]
B block table: [physical 8, physical 3]
                                  ↑
                            ref_count = 2
```

At first, no GPU memory is copied. Both sequences read the same KV-cache.

Now A needs to write another token into physical block 3. Writing directly would also change the block seen by B. Therefore:

```
Before:
A → physical 3
B → physical 3

Copy physical 3 → new physical 7

After:
A → physical 7  ← A writes here
B → physical 3  ← unchanged
```

`free` doesn't always free the block but decrements the block if ref cout is bigger than 1 and only frees the block from memory when ref count reaches 0.

a clearer way would be:
release(block)
decref(block)
release_reference(block)


3.
```
    def allocate(self) -> PhysicalBlock:
        if not self._free_blocks:
            raise MemoryError("OOM : no free physical blocks")
        block = self._free_blocks.pop()
        block.ref_cout = 1
        return block
```

=> i believe pop is not optimal because then, we won't be able to maintain data in block the most but only will use the latter blocks..? we should use queue i think??

Pre-allocates `num_blocks` `PhysicalBlock` objects (numbered 0 to `num_blocks-1`) and places them all into `_free_blocks`. The stack ordering (`list.pop()`) promotes locality: recently freed blocks are reused first, reducing cold GPU memory accesses.= > so it's tradeoff??

=> If prefix caching is disabled, choosing FIFO versus LIFO for the free-block pool normally does not affect correctness:

```text
FIFO: reuse the block that has been free longest
LIFO: reuse the block that was freed most recently
```

Either way, the allocated block is just available storage whose previous contents will be overwritten.

The distinction becomes especially meaningful with prefix caching:

```text
ref_count reaches 0
        │
        ▼
**block is reusable, but its KV data may still be a valid cached prefix**
        │
        ▼
keep valuable/recent cached blocks longer
evict older/uncached blocks first
```

Thus vLLM’s ordered queue doubles as an eviction policy.

Without prefix caching, the choice can still influence secondary performance characteristics:

- Metadata and memory-access locality
- Allocation overhead
- Determinism of block-number reuse
- How repeatedly the allocator touches the same physical pages

But these are optimization details, and neither FIFO nor LIFO is universally faster. You would need benchmarks to justify one.

So the concise answer is:

> Without prefix caching, FIFO versus LIFO usually does not matter semantically; both are valid free-list policies. With prefix caching, ordering matters because it decides which cached KV blocks are overwritten first.

For nanoPD’s simple allocator, `list.pop()` is perfectly reasonable. The documentation’s strong locality justification is less certain—the strongest reason is simply that a list-backed LIFO free list is minimal and O(1).

Yes, correct. Prefix caching needs additional CPU-side metadata to identify which GPU block contains which token prefix.

Conceptually:

```text
CPU memory
hash(prefix tokens) → PhysicalBlock 42
hash(other prefix)  → PhysicalBlock 17

GPU memory
PhysicalBlock 42 → actual K/V tensors
PhysicalBlock 17 → actual K/V tensors
```

Typical CPU metadata includes:

```python
block.block_hash
block.ref_count
block.block_id
cached_block_hash_to_block  # hash → block mapping
```

The hash is normally derived from information such as:

- The block’s token IDs
- The preceding block’s hash, so block order matters
- Model/cache-related inputs that affect whether reuse is valid

A simplified chain looks like:

```text
block 0 hash = H(tokens[0:16])
block 1 hash = H(block_0_hash, tokens[16:32])
block 2 hash = H(block_1_hash, tokens[32:48])
```

When a new request arrives, vLLM hashes its prompt blocks and performs CPU hash-map lookups:

```python
cached_block = hash_to_block.get(prompt_block_hash)
```

If found, the request can point its block table at the existing GPU KV block instead of recomputing that prefix.

The extra CPU-memory cost is usually much smaller than the GPU KV-cache itself:

```text
CPU: hashes, block IDs, reference counts, dictionary entries
GPU: K and V vectors for every layer, token and KV head
```

However, it is not free. Prefix caching adds:

- CPU memory for hashes and lookup tables
- CPU work for hashing and dictionary lookup
- Cache invalidation and eviction bookkeeping
- Collision-safe equality requirements

So the tradeoff is:

```text
small CPU metadata/bookkeeping cost
                ↓
potentially large reduction in GPU computation for repeated prefixes
```

One nuance: a hash match must imply the cached KV is compatible with the current request—not merely that some text looks similar. Configuration and inputs that change KV results must be included in the cache identity. [vLLM’s block pool](https://docs.vllm.ai/en/latest/api/vllm/v1/core/block_pool/) maintains this CPU-side hash-to-block mapping.


4.
```
        seq = seq_group.get_seqs()[0]           # usually there is only one seq in a group when prefill

```
what exactly does _usually_ mean? literal, or always?

=> **Known issue**: only the first sequence's requirement is checked. In multi-sequence groups (Beam Search initialization), this may underestimate the actual demand. See the [Issues](https://github.com/HJCheng0602/nanoPD/blob/main/nanoPD/docs/en/01-block_manager_en.md#known-issues) section.


5. why get seqs of waiting in allocate and nothing in can_allocate?
why
```
        for seq in seq_group.get_seqs(SequenceStatus.WAITING):

```

`allocate()` changes state. Therefore, it must allocate only sequences that have not yet received physical blocks:

```
for seq in seq_group.get_seqs(SequenceStatus.WAITING):
```

Otherwise, it might allocate a second block table for an already-running sequence and leak or overwrite its previous allocation.

`can_allocate()` apparently assumes that it is called on a group awaiting initial allocation. But that assumption is not enforced:

```
seq = seq_group.get_seqs()[0]
```

So your observation is valid: `can_allocate()` should ideally inspect the same set of `WAITING` sequences that `allocate()` will operate on. The mismatch is part of the code’s simplified/known-issue behavior.

a more correct version:
```
def can_allocate(self, seq_group: SequenceGroup) -> bool:
    waiting_seqs = seq_group.get_seqs(SequenceStatus.WAITING)

    required_blocks = sum(
        seq.num_logic_blocks for seq in waiting_seqs
    )

    return self.allocator.num_free_blocks >= required_blocks
```


6.

```
self._block_table[seq.seq_id] = block_table
```

so BlockSpaceManager's block table has all the block informations for each sequences. but im curious why it uses `_` in front of it??

convention that means it is only used internally and not called by the caller.


7.
```
next_position = seq.num_computed_tokens
```

this is also just basically using the 0-based index??


8.
```
        for seq in seq_group.get_seqs(SequenceStatus.WAITING):

```

so every sequence (even within the same seq group) all gets different ids allocated??
=> Yes, that is the required assumption—even sequences inside the same `SequenceGroup`.


9.

```
        last_block = block_table[-1]
        if last_block.ref_cout > 1:
            new_block = self.allocator.allocate()
            self.allocator.free(last_block)
            block_table[-1] = new_block
            return (last_block.block_num, new_block.block_num)
```

what exactly is this logic? is this preemption? why is the last block being the victim?

=> this is for decode, so last block means the last logical/physical block for that sequence. this case is especially when the last block is NOT full. last block ref cout > 1 means its being referenced to another sequence. Since we need to append token to this, we cannot share the same block and CoW. Before this they shared the same memory, but now the memory needs to diverge. Thus we decrement the reference, add new block from free memory and allocate new block for that memory.



10.
```
If seq.seq_id is not in _block_table, return immediately (idempotent; prevents double-free crashes);

```

what does this mean. what does idempotent have to do here
=> idempotent means if repeating it has the same final effect as doing it once. since the first call does
```
self._block_table.pop(seq.seq_id)
```
nothing else happens for already freed seq


```
    def get_block_table(self, seq:Sequence):
        return [b.block_num for b in self._block_table[seq.seq_id]]
```

where block num is the actual physical block index and each index of list is the logical block.

11.
```
Shallow-copy the parent's block list (list(parent_table)) — the list structure is independent, but the PhysicalBlock objects are shared;
```

what is shallow copy

But modifying a shared object is visible through both lists

=> “Shared” does not mean the two lists are connected by their indices. It means some list entries contain references to the exact same Python object.

안의 내용물 (object)을 바꾸는건 바뀜. list index가 다른걸 가리키는 것은 아무런 영향 x.

네, 정확합니다.

```
child[0].ref_cout += 1
```

은:

```
slot ──→ 기존 객체
          ref_cout: 1 → 2
```

즉, **slot이 가리키는 객체의 내용물을 변경**합니다. 같은 객체를 가리키는 `parent`에서도 `2`가 보입니다.

반면:

```
child[0] = new_block
```

은:

```
변경 전: child[0] ──→ 기존 객체
변경 후: child[0] ──→ 새 객체
```

즉, 객체 안의 내용물이 아니라 **child 리스트의 slot에 저장된 참조 자체를 교체**합니다. `parent[0]`은 여전히 기존 객체를 가리킵니다.

한 줄 요약:

> `child[0].x = ...`는 객체 변경이고, `child[0] = ...`는 리스트 slot의 참조 변경입니다.

이 차이가 shallow copy와 CoW를 이해하는 핵심이에요.


12. i am curious what happens if A -> allocates additional block memory A' because additional token a is added to block A. Then the block refering to A allocates token a as well -- then are they squashed or have same content but different memory?

They are not squashed or merged. If both sequences eventually produce the same token, they may contain identical KV values in different physical blocks.

Assume a partially filled physical block is initially shared:

```
Physical block P = [x, y, empty, empty]
ref_count = 2

Sequence 1 → P
Sequence 2 → P
```

Sequence 1 wants to append token `a`. Because `P` is shared, Copy-on-Write occurs:

```
1. Allocate P'
2. Copy P → P'
3. Sequence 1 stops referencing P
4. Write token a's KV into P'
```

Result:

```
Sequence 1 → P' = [x, y, a, empty]
Sequence 2 → P  = [x, y, empty, empty]

P'.ref_count = 1
P.ref_count  = 1
```

Later, Sequence 2 also produces token `a`. Its block `P` is now exclusively owned, so it can write in place:

```
Sequence 1 → P' = [x, y, a, empty]
Sequence 2 → P  = [x, y, a, empty]
```

The contents are identical, but the memory is different:

```
P.block_num  != P'.block_num
```

nanoPD has no mechanism for noticing that they became identical and merging them again.

Even current vLLM generally does not merge these already-allocated duplicate blocks automatically; its documentation explicitly notes that cached blocks are not deduplicated because changing allocated block IDs would violate its append-only block-table behavior.

## If the shared block was already full

That is a different case:

```
Sequence 1 ─┐
            ├→ P = [w, x, y, z]  # full shared block
Sequence 2 ─┘
```

When Sequence 1 adds `a`, it does not copy `P`. It appends a new physical block:

```
Sequence 1 → [P, Q1(a)]
Sequence 2 → [P]
```

If Sequence 2 later adds the same token `a`:

```
Sequence 1 → [P, Q1(a)]
Sequence 2 → [P, Q2(a)]
```

Now:

- The completed prefix block `P` remains shared.
- `Q1` and `Q2` are different physical blocks.
- `Q1` and `Q2` may contain identical KV values.

This duplication is accepted because detecting and merging identical new continuations would require extra hashing, lookup, synchronization, and block-table rewriting. CoW’s main job is safe isolation, not continuous deduplication.


note: `_block_table`: dict of key=seq ids: value=physical blocks, `block_table` list of seq ids

## 02. engine

1. what does monkey patching mean
```
|   |   |
|---|---|
|**Monkey Patching** (runtime Attention replacement)|`ModelRunner._patch_attention_layers()`|
```

monkey patching: 원본 클래스나 라이브러리 소스코드를 수정하지 않고, 실행 중인 객체의 함수나 속성을 교체하는 것

```
원래:
self_attn.forward → Hugging Face Attention

patch 이후:
self_attn.forward → nanoPD paged_forward
```


일종의 oop 기술

### scheduler

```
@dataclass
class SchedulerOutput:
    prefill_group         : Optional[SequenceGroup]  # Group being prefilled this step (at most one)
    prefill_chunk_tokens  : Optional[List[int]]       # Token id slice for this prefill chunk
    prefill_start_position: int                       # Start position of the slice in the original prompt
    prefill_is_last       : bool                      # Whether this chunk is the last one for this sequence
    decode_groups         : List[SequenceGroup]       # All groups executing decode this step
```

2. why is prefill group only one while decode groups can be many
```
decode_groups = list(self.running)
```

현재 decode 중인 group은 전부 선택합니다. 각 sequence는 한 step에 token 하나만 처리합니다.

반면 prefill은:

```
prefill_group = self.prefilling[0]
```

또는:

```
candidate = self.waiting[0]
```

처럼 첫 번째 group만 선택합니다.


3. why does it clean first? i think logically, it should clean previous step's update at the last of previous step?

**Phase 1: Clean up the running queue**

Iterates over `running`. Groups where `is_finished` is true are moved to `finished` and `block_manager.free()` is called to reclaim physical blocks. The remaining groups stay in `running`.

> **Note**: `block_manager.free()` unconditionally sets the sequence status to `FINISHED_ABORTED`, which overwrites the original termination reason (`FINISHED_STOPPED`). See the [Known Issues](https://github.com/HJCheng0602/nanoPD/blob/main/nanoPD/docs/en/02-engine_en.md#known-issues) section.

Step 경계를 보면 자연스럽습니다.

```
Step N 시작
  schedule()
  forward()
  token sampling
  EOS라면 status = FINISHED_STOPPED
Step N 종료

Step N+1 시작
  schedule()
  finished sequence cleanup
```

종료 상태는 `Engine.step()` 후반부에서 결정됩니다.

```
if tok_id == eos_token_id:
    seq.status = SequenceStatus.FINISHED_STOPPED
```

또한 max-token 종료는 `step()`이 반환된 뒤 `run_until_done()`에서 설정합니다.

```
self.step()

if len(output_token_ids) >= max_tokens_per_seq:
    seq.status = FINISHED_STOPPED
```

따라서 다음 `schedule()` 시작점은 모든 종료 원인을 한 번에 확인할 수 있는 공통 지점입니다.

Cleanup을 이전 step 마지막에 해도 구현은 가능합니다. 하지만 그러면:

- EOS cleanup은 `Engine.step()` 내부에서 처리하고
- max-length cleanup은 `run_until_done()`에서 따로 처리해야 하며
- block 해제와 queue 이동 책임이 여러 곳으로 분산됩니다.

현재 방식은 다음 batch의 `decode_tokens`를 계산하기 전에 끝난 요청을 제거하는 단순한 구조입니다. 단점은 block 반환이 다음 `schedule()`까지 약간 지연된다는 것이지만, loop가 바로 다음 step으로 넘어가므로 사실상 큰 차이는 없습니다.


4. i don't get the Note part
aborted vs stop???

의미는 다음과 같습니다.

```
FINISHED_STOPPED
  정상 종료
  - EOS 생성
  - max token 도달
  - stop condition 만족

FINISHED_ABORTED
  비정상/강제 종료
  - 사용자 취소
  - OOM
  - 강제 중단
```

문제는 scheduler가 정상 종료를 감지한 뒤:

```
self.block_manager.free(seq)
```

를 호출하는데, `free()`가 무조건:

```
seq.status = SequenceStatus.FINISHED_ABORTED
```

를 수행한다는 점입니다.

결과:

```
EOS 발생
→ FINISHED_STOPPED
→ free()
→ FINISHED_ABORTED
```

즉, memory release 함수가 종료 이유까지 덮어씁니다. `free()`는 block만 release하고 기존 status를 보존하는 편이 맞습니다.

예를 들면:

```
def free(self, seq):
    ...
    # seq.status를 변경하지 않음
```

그리고 정말 abort하는 caller가 먼저:

```
seq.status = FINISHED_ABORTED
block_manager.free(seq)
```

를 호출하는 구조가 더 명확합니다.


5. why did they consider decode budget in prefill if we're going to separate p/d instances???
`BUDGET` is the per-step token count ceiling. Decode slots are reserved first; the remainder goes to prefill. If `prefill_budget <= 0`, prefill is skipped this step and only decoding runs.

**This is the essence of Continuous Batching**: prefill and decode share one forward pass, neither monopolising it; `BUDGET` dynamically allocates compute between them.

이 장에서는 아직 P/D가 분리되지 않았기 때문입니다.

```
현재 02-engine:

          하나의 GPU / 하나의 forward
         ┌─────────────────────────┐
prefill ─┤                         │
decode  ─┤                         │
         └─────────────────────────┘
```

그래서 두 workload가 같은 token budget을 경쟁합니다.

```
decode_tokens = len(self.running)
prefill_budget = self.BUDGET - decode_tokens
```

반면 진짜 P/D disaggregation에서는:

```
Prefill instance                 Decode instance
┌────────────────┐  KV transfer  ┌────────────────┐
│ prefill budget │ ─────────────→ │ decode budget  │
└────────────────┘                └────────────────┘
```

각 instance가 별도 GPU와 scheduler를 가지므로 P instance가 같은 forward 안에서 decode token을 예약할 필요가 없습니다.

따라서 이 코드는:

- P/D 분리 전 baseline engine
- continuous batching 설명용
- 이후 P/D disaggregation의 필요성을 보여주는 비교 대상

으로 보는 게 맞습니다.

그리고 문서의 “essence of Continuous Batching”은 약간 단순화된 표현입니다. Continuous batching의 본질은 request가 끝나고 들어올 때 batch 구성을 step마다 동적으로 바꾸는 것이고, prefill/decode를 같은 forward에 섞는 것은 그 구현 방법 중 하나입니다.


6. why do we need a finished queue?

```
|   |   |   |
|---|---|---|
|`finished`|`List[SequenceGroup]`|All sequences ended; results ready to be consumed|
```

=> oh i guess because there's no streaming option here.


Streaming이 없기 때문만은 아닙니다.

`finished`는 completion mailbox 역할을 합니다.

```
running
   │ EOS / max length
   ▼
finished
   │
   ▼
run_until_done()이 결과 수집
```

`run_until_done()`은 마지막에:

```
for group in self.scheduler.finished:
    results[group.request_id] = tokenizer.decode(...)
```

를 수행합니다.

완료된 group을 바로 삭제하면 다음 정보도 사라집니다.

- 어떤 `request_id`가 끝났는가
- 생성된 `output_token_ids`
- 정상 종료인지 abort인지
- 최종 결과를 누구에게 반환해야 하는가

Streaming이어도 최종 completion event는 필요합니다. 다만 production engine이라면 완료 즉시 callback/future를 resolve하고 객체를 제거할 수 있으므로, 반드시 `finished` 리스트 형태일 필요는 없습니다.

참고로 여기서 `finished`는 이름은 queue지만 실제 타입은 그냥 `List`입니다.


### paged model runner

8. i still have no idea how rope works... what is mode lol

> **Detect RoPE location**:
    - `per_layer` mode: each `self_attn` has its own `rotary_emb` (e.g. Llama, Qwen2);
    - `top_level` mode: `rotary_emb` is on the top-level `model.model` object;

RoPE는 token 위치에 따라 Q와 K vector를 회전시키는 positional encoding입니다.

매우 단순화하면:

```
position 0: 거의 회전하지 않음
position 1: 조금 회전
position 2: 더 회전
position 3: 더 많이 회전
```

수식으로는:

```
Q at position p → R(p)Q
K at position j → R(j)K
```

그래서 attention dot product가:

```
(R(p)Q) · (R(j)K)
```

가 되고, 이 값에 `p-j`, 즉 상대적인 위치 정보가 들어갑니다.

RoPE는 Q와 K에 적용하며 V는 회전시키지 않습니다.

여기서 `per_layer`와 `top_level`은 RoPE 수학 mode가 아닙니다. 단지 Hugging Face 모델 객체 안에서 `rotary_emb`가 어디에 저장됐는지를 나타내는 nanoPD 내부 flag입니다.

```
per_layer:
model.layers[0].self_attn.rotary_emb
model.layers[1].self_attn.rotary_emb
...

top_level:
model.model.rotary_emb
```

그래서 코드가 다음 중 어느 경로로 접근할지 결정합니다.

```
attn_module.rotary_emb(...)
```

또는:

```
runner.model.model.rotary_emb(...)
```

`rotary_emb(v, position_ids)`에서 `v`가 전달되지만, V를 회전한다는 뜻은 아닙니다. 주로 tensor의 dtype/device/shape 정보를 맞추기 위한 입력이고, 실제 회전은:

```
q, k = apply_rotary_pos_emb(q, k, cos, sin)
```

에서 Q와 K에만 적용됩니다.


9. don't get what "block tables" mean here..

> - Build `block_tables` (2-D tensor, shape `[num_decode, max_blocks]`) and `seq_lens` (current length of each sequence);

각 decode sequence마다 logical block → physical block mapping이 하나씩 필요합니다.

`block_size = 4`라고 해보겠습니다.

```
Sequence A:
logical 0 → physical 7
logical 1 → physical 2
logical 2 → physical 9

Sequence B:
logical 0 → physical 3
logical 1 → physical 5
```

Python list로는:

```
A = [7, 2, 9]
B = [3, 5]
```

두 sequence를 동시에 kernel에 넘기기 위해 길이를 맞춘 2-D tensor를 만듭니다.

```
block_tables = [
    [7, 2, 9],
    [3, 5, 0],  # padding
]
```

그리고:

```
seq_lens = [9, 6]
```

처럼 실제 유효 길이를 별도로 제공합니다. 따라서 B row의 마지막 `0`은 padding이며 kernel이 읽지 않습니다.

Sequence B의 position 5를 찾는다면:

```
logical_block = 5 // 4  # 1
block_offset  = 5 % 4   # 1

physical_block = block_tables[1][1]  # 5
```

즉:

```
decode sequence index
        ↓
block_tables의 row 선택
        ↓
logical block index로 physical block 선택
        ↓
block 내부 offset으로 실제 KV 찾기
```

“block tables”가 복수인 이유는 decode batch의 sequence마다 table 하나가 있기 때문입니다.

핵심은 `block_tables` 안에 이름표가 있는 게 아니라, **row 순서와 decode batch 순서를 동일하게 맞춰 놓는 것**입니다.

예를 들어 decode 대상이:

```
decode_groups = [group_A, group_B]
```

순서라면 `_current_context["decodes"]`도 같은 순서로 만듭니다.

```
decodes = [
    {"block_table": [7, 2, 9], "position": 8},  # A
    {"block_table": [3, 5],    "position": 5},  # B
]
```

그리고 ModelRunner가:

```
for i, d in enumerate(decodes):
    block_tables[i, :len(d["block_table"])] = ...
```

로 변환합니다.

```
                  logical block index
                    0   1   2
                  ┌───┬───┬───┐
decode A, row 0   │ 7 │ 2 │ 9 │
decode B, row 1   │ 3 │ 5 │ 0 │  ← 마지막 0은 padding
                  └───┴───┴───┘
```

여기서 의미는:

```
row index    = decode batch에서 몇 번째 sequence인가
column index = 그 sequence의 logical block index
저장된 값     = 실제 physical block index
```

따라서 kernel에서:

```
query[0] ↔ block_tables[0] ↔ Sequence A
query[1] ↔ block_tables[1] ↔ Sequence B
```

로 대응됩니다.

예를 들어 Sequence B의 token position `5`에 접근한다면, `block_size=4`일 때:

```
logical_block_idx = 5 // 4  # 1
offset             = 5 % 4  # 1
physical_block_idx = block_tables[1][1]  # 5
```

그래서 실제 KV 위치는 개념적으로:

```
k_cache[
    physical_block_idx,  # 5
    kv_head,
    offset,              # 1
    :
]
```

입니다.

정리하면 kernel은 다음 세 정보로 찾아갑니다.

```
sequence는?       → query의 batch/decode index i
logical block은?  → token_position // block_size
physical block은? → block_tables[i][logical_block]
block 내부 위치는? → token_position % block_size
```

즉, 별도의 `seq_id`를 GPU kernel에 넘겨서 찾는 것이 아니라, **query·block-table row·seq_lens의 순서를 똑같이 배치했다는 positional contract**로 어떤 sequence의 table인지 압니다. 이 순서가 어긋나면 다른 sequence의 KV를 읽게 되므로 치명적인 버그가 됩니다.


10. why not save k, v in decode branch??
    
>**⑥ Decode branch**
```python
q_d = q[:, :, num_prefill:, :]   # Q for the num_decode tokens
```
실제로 저장합니다. 문서에서 `q_d` 한 줄만 먼저 보여줘서 그렇게 보인 것입니다.

실제 코드는:

```
q_d = q[:, :, num_prefill:, :]
k_d = k[:, :, num_prefill:, :]
v_d = v[:, :, num_prefill:, :]
```

그리고:

```
paged_kernels.paged_kv_store(
    runner.k_cache[layer_idx],
    runner.v_cache[layer_idx],
    k_d.squeeze(0).contiguous(),
    v_d.squeeze(0).contiguous(),
    block_tables,
    positions_d,
)
```

를 호출합니다.

그 다음:

```
paged_attention_forward(...)
```

가 방금 저장한 현재 token의 K/V와 이전 token들의 K/V를 모두 읽습니다.

```
현재 step
input token → Qcurrent, Kcurrent, Vcurrent

Kcurrent/Vcurrent:
  cache에 저장
  현재 attention에서 사용
  다음 decode step에서도 재사용

Qcurrent:
  현재 attention에서만 사용
  cache하지 않음
```

KV cache라고 부르는 이유도 과거 Q는 필요 없고 K/V만 필요하기 때문입니다.

11. what is multinomial ??
확률에 따라 무작위로 항목 하나를 뽑는 연산입니다.

```
probabilities = [0.7, 0.2, 0.1]
```

이면 대략:

```
token A: 70% 확률
token B: 20% 확률
token C: 10% 확률
```

로 하나를 선택합니다.

nanoPD에서는:

```
top_k_logits, top_k_ids = torch.topk(logit, top_k)
probabilities = torch.softmax(top_k_logits, dim=-1)
sampled_idx = torch.multinomial(probabilities, num_samples=1)
```

순서입니다.

`top_k=3`이라면 상위 3개 token 중 확률적으로 뽑습니다.

하지만 기본값은:

```
top_k=1
```

이므로 후보가 하나뿐입니다.

```
probability = [1.0]
```

결과적으로 항상 가장 높은 logit의 token을 선택합니다. 즉 greedy decoding과 같습니다.


11. what is nan?
> `torch.nan_to_num()` — cleans up NaN and Inf (Qwen3 and similar models occasionally produce numerical anomalies);

NaN은 `Not a Number`의 약자로, floating-point 계산 결과가 유효한 숫자가 아닐 때 나옵니다.

예:

```
0.0 / 0.0
inf - inf
sqrt(-1)  # 실수 범위에서
```

GPU의 FP16 계산에서는 overflow나 잘못된 연산 때문에 발생할 수도 있습니다.

문제는 NaN이 쉽게 전파된다는 것입니다.

```
NaN + 3     → NaN
NaN × 100   → NaN
softmax(NaN) → NaN
```

확률에 NaN이 들어가면 `torch.multinomial()`이 정상적으로 sampling할 수 없습니다.

그래서 nanoPD는:

```
torch.nan_to_num(
    logit,
    nan=0.0,
    posinf=1e4,
    neginf=-1e4,
)
```

로 바꿉니다.

```
NaN  → 0
+Inf → 10000
-Inf → -10000
```

다만 이것은 근본적인 numerical problem을 해결하는 것이 아니라 crash를 막는 방어 코드입니다. NaN이 자주 발생한다면 dtype, Attention 구현, normalization, kernel correctness를 조사하는 것이 맞습니다.


what is ctx?

여기서 `ctx`는 특별한 framework 개념이 아니라 그냥 Engine이 직접 만든 Python dictionary입니다.

`context`의 약자로, 이번 forward에 들어간 token들이 어떤 request에 속하고 KV cache 어디에 저장돼야 하는지를 설명합니다.

## 어디서 만들어지는가?

`Engine.step()`에서 scheduler 결과를 받은 뒤 생성합니다.

```
sched = self.scheduler.schedule()
```

먼저 scheduler가 이번 step에 처리할 작업을 결정합니다.

```
prefill group: P
decode groups: A, B
```

그다음 Engine이 token들을 하나로 합칩니다.

```
input_ids = [P의 prefill tokens..., A의 decode token, B의 decode token]
```

하지만 이 flat tensor만 ModelRunner에 주면 경계 정보가 사라집니다.

```
[11, 25, 37, 91, 42]
```

ModelRunner 입장에서는 알 수 없습니다.

```
11, 25, 37은 prefill P인가?
91은 decode A인가?
42는 decode B인가?
각 sequence의 block table은 무엇인가?
각 token의 position은 무엇인가?
```

그래서 Engine이 별도의 metadata dictionary를 만듭니다.

```
ctx = {
    "num_prefill_tokens": num_prefill,
    "num_decode_tokens": len(sched.decode_groups),
    "prefills": [],
    "decodes": [],
}
```

그리고 실제 정보를 채웁니다.

```
ctx["prefills"] = [{
    "block_table": [7, 2, 9],
    "start_position": 0,
    "num_tokens": 3,
}]

ctx["decodes"] = [
    {
        "block_table": [4, 8],
        "position": 6,
    },
    {
        "block_table": [1, 5, 3],
        "position": 9,
    },
]
```

완성된 예시는:

```
ctx = {
    "num_prefill_tokens": 3,
    "num_decode_tokens": 2,

    "prefills": [{
        "block_table": [7, 2, 9],
        "start_position": 0,
        "num_tokens": 3,
    }],

    "decodes": [
        {
            "block_table": [4, 8],
            "position": 6,
        },
        {
            "block_table": [1, 5, 3],
            "position": 9,
        },
    ],
}
```

## 왜 `runner._current_context`에 저장하는가?

Engine이 다음과 같이 저장합니다.

```
self.runner._current_context = ctx
```

그 직후 Hugging Face model을 호출합니다.

```
logits = self.runner.model(
    input_ids=input_ids,
    position_ids=position_ids,
).logits
```

각 Attention layer는 monkey-patched `paged_forward()`를 실행하고:

```
ctx = runner._current_context
```

로 metadata를 가져옵니다.

전체 흐름은 다음과 같습니다.

```
Scheduler.schedule()
        │
        │ SchedulerOutput
        ▼
Engine.step()
        │
        ├── flat input_ids 생성
        ├── position_ids 생성
        ├── block table 수집
        └── ctx 생성
                │
                ▼
      runner._current_context = ctx
                │
                ▼
         runner.model(...)
                │
                ▼
   모든 Attention layer의 paged_forward()
                │
                └── runner._current_context 읽기
```

## Attention은 이것을 어떻게 사용하는가?

먼저 flat Q/K/V를 prefill 부분과 decode 부분으로 나눕니다.

```
num_prefill = ctx["num_prefill_tokens"]
num_decode = ctx["num_decode_tokens"]

q_p = q[:, :, :num_prefill, :]
q_d = q[:, :, num_prefill:, :]
```

앞의 3개가 prefill이고 뒤의 2개가 decode라면:

```
전체 Q = [P0, P1, P2, A, B]
          └───────┘  └──┘
           prefill   decode
```

그다음 `ctx["prefills"]`와 `ctx["decodes"]`에서 각 token의 block table과 position을 찾아 KV를 올바른 physical block에 저장합니다.

## “sole runtime communication channel”은 정확히 말하면?

문서 표현은 조금 뭉뚱그려져 있습니다.

실제 통신 경로는 두 단계입니다.

```
Scheduler → Engine
SchedulerOutput으로 전달

Engine → ModelRunner의 patched Attention
_current_context로 전달
```

따라서 `_current_context`는 정확히는:

> Engine이 이번 forward의 scheduling/KV metadata를 monkey-patched Attention에 전달하는 side channel

입니다.

Hugging Face의 기본 `forward()` 인자에는 nanoPD 전용 `block_tables`, sequence 경계 같은 것이 없기 때문에, model API를 크게 바꾸지 않고 정보를 전달하려고 runner attribute에 임시로 저장한 것입니다.

매 step마다 덮어씁니다.

```
runner._current_context = ctx_for_step_1
runner.model(...)

runner._current_context = ctx_for_step_2
runner.model(...)
```

이 방식은 학습용으로 단순하지만 동시에 두 forward를 실행하면 context가 서로 덮어써질 수 있으므로 thread-safe하거나 reentrant한 설계는 아닙니다. production 구현이라면 Attention metadata를 명시적인 인자나 별도의 execution context로 전달하는 편이 안전합니다.

`bt_2d = bt.unsqueeze(0).expand(n, -1).contiguous()` 

어떻게 동작해?

`bt_2d`는 하나의 sequence block table을 현재 prefill chunk의 token 수만큼 행으로 복제한 2-D tensor입니다.

예를 들어:

```
bt = torch.tensor([7, 2, 9])
n = 4
```

이라고 해보겠습니다.

## 1. 원래 `bt`

```
bt
# tensor([7, 2, 9])
```

Shape:

```
[3]
```

의미:

```
logical block 0 → physical block 7
logical block 1 → physical block 2
logical block 2 → physical block 9
```

## 2. `unsqueeze(0)`

```
bt.unsqueeze(0)
```

0번 위치에 크기 1인 dimension을 추가합니다.

```
tensor([[7, 2, 9]])
```

Shape:

```
변경 전: [3]
변경 후: [1, 3]
```

즉 row 하나짜리 2-D tensor가 됩니다.

## 3. `expand(n, -1)`

```
bt.unsqueeze(0).expand(4, -1)
```

결과:

```
tensor([
    [7, 2, 9],
    [7, 2, 9],
    [7, 2, 9],
    [7, 2, 9],
])
```

Shape:

```
[4, 3]
```

여기서:

```
4  = n, 현재 prefill chunk의 token 수
-1 = 기존 dimension 크기를 유지하라는 의미
```

즉:

```
expand(n, -1)
```

은:

```
row dimension    → n으로 확장
column dimension → 기존 block table 길이 유지
```

입니다.

## 왜 token마다 같은 block table을 넣는가?

현재 chunk의 token은 모두 같은 sequence에 속합니다.

```
token position 4 → block table [7, 2, 9]
token position 5 → block table [7, 2, 9]
token position 6 → block table [7, 2, 9]
token position 7 → block table [7, 2, 9]
```

`paged_kv_store()`는 각 token마다:

```
해당 token의 block table
해당 token의 absolute position
해당 token의 K/V
```

를 한 row씩 받도록 설계됐습니다.

예:

```
bt_2d = [
    [7, 2, 9],  # token 0용
    [7, 2, 9],  # token 1용
    [7, 2, 9],  # token 2용
    [7, 2, 9],  # token 3용
]

positions = [4, 5, 6, 7]
```

Kernel은 token `i`에 대해 대략:

```
position = positions[i]
logical_block = position // block_size
physical_block = bt_2d[i][logical_block]
block_offset = position % block_size
```

를 수행합니다.

## 4. `.contiguous()`

중요한 부분입니다.

`expand()`는 기본적으로 실제 데이터를 복사하지 않습니다. 같은 row를 여러 번 바라보는 view를 만듭니다.

```
expand 결과의 각 row
   └── 모두 원래 bt의 같은 메모리를 바라봄
```

개념적으로:

```
row 0 ─┐
row 1 ─┤
row 2 ─┼──→ [7, 2, 9]
row 3 ─┘
```

이것이 가능한 이유는 확장된 dimension의 stride를 `0`으로 만들기 때문입니다.

```
expand 후 stride ≈ (0, 1)
```

하지만 custom CUDA kernel은 보통 일반적인 연속 메모리 layout을 기대합니다. 그래서:

```
.contiguous()
```

를 호출해 실제로 연속된 2-D tensor를 만듭니다.

```
[7, 2, 9, 7, 2, 9, 7, 2, 9, 7, 2, 9]
```

최종적으로:

```
bt_2d = bt.unsqueeze(0).expand(n, -1).contiguous()
```

는 다음 의미입니다.

> 1-D block table을 row 하나로 만든 다음, 현재 token 수만큼 확장하고, CUDA kernel이 읽기 좋은 연속 메모리로 materialize한다.

참고로 아래 코드도 같은 값을 만들지만:

```
bt.repeat(n, 1)
```

`repeat()`은 처음부터 실제 데이터를 복제합니다. `expand()` 후 `contiguous()`도 최종적으로는 복사되므로 여기서는 메모리 결과가 거의 동일하지만, 작성자가 tensor shape 변환 의도를 더 명시적으로 표현한 것으로 볼 수 있습니다.


## cost model

where $I$ = input length, $O$ = output length

$\alpha$ = time for single prefill ($I$) token
the total latency of prefill is T_prefill(I) = $\alpha \times I$

For example, if
α = 0.1247 ms/token
L = 512

T_prefill = 0.1247 × 512
          ≈ 63.8 ms


T_decode_step = beta

β = 51.56 ms
output_len = 200

T_decode_total = 51.56 × 200
               = 10,312 ms

So alpha and beta are hardware-dependent variables -- how capable your hardware is to handle prefill / decode tokens, while the workload(different size of L, O) weights on that character.


$\gamma$ 


### profiler


1. what is T_interference?

T_interference  : Dict[Tuple, float]        # (chunk_size, decode_batch) → extra latency (ms)

=> so it's the stall happened to decode batch because of long prefill?


### analytical


### route

