As I was learning Triton, I struggled a bit with array programming since I haven't internalize it enough in the past. Before even diving into Triton, I figured out, it's worthy to explain array programming and internalizing to _think in shapes_.

Visualizing the geometric shape of each tensor is useful when you are starting, but eventually you need to internalize array programming: a more abstract, pattern-based way of reasoning in terms of semantic axes, broadcasting, reductions, indexing, and transformations rather than trying to picture every tensor geometrically.

So what is array programming?

Based on this great article I've read recently, the core principles of NumPy can be summarized into these three:
- Vectorization
- Broadcasting
- Index Slicing

## Vectorization

Vectorization is a powerful ability to express operations as occurring on entire arrays rather than their individual elements. Practically speaking it's using arrays instead of for loops and bring massive performance gains.

Here’s a concise definition from Wes McKinney:

> This practice of replacing explicit loops with array expressions is commonly referred to as vectorization. In general, vectorized array operations will often be one or two (or more) orders of magnitude faster than their pure Python equivalents, with the biggest impact [seen] in any kind of numerical computations. [[source](https://www.safaribooksonline.com/library/view/python-for-data/9781449323592/ch04.html)]

`axis` refers to the axis _along which_ a function gets called.

### Shape methods

```python
x.shape       # shape of the tensor
x.ndim        # number of ranks (dimensions)
x.size(dim)   # size of a dimension (e.g. x.size(1) = size of second dim)
x.stride()    # how many elements we skip for each dims
x.numel()     # entire elements inside a tensor
```

For example,

```bash
>>> import torch
>>> x = torch.tensor([[1,2,3],[4,5,6]])
>>> x.shape
torch.Size([2, 3])
>>> x.ndim
2
>>> x.size(0)
2
>>> x.size(1)
3
>>> x.stride()
(3, 1)
>>> x.numel()
6
```

### Reshaping and axis transformation

reshape: keeps the total element size(`x.numel()`) but changes shape. Tries to share memory before and copies if that's not possible.

```python
x = torch.arange(24).reshape(2, 3, 4)
```


view: similar to reshape but only works when memory is shared.

flatten / unflatten: concatenates all dimensions into one. Optionally can use `start_dim` on where to reduce.

```python
x.flatten()            # (2,3,4) -> (24,)
x.flatten(start_dim=1) # (2,3,4) -> (2,12)
x.unflatten(1, (3,4))  # (2,12) -> (2,3,4)
```



unsqueeze
squeeze
transpose
permute
movedim
contiguous

## Broadcasting

**Broadcasting** allows arrays or tensors with different shapes to participate in the same element-wise operation without being explicitly expanded. NumPy, PyTorch, and Triton **compare shapes from the rightmost dimension to the left.**

Two dimensions are compatible when:

- they are equal
- one of them is `1` or
- one shape has fewer dimensions, in which case the missing leading dimensions are treated as `1`.

For example:

```text
(3, 2)
   (2)  →  (1, 2)
```

These shapes are broadcast-compatible, whereas `(3, 2)` and `(3,)` are not, because their rightmost dimensions are `2` and `3`.

Some exercises:

```
[3, 4] + [3, 4] -> O (case 1)
[3, 4] + [1, 4] -> O (case 2)
[3, 4] + [4]    -> O (case 3)
[3, 4] + [3, 2] -> X (right-most is not compatible)
```

Since `[B0, 1]` and `[1, B1]` satisfies case 2, we can automatically broadcast each shape into `[B0, B1]` (copy `B1` columns for left, copy `B0` rows for right) and operate on each elements.

If you still feel unsure about broadcasting, strongly recommend you reading this secction(https://realpython.com/numpy-array-programming/#broadcasting). While it's about NumPy, Triton shares the same array programming philosophy and this will help you adapt this mindset.

### How to expand dimensions

In Triton, 명시적으로는 `tl.expand_dims(x, axis)`나 `tl.unsqueeze(x, axis)`도 사용할 수 있다.

What are these?

```
[:, None]  -> column shape  (N, 1)
```

takes all elements into row and insert a new dimension on the column side, which ends up with 1 column with multiple rows (vertically long).

```
[None, :]  -> row shape     (1, N)
```

takes all elements into column and insert a new dimension on the row, which ends up with 1 row with multiple columns (horizontally long).

More practically speaking, think of `None` as expanding dimension of size 1 and `:` as all the elements. So based on the current shape (e.g. `(2,3)`) if `[None,:]`, add another dimension on the left (e.g. `(1,6)`), if `[:,None]`, add another dimension on the right(e.g. `(6,1)`). What if `[None,:,None]`? Shape would be `(2,1,3)`!


## Slicing


numpy view and copy

Without touching underlying data, NumPy can make one array appear to change its datatype and shape.

An array created this way is a _view_, and NumPy often exploits the performance gain of using a view versus making a new array.

using `view()` = same memory, and calculates a bit more overhead on accessing data
그러니까 variable은 만들되, column 크기를 갖는 row 하나를 선택해서 row의 index의 시작을 가리키는 variable을 만든 후 그 주소에 column offset을 더한다
`y[1][3] ≈ *(base + 1*row_stride + 3*col_stride)`

using `copy()` = faster access, more memory usage

A potential drawback is that writing to a view can alter the original as well. If this is a problem, NumPy instead needs to create a physically distinct array – a [`copy`](https://docs.python.org/3/library/copy.html#module-copy "(in Python v3.14)").

All arrays generated by basic slicing are always [views](https://numpy.org/doc/stable/glossary.html#term-view) of the original array.

Care must be taken when extracting a small portion from a large array which becomes useless after the extraction, because the small portion extracted contains a reference to the large original array whose memory will not be released until all arrays derived from it are garbage-collected.

`x[i]`는 축 하나를 없애지만 `x[i:i+1]`은 길이 1인 축을 유지해서, 이후 연산이 항상 같은 rank를 기대할 때 유용하다. 예를 들어 `(batch, hidden)`에서 `x[i]`는 `(hidden,)`, `x[i:i+1]`은 `(1, hidden)`이라 batch dimension이 보존된다. 메모리 관점에선 view라 거의 공짜지만, 원본 전체 버퍼를 붙잡는 문제가 있을 수 있으니 작은 조각만 오래 보관할 때는 `.copy()`가 낫다.



# Patterns

Can you tell me like the 80 to 90% of APIs and patterns such as reduction or transformation, etc. that are worth to understand very deeply and will pay off on any kinds of Triton programs and flash attention or like other quantization algorithms, etc.


Yes. The useful 80–90% is not a huge collection of APIs. It is roughly **eight recurring computation patterns**, expressed through about 25–35 PyTorch operations.

The central question is always:

> Which semantic axes exist, which axes interact, which axes are reduced, and how are elements laid out in memory?

## 1. Shape and stride reasoning

Learn these first:

```python
x.shape
x.ndim
x.size(dim)
x.stride()
x.numel()
```

For every tensor, be able to annotate the axes:

```python
q: [B, H, T, D]
#    batch
#       head
#          token
#             head feature
```

Then understand its address formula. For a four-dimensional tensor:

```text
address(b,h,t,d)
= base
+ b * stride_B
+ h * stride_H
+ t * stride_T
+ d * stride_D
```

This is directly transferable to Triton:

```python
offsets = (
    b * stride_b
    + h * stride_h
    + rows[:, None] * stride_t
    + cols[None, :] * stride_d
)
```

Deep understanding means you can predict:

- the shape of every intermediate;
    
- whether the last dimension is contiguous;
    
- which dimension should be assigned to `tl.arange`;
    
- whether adjacent Triton lanes access adjacent memory.
    

This is more important than memorizing Triton syntax.

---

## 2. Reshaping and transforming axis

### `reshape`
Changes the shape while preserving the number of elements; returns a view when possible, otherwise a copy (`[2,3] → [3,2]`). `view`: Changes shape while sharing the same storage, but fails if the strides are incompatible.

### `flatten`
Merges multiple dimensions into one (`[2,3,4] → [24]`). `unflatten`: Splits one dimension into multiple dimensions (`[24] → [2,3,4]`).

* `unsqueeze(dim)`: Adds a dimension of size 1 (`[3,4] → [3,1,4]`). `squeeze(dim)`: Removes a dimension of size 1 (`[3,1,4] → [3,4]`).
* `transpose(a,b)`: Swaps two dimensions. `permute(...)`: Specifies the complete order of all dimensions. `movedim(src,dst)`: Moves selected dimensions while preserving the relative order of the others.
* `contiguous()`: Copies the data into contiguous memory when operations such as `transpose` or `permute` make the logical dimension order differ from the physical memory order. The key rule is: use `reshape/view` to change shape, `unsqueeze/squeeze` to add or remove dimensions, and `transpose/permute/movedim` to reorder dimensions.



These operations answer questions such as:

- Should two axes be merged?
- Should one axis become several axes?
- Which axis should become the reduction dimension?
- Which dimension should be physically contiguous?

Example:

```python
x = torch.randn(B, T, H * D)

q = x.reshape(B, T, H, D)
q = q.permute(0, 2, 1, 3)

# [B, T, H*D]
#       ↓ reshape
# [B, T, H, D]
#       ↓ permute
# [B, H, T, D]
```

The critical distinction is:

```python
reshape/view    # changes logical interpretation
permute         # changes axis order and strides
contiguous      # physically reorganizes memory
```

A permutation is normally metadata-only. But the resulting tensor may have inconvenient strides. Calling `contiguous()` materializes (actually create/store in a separate memory) a reordered copy.

This matters constantly in attention and quantization because the mathematically convenient layout and the memory-efficient layout are not always the same.

---

## 3. Broadcasting and singleton dimensions

Core APIs and syntax:

```python
unsqueeze
None indexing
expand
broadcast_to
```

Example:

```python
x:     [B, T, D]
scale:       [D]

y = x * scale
# scale behaves as [1, 1, D]
```

A more explicit version:

```python
scale = scale[None, None, :]
y = x * scale
```

For two-dimensional interaction:

```python
rows = torch.arange(M)[:, None]   # [M, 1]
cols = torch.arange(N)[None, :]   # [1, N]

matrix = rows + cols              # [M, N]
```

This exact pattern appears everywhere in Triton:

```python
offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

offsets = offs_m[:, None] * stride_m + offs_n[None, :] * stride_n
```

Deeply understand:

- dimensions align from the right;
- size `1` dimensions can expand;
- `expand` creates a logical view, while `repeat` physically duplicates data;
    
- broadcasting may be free logically but can still cause expensive output materialization.
    

In Triton, `[:, None]` and `[None, :]` should eventually feel completely natural.
즉 

## 4. Elementwise map operations

Core operations:

- `+ - * /`: 원소별 덧셈, 뺄셈, 곱셈, 나눗셈이다. `exp(x)=e^x`, `log(x)=ln(x)`, `sqrt(x)=√x`, `rsqrt(x)=1/√x`이다.
- `abs(x)`: 절댓값. `minimum(a,b)` / `maximum(a,b)`: 각 위치에서 더 작은 값 / 큰 값을 선택한다.
- `clamp(x, min, max)`: 값을 범위 안으로 제한한다. 예: `clamp([-2, 3, 10], 0, 5) → [0, 3, 5]`.
- `round(x)`: 가장 가까운 정수, `floor(x)`: 아래 정수, `ceil(x)`: 위 정수로 보낸다. 예: `2.7 → round 3, floor 2, ceil 3`.
- `sigmoid(x)=1/(1+e^{-x})`: 모든 실수를 `0~1` 사이로 압축하며, `sigmoid(0)=0.5`이다.

These implement the “map” part of map-reduce algorithms.

Examples include:

```python
y = torch.exp(x)
y = x * scale + bias
y = torch.clamp(torch.round(x / scale), -127, 127)
```

Elementwise computations are usually the easiest kernels to fuse because each output element **depends only on corresponding input elements**.

Common kernel skeleton:

```text
generate indices
→ load several arrays
→ broadcast parameters
→ perform elementwise expression
→ store result
```

This covers activation functions, dequantization, bias addition, residual operations, rotary embeddings, and many preprocessing kernels.

---

## 5. Reductions

Core APIs:

- `sum`: 값을 모두 더함. `amax` / `amin`: 최댓값 / 최솟값. `mean`: 평균.
- `var`: 분산, 즉 값들이 평균에서 얼마나 퍼져 있는지 측정. `var_mean`: 분산과 평균을 한 번에 반환.
- `argmax`: 최댓값 자체가 아니라 **최댓값의 인덱스**를 반환. 예: `[2, 9, 4] → 1`.
- `logsumexp(x)`: `log(sum(exp(x)))`를 수치적으로 안정하게 계산하며 softmax에서 자주 사용.
- `any`: 하나라도 `True`면 `True`. `all`: 전부 `True`여야 `True`; 이 연산들은 보통 `dim`을 지정해 특정 축만 줄이는 reduction 연산이다.

The most important parameters are:

```python
dim= # which dimension to remove
keepdim= # keep the dimension as 1 even after using that dim as reduction
```


Example:

```python
x: [B, T, D]

m = x.amax(dim=-1, keepdim=True)
# m: [B, T, 1]

y = x - m
# broadcast [B,T,1] over D
```

The standard pattern is:

```text
map → reduce → broadcast result back → map
```

Softmax:

```python
m = x.amax(dim=-1, keepdim=True)
e = torch.exp(x - m)
s = e.sum(dim=-1, keepdim=True)
y = e / s
```

Layer normalization:

```python
mean = x.mean(dim=-1, keepdim=True)
var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
y = (x - mean) * torch.rsqrt(var + eps)
```

Quantization:

```python
scale = x.abs().amax(dim=-1, keepdim=True) / 127
q = torch.round(x / scale).clamp(-127, 127)
```

Reductions are central to:

- softmax;
- normalization; 
- quantization scale computation;
- top-k and sampling;
- attention;
- loss functions;
- statistics and calibration.

For Triton, understand that reductions are local to a program instance. You must decide how much of the reduction dimension one program owns.

---

## 6. Tensor contractions: matmul, batched matmul, and einsum

Core APIs:

* `@`는 Python의 행렬곱 연산자이며, PyTorch에서는 거의 `torch.matmul(a, b)`와 같다.
* `torch.matmul`: 가장 범용적이다. 벡터·행렬·배치 행렬을 처리하고, 앞쪽 batch 차원은 broadcasting한다.
* `torch.mm`: 오직 2D 행렬끼리만 계산한다. `[M,K] @ [K,N] → [M,N]`.
* `torch.bmm`: 오직 3D batch 행렬곱이다. `[B,M,K] @ [B,K,N] → [B,M,N]`; batch broadcasting은 하지 않는다.
* `torch.einsum`: `"bmk,bkn->bmn"`처럼 축 이름으로 곱하고 합칠 축을 직접 표현하는 범용 문법이며, 복잡한 transpose·reduction을 한 줄로 쓸 때 유용하다.

The essential abstraction is:

> Preserve some axes, create some output axes, and reduce over a shared axis.

Matrix multiplication:

```python
A: [M, K]
B: [K, N]

C = A @ B
# C: [M, N]
# K is reduced
```

Attention scores:

```python
q: [B, H, Tq, D]
k: [B, H, Tk, D]

scores = q @ k.transpose(-1, -2)
# [B, H, Tq, Tk]
# D is reduced
```

Weighted value aggregation:

```python
probs: [B, H, Tq, Tk]
v:     [B, H, Tk, D]

out = probs @ v
# [B, H, Tq, D]
# Tk is reduced
```

For `einsum`, do not focus on memorizing syntax. Use it to explicitly describe axis behavior:

```python
scores = torch.einsum("bhtd,bhsd->bhts", q, k)
```

Read it as:

- `b` and `h` are batch-like preserved axes;
    
- `t` and `s` become output axes;
    
- `d` appears only in the inputs, so it is reduced.
    

In Triton, this becomes tiling over the familiar `M`, `N`, and `K` dimensions using `tl.dot`.

## 7. Boolean masks and conditional selection

Core APIs:

* `torch.where(cond, a, b)`: 조건이 `True`인 곳은 `a`, 아니면 `b`를 선택한다. `torch.where(x > 0, x, 0)`은 ReLU처럼 동작한다.
* `masked_fill(mask, value)`: mask가 `True`인 위치를 특정 값으로 채운다. Attention에서 미래 위치를 `-inf`로 막을 때 자주 쓴다.
* `triu` / `tril`: 행렬의 위쪽 삼각형 / 아래쪽 삼각형만 남긴다. causal mask 생성에 `triu`가 자주 쓰인다.
* `isfinite`: 값이 `NaN`, `+inf`, `-inf`가 아닌 정상적인 유한수인지 검사한다. `< <= == !=`는 원소별 비교 후 boolean tensor를 만든다.
* `logical_and(a,b)` / `logical_or(a,b)`: 두 boolean 조건이 모두 참인지 / 하나라도 참인지 원소별로 계산한다.


Example causal mask:

```python
T = 4
rows = torch.arange(T)[:, None]
cols = torch.arange(T)[None, :]

mask = cols <= rows
```

Result:

```text
[[1, 0, 0, 0],
 [1, 1, 0, 0],
 [1, 1, 1, 0],
 [1, 1, 1, 1]]
```

Apply it:

```python
scores = scores.masked_fill(~mask, float("-inf"))
```

In Triton, masks serve two distinct purposes.

First, they represent algorithmic conditions:

```python
causal_mask = key_position <= query_position
```

Second, they prevent out-of-bounds memory access:

```python
valid = offsets < n
x = tl.load(x_ptr + offsets, mask=valid, other=0.0)
```

Understanding this distinction is important. A boundary mask protects memory; a causal mask changes the mathematical result.

## 8. Index construction, gather, and scatter

Core APIs:

`arange`: 일정 간격의 정수/실수 sequence 생성, 예: `torch.arange(4) → [0,1,2,3]`; `index_select(x, dim, idx)`: 한 축에서 같은 index 목록을 전체 tensor에 적용해 선택한다.
`gather(x, dim, idx)` / `take_along_dim(x, idx, dim)`: 위치마다 서로 다른 index를 사용해 값을 가져온다; 예를 들어 각 행에서 다른 column을 고를 수 있으며, `take_along_dim`은 NumPy 스타일로 shape broadcasting이 조금 더 자연스럽다.
`scatter(dim, idx, src)`: `gather`의 반대로 `src` 값을 index가 지정한 위치에 써 넣고, 같은 위치가 중복되면 결과를 신뢰하기 어렵다; `scatter_add`는 중복 위치의 값들을 더해서 넣는다.
`nonzero`: 0이 아니거나 `True`인 원소의 좌표를 반환한다; 예: `[0,5,0,2].nonzero() → [[1],[3]]`.

Gather means:

> For every output position, provide the index of the input element to read.

Example:

```python
x = torch.tensor([
    [10, 20, 30],
    [40, 50, 60],
])

indices = torch.tensor([
    [2, 0],
    [1, 1],
])

y = torch.gather(x, dim=1, index=indices)
# [[30, 10],
#  [50, 50]]
```

Scatter is the reverse direction:

> For every source element, provide the output location where it should be written or accumulated.

This pattern appears in:

- KV-cache block tables;
    
- vocabulary lookup;
    
- token routing in MoE;
    
- sampling;
    
- speculative decoding acceptance;
    
- sparse updates;
    
- quantization lookup tables;
    
- paged attention.
    

In Triton, many “gather” operations are simply explicit pointer construction:

```python
physical_block = tl.load(block_table_ptr + logical_block)
address = cache_ptr + physical_block * block_stride + offset
value = tl.load(address)
```

So pointer arithmetic is essentially generalized gather.

---

## 9. Grouping, chunking, and tiling

Core APIs:

* `reshape`: 원소 수를 유지하면서 shape을 바꾼다. 예: `[2,3] → [3,2]`.
* `split`: 지정한 크기들로 tensor를 나눈다. `chunk`: tensor를 가능한 한 비슷한 크기의 여러 조각으로 나눈다.
* `narrow`: 특정 축에서 연속된 구간만 잘라낸다. 예: `narrow(dim=1, start=2, length=3)`.
* `pad`: tensor 바깥에 값을 덧붙인다. 예: 이미지 가장자리에 0을 추가.
* `unfold`: sliding window를 만든다. 예: `[1,2,3,4]`에 `size=2, step=1`이면 `[[1,2],[2,3],[3,4]]`.

This is especially important for quantization.

Suppose the last dimension has size `D = 128`, and quantization uses groups of 32:

```python
x: [M, 128]

xg = x.reshape(M, 4, 32)
# [rows, groups, values_per_group]
```

Then compute one scale per group:

```python
scale = xg.abs().amax(dim=-1, keepdim=True) / 127
# [M, 4, 1]

q = torch.round(xg / scale).clamp(-127, 127).to(torch.int8)
# [M, 4, 32]
```

This combines:

- axis splitting;
    
- reduction;
    
- broadcasting;
    
- elementwise transformation;
    
- dtype conversion.
    

Triton uses the same grouping idea physically:

```text
global tensor
→ divide into blocks
→ one program handles one block
→ block divided among lanes
```

Learn to translate between:

```text
logical group size
physical block size
reduction tile size
```

They are related, but not necessarily identical.

---

## 10. Numerical stability and dtype transformations

Core APIs:

```python
to
float
half
bfloat16
type_as
torch.finfo
clamp
round
ldexp
frexp
bitwise_and
bitwise_or
bitwise_left_shift
bitwise_right_shift
```

The essential pattern is:

```text
load low-precision data
→ accumulate or reduce in higher precision
→ convert back at the end
```

For example:

```python
x_fp32 = x.float()
mean = x_fp32.mean(dim=-1, keepdim=True)
y = (x_fp32 - mean).to(x.dtype)
```

Softmax normally computes exponentials and sums in FP32 even when inputs are FP16 or BF16.

For quantization, learn:

```python
q = round(x / scale)
q = clamp(q, qmin, qmax)
x_approx = q * scale
```

Also learn integer packing:

```text
two 4-bit values → one 8-bit integer
```

Conceptually:

```python
packed = low_nibble | (high_nibble << 4)

low = packed & 0xF
high = (packed >> 4) & 0xF
```

Bitwise operations are not required for ordinary attention, but they become essential for INT4, FP4, and custom quantization formats.

---

# The eight kernel skeletons worth recognizing

Almost every kernel you encounter will resemble one of these:

```text
1. Map
   load → elementwise operation → store

2. Row reduction
   load row → sum/max/mean → store scalar

3. Map-reduce-map
   load row → reduce statistics → normalize/quantize → store row

4. Tiled contraction
   load A tile and B tile → dot → accumulate → store C tile

5. Gather-compute-scatter
   load indices → gather values → compute → scatter results

6. Layout transformation
   map output indices to differently strided input indices

7. Online tiled reduction
   process several blocks while maintaining compact running state

8. Scan
   each output depends on a prefix of previous elements
```

FlashAttention is predominantly skeletons 4 and 7.

Quantization is predominantly skeletons 3, 5, and sometimes 6.

MoE routing is predominantly skeletons 5 and 4.

Normalization is skeleton 3.

KV-cache manipulation is skeletons 5 and 6.

---

# The specific pattern behind FlashAttention

FlashAttention sounds complicated, but its array-programming ingredients are limited:

```text
Q block × K blockᵀ
→ reduction over D
→ causal/boundary masking
→ rowwise maximum
→ exponentiation and rowwise sum
→ probability block × V block
→ online update of rowwise state
```

Its running state is approximately:

```python
m       # rowwise running maximum
l       # rowwise running exponential sum
acc     # rowwise running weighted value
```

For each K/V tile:

```python
scores = q_block @ k_block.T

m_new = maximum(m, scores.max(dim=-1))

p = exp(scores - m_new[:, None])

l_new = exp(m - m_new) * l + p.sum(dim=-1)

acc_new = (
    exp(m - m_new)[:, None] * acc
    + p @ v_block
)
```

This uses only:

- broadcasting;
    
- matrix multiplication;
    
- rowwise reduction;
    
- masking;
    
- elementwise operations;
    
- online state updates.
    

That is why mastering the earlier patterns pays off so strongly.

