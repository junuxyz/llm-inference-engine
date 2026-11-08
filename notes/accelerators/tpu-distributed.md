
notes based on Jax Scaling Book and Pallas Documentation.


![Pasted image 20260924164938](../../assets/notes/tpu-distributed/tpu-distributed-1.png)

TPU and its TensorCore (chip) consists of
1. memory spaces: tensor data (e.g. model weight) resides
   - HBM = device memory
   - VMEM (vector memory): a cache meant for storing vector and array values, and scalar memory
   - SMEM (scalar memory): a cache designed to store scalar values
1. registers: temporarily store scalar and array values (like a buffer)
	- VREG: vector registers - store array(tensor) values. Values from VMEM is respectively loaded into VREG.
	- SREG: scalar registers - store scalar values. Values from SMEM is repsectively loaded to SREG.
2. compute units: does computation (usually matmuls in machine learning) with values in registers
	- scalar unit
	- VPU (vector unit)
	- MXU (matrix unit)

each of these can operate asynchronously, managed by TPU compiler. To the perspective of programmer, TPU program is **single-threaded**.

pipelining is not allowed unless the `memory_space` is marked as `VMEM`.


shard map
map a function over shards of data.


## matmul simulation (v5e)

[tpu-v5e-matmul-sim.html](tpu-v5e-matmul-sim.html) — interactive sim of the same tiled-matmul idea at two scales:
- **chip**: Pallas-style `(i, j, k)` grid, HBM→VMEM DMA double-buffered against MXU compute. Tile intensity `b/2` vs v5e ridge ≈ 240 FLOPs/byte decides whether pipelining can hide HBM.
- **pod**: one row of the 16×16 torus as a ring doing a collective matmul (each chip computes with the B shard it holds while passing it to its neighbor over ICI) vs. all-gather-then-matmul. Comm hides only when `M/P ≳ 197e12 / ICI_bw` (≈4378 one-way, ≈2189 bidirectional).
