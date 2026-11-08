Let's talk about parallelism. If we consider only the Transformer layers, it is a model with $L$ layers operated on tensor of shape $[B, S, D]$ where $B$ is batch, $S$ is sequence length, and $D$ is the hidden dimension of each token. Roughly speaking, Parallelism methods are just bunch of methods on how to shard these 4 axis ($L, B, S, D$) to distributed set of GPUs.

![Pasted image 20260510224103](../assets/notes/distributed-training/distributed-training-1.png)
Figure: slide from https://cs231n.stanford.edu/slides/2025/lecture_11.pdf

