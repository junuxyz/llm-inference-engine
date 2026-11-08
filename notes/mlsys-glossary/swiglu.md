SwiGLU: 

up projection: W_1 x, SiLU(W_2 x)
h = W_1 x * SiLU(W_2 x)
down projection: W_3 x h

where W_1, W_2 is [n, d] and W_3 is [d, n].
and
$$\operatorname{SiLU}(W_2 x) = (W_2 x) \odot \sigma(W_2 x)$$
