

attention 수식




$$Q=XW_Q,\ K=XW_K,\ V=XW_V$$
$$A_h=\operatorname{softmax}\left( \frac{\operatorname{RoPE}(Q_h)\operatorname{RoPE}(K_h)^\top}{\sqrt{d_k}}+M \right)$$
$$O_h=A_hV_h$$
$$O=\operatorname{Concat}(O_1,\ldots,O_H)W_O$$

$$Q=XW_{QD} W_{QU},\ K=XW_{KD} W_{KU},\ V=XW_{VD} W_{VU}$$
$$A_h=\operatorname{softmax}\left( \frac{\operatorname{RoPE}(Q_h)\operatorname{RoPE}(K_h)^\top}{\sqrt{d_k}}+M \right)$$
$$O_h=A_hV_h$$
$$O=\operatorname{Concat}(O_1,\ldots,O_H)W_O$$




Q. pytorch의 matmul에서는 왜 b h t d로 하는건데? 그냥 예를 들어 누가 면접에서 왜 transpose(1,2) 하는거에요? 라고 물어본다면?

PyTorch의 `matmul`은 마지막 두 차원을 행렬곱 차원으로 사용하고, 나머지 차원은 Batch 차원으로 처리하기 때문입니다.

Multi-Head Attention에서는 각 Head마다 독립적으로 토큰 간 Attention을 계산해야 하므로 `[B,T,H,D]`를 `[B,H,T,D]`로 Transpose합니다.

이렇게 하면 `[B,H]`는 Batch 차원이 되고, `[T,D] @ [D,T] → [T,T]` 행렬곱을 각 Head에서 병렬로 수행할 수 있습니다.

Token도 Prefill에서 병렬화할 수 있어.

정확히는 Attention을 행렬곱 \([I,J]@[J,K]\) 형태로 계산하기 위해 Transpose하는 것이야.

$[ \underbrace{[B,H,T,D]}_Q @ \underbrace{[B,H,D,T]}_{K^\top} \rightarrow [B,H,T,T] ]$

여기서 각 차원의 역할은 다음과 같아.

- B, H: 독립적인 Batched MatMul 차원
- T (Query): 행렬곱의 \(I\) 차원
- D: Reduction이 일어나는 \(J\) 차원
- T (Key): 행렬곱의 \(K\) 차원

즉, 면접에서는 **"PyTorch matmul이 마지막 두 차원을 행렬곱에 사용하기 때문에, Head를 Batch 차원으로 옮기고 Token과 Head Dimension을 행렬곱 차원으로 배치하기 위해 Transpose합니다"**라고 답하면 돼.