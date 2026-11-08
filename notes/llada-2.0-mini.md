


config.py
```python
        DLLM_PARAMS = {
            "LLaDA2MoeModelLM": {"block_size": 32, "mask_id": 156895},
        }
```

공식 모델도 `block_length=32`, `steps=32`, `threshold=0.95`를 권장

```
LLaDA2MoeModelLM / ModelRunner
→ logits 계산

LowConfidence / JointThreshold
→ logits를 보고 mask를 token으로 변경
```

```
x = torch.argmax(logits, dim=-1)
new_input_ids = torch.where(transfer_index, x, input_ids)
```

각 row의 argmax와 confidence가 다음과 같다고 하자.

| 위치 | 현재 token | argmax prediction | confidence |
|---:|---|---|---:|
| 4 | MASK | `"It"` | 0.99 |
| 5 | MASK | `"is"` | 0.70 |
| 6 | MASK | `"4"` | 0.40 |
| 7 | MASK | `"."` | 0.30 |
Threshold가 0.95이므로 "It"만 확정된다.

Current block은 bidirectional attention이므로 "It"의 새로운 embedding과 K/V가 다른 모든 위치에 영향을 준다.

