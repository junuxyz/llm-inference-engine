`install_hybrid_coordinator_hooks(vllm_config)`는 **vLLM 모듈의 이름을 TPU 구현으로 바꿔 치기하는 함수**예요. 인자 `vllm_config`는 설정 객체를 넘기는 자리지만, 함수 본문에서는 사용하지 않아요.

실제 코드(`tpu_inference/core/hybrid_coordinator.py:736-756`)는 다음 일을 해요.

1. `vllm.v1.core.kv_cache_coordinator`의 `get_kv_cache_coordinator`를 `tpu_get_kv_cache_coordinator`로 바꿔요.
2. `vllm.v1.core.kv_cache_manager`에도 같은 함수를 넣고, `KVCacheManager` 이름을 `TPUKVCacheManager`로 바꿔요.
3. 이미 `sys.modules`에 올라와 있는 `scheduler`와 `async_scheduler` 모듈의 `KVCacheManager`도 같은 방식으로 바꿔요.
4. 전역 플래그 `_HOOKS_INSTALLED = True`로 설정하고 로그를 남겨요.

**인자에 대해 정확히 말하면**

- 시그니처는 `vllm_config: Any | None = None`이라 생략해도 돼요.
- 본문에서 `vllm_config`를 읽거나 저장하지 않아요. 호출하는 쪽에서 넘겨도 결과가 같아요.
- 호출 쪽(`maybe_install_hybrid_coordinator_hooks`, 733행)은 `cache_config` 조건을 확인한 뒤에만 이 함수를 불러요. 그래서 설정에 따라 설치 여부가 갈리는 건 호출 쪽 조건이 결정해요.

이 함수는 설정값을 어디에도 기록하지 않아요. 기록은 다른 함수들이 해요. 예를 들어 `propagate_mamba_num_blocks`가 `mamba_num_blocks`를 설정 객체와 전역 변수에 써요.

**한 줄 요약:** `vllm_config`는 "설치 조건 판단용으로 넘어오지만 실제 patch 동작에는 쓰이지 않는 인자"예요.

설정값을 저장하는 게 아니라 **vLLM 모듈 객체의 속성을 바꿔치기**한다. 이 효과는 `sys.modules`에 사는 것이므로 **이 Python 프로세스 안에서만** 유효하다. 새 프로세스(spawn)는 vllm 모듈을 처음부터 다시 import 하므로 원래 함수로 돌아간다.
