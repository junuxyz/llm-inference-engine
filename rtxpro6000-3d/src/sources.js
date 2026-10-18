// Every source the app cites: key -> [short label, URL]. Code sources are pinned to the commit read.
// Exact figures and the discrepancies between sources are recorded in ACCURACY_AUDIT.md.
const GH = (repo, sha, path) => `https://github.com/${repo}/blob/${sha}/${path}`;
const VLLM = '371745ebd6c12f314402c6c319de2e7ef82c2981';
const FI = '5b0f0ca978ef28d05d71ee78637c3e445f32ddca';
const SGL = '57db5089c207ae4ce189cc092a89a2027c8aea29';
const VDG = 'a7a927731b109fdfec770df7c2a5be5d7e2216b5';

const HF41 = 'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main';
export const SOURCES = {
  v41tr: ['DeepSeek-V4.1-Flash tech report (§2.2 CED, §2.3 CSA2, §2.4.4 FP4 KV, §3.2 inference, §4.2.1 setup)', `${HF41}/DeepSeek_V41_Tech_Report.pdf`],
  v41cfg: ['DeepSeek-V4.1-Flash config.json', `${HF41}/config.json`],
  v41ref: ['DeepSeek-V4.1-Flash reference inference/model.py (Attention, Compressor, Indexer)', `${HF41}/inference/model.py`],
  vllm41: ['vLLM deepseek_v41 attention + sm_120 gating @371745e', GH('vllm-project/vllm', VLLM, 'vllm/models/deepseek_v41/attention.py')],
  vllmcfg: ['vLLM AttentionConfig (indexer_kv_dtype, indexer_sparse_logits) @371745e', GH('vllm-project/vllm', VLLM, 'vllm/config/attention.py')],
  fi41: ['FlashInfer sparse_mla_sm120 DSV4_1 mixed-cache decode @5b0f0ca', GH('flashinfer-ai/flashinfer', FI, 'include/flashinfer/attention/sparse_mla_sm120/kernels/dsv41_fp8/resources.cuh')],
  fidec: ['FlashInfer sparse_mla_sm120 fp8_decode (DSV4 record) @5b0f0ca', GH('flashinfer-ai/flashinfer', FI, 'include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_decode/resources.cuh')],
  vdgsparse: ['vLLM DeepGEMM fork sm120_fp8_fp4_sparse_mqa_logits @a7a9277', GH('vllm-project/DeepGEMM', VDG, 'deep_gemm/include/deep_gemm/impls/sm120_fp8_fp4_sparse_mqa_logits.cuh')],
  vdgfp4: ['vLLM DeepGEMM fork sm120_fp4_paged_mqa_logits @a7a9277', GH('vllm-project/DeepGEMM', VDG, 'deep_gemm/include/deep_gemm/impls/sm120_fp4_paged_mqa_logits.cuh')],
  wp: ['NVIDIA RTX PRO Blackwell architecture whitepaper v1.0 (App. A, Table 4)', 'https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1.0.pdf'],
  ds: ['RTX PRO 6000 Blackwell Workstation Edition datasheet (Jun26)', 'https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/rtx-pro-6000-blackwell-workstation-edition/workstation-blackwell-rtx-pro-6000-workstation-edition-nvidia-us-3519208-web.pdf'],
  tg: ['Blackwell Tuning Guide 13.4 — CC 12.0 occupancy', 'https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy'],
  cc: ['CUDA GPU compute capability table', 'https://developer.nvidia.com/cuda/gpus'],
  ptx: ['PTX ISA 9.4 (mma fragments, block scaling, ldmatrix, setmaxnreg, TMA notes)', 'https://docs.nvidia.com/cuda/parallel-thread-execution/index.html'],
  cutlass: ['CUTLASS Blackwell functionality — SM120 GEMMs', 'https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/blackwell_functionality.md'],
  cutedsl: ['CuTe DSL SM120 examples (blackwell_geforce) @098de2a', 'https://github.com/NVIDIA/cutlass/tree/098de2a652cf8f00fd70b2df54051c7eccbb855a/examples/python/CuTeDSL/cute/blackwell_geforce'],
  ncu: ['Nsight Compute profiling guide', 'https://docs.nvidia.com/nsight-compute/ProfilingGuide/'],
  v32ref: ['DeepSeek-V3.2-Exp reference inference/model.py (Indexer)', 'https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py'],
  v32cfg: ['DeepSeek-V3.2 config (671B)', 'https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/config_671B_v3.2.json'],
  glmcfg: ['GLM-5 config.json (glm_moe_dsa)', 'https://huggingface.co/zai-org/GLM-5/blob/main/config.json'],
  v41cfg: ['DeepSeek-V4.1-Flash config.json', 'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json'],
  fmla: ['FlashMLA README (2026-09-30: SM100/103 + Ascend, V4.1 only)', 'https://github.com/deepseek-ai/FlashMLA'],
  fmlablog: ['FlashMLA Hopper FP8 sparse decode deep dive (2025-09-29)', 'https://github.com/deepseek-ai/FlashMLA/blob/main/docs/20250929-hopper-fp8-sparse-deep-dive.md'],
  fi: ['FlashInfer sparse_mla_sm120 dsv32_fp8 decode @5b0f0ca', GH('flashinfer-ai/flashinfer', FI, 'include/flashinfer/attention/sparse_mla_sm120/kernels/dsv32_fp8/decode.cuh')],
  fipre: ['FlashInfer sparse_mla_sm120 fp8_prefill @5b0f0ca', GH('flashinfer-ai/flashinfer', FI, 'include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh')],
  vllm: ['vLLM DeepSeek-V3.2 attention + DSA indexer @371745e', GH('vllm-project/vllm', VLLM, 'vllm/models/deepseek_v32/attention.py')],
  vllmidx: ['vLLM sparse_attn_indexer @371745e', GH('vllm-project/vllm', VLLM, 'vllm/model_executor/layers/sparse_attn_indexer.py')],
  vllmtopk: ['vLLM indexer top-k backends @371745e', GH('vllm-project/vllm', VLLM, 'vllm/model_executor/layers/indexer_topk.py')],
  vdg: ['vLLM DeepGEMM fork sm120_fp8_paged_mqa_logits @a7a9277', GH('vllm-project/DeepGEMM', VDG, 'deep_gemm/include/deep_gemm/impls/sm120_fp8_paged_mqa_logits.cuh')],
  sgl: ['SGLang DSA indexer (Hadamard handling) @57db508', GH('sgl-project/sglang', SGL, 'python/sglang/srt/layers/attention/dsa/dsa_indexer.py')],
  sglsm120: ['SGLang SM120 sparse-MLA routing @57db508', GH('sgl-project/sglang', SGL, 'python/sglang/kernels/ops/attention/flash_mla_sm120.py')],
  te: ['Mazurek, "DeepSeek Sparse Attention from First Principles" (tensoreconomics, 2026)', 'https://www.tensoreconomics.com/p/deepseek-sparse-attention-from-first'],
  rtx6k: ['local-inference-lab/rtx6kpro — SM120 vs SM100 statement', 'https://github.com/local-inference-lab/rtx6kpro/blob/master/hardware/sm120-vs-sm100-architecture.md'],
};
