single node, 2xL4 GPUs

Pod details

First initialization with vLLM:latest image takes about 2m 40s to download container and additional <1m to start resulting in 

GPU

L42x

vCPU

32 (AMD EPYC 7542 32-Core Processor)

Memory

188 GB

Container disk

8 GB

GPU location

Location


Pricing

Compute

$0.78/hr

Container storage

(8 GB)$0.001/hr

Volume storage

(20 GB)$0.003/hr

Total

$0.78/hr

Container

Image


Template

iqilnw0ymf

Start command

$
--host 0.0.0.0 --port 8000 --model meta-llama/Meta-Llama-3.1-8B-Instruct --dtype bfloat16 --enforce-eager --gpu-memory-utilization 0.95 --api-key sk-IrR7Bwxtin0haWagUnPrBgq5PurnUz86 --max-model-len 8128

Pod volume

Size

20 GB

Mount path

/workspace