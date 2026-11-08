
## Engine Startup




1. vLLM's OpenAI-compatible server receives the request and validates its sampling parameters.
2. In the API Server, the natural language in input prompt gets tokenized into token ids.
3. AsyncLLM client balances across the 4 engines using queue stats from the DP coordinator (waiting and running requests)
4. 