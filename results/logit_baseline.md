# llama.cpp logit error vs HF float32 (calibration for the engine's tolerances)

llama.cpp v1.1.1 (`tools/ref/llama_ref logits`: flash-attn off, KV f16, whole prompt in one ubatch) against HF transformers float32 (eager attention) on identical token ids, all positions of the 20 prompts (`prompts/prompts20.txt`), logits float32 `[n_tokens, n_vocab]`. Errors are |llama.cpp - HF| over all positions and vocabulary entries. AMD EPYC 7003 cloud VM, 8 vCPU.

Reading the table: the f32 row is NOT zero because llama.cpp stores K and V in f16 (rounded on write); Q and the softmax probabilities are NOT rounded (in the pinned llama.cpp an F16 operand is dotted against f32 activations). Qwen2.5 (large biased K) is far more sensitive to the K/V rounding than Llama-3.2. Measured attribution (`scripts/verify_engine.py`): the engine with an f32 KV cache matches HF to 3e-4 (Qwen) / 9e-5 (Llama), and with an f16 KV cache it deviates from HF by 0.162 / 0.0238, i.e. by the same amount as llama.cpp. Quantized rows add the weight/activation quantization error of the format; position 0 (attention sink, no context) carries the largest errors. For quantized models compare the engine with the *same-quant* llama.cpp logits (`compare_logits.py --ref-kind llama1`, token by token, or `llama`, whole prompt in one ubatch) rather than with HF.

| model | quant | worst max-abs | mean of per-prompt max-abs | mean-abs | top-1 agreement | max KL(HF‖llama) | mean KL |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-0.5b-instruct | f32 | 0.1633 | 0.0616 | 0.00370 | 718/719 | 8.39e-04 | 9.66e-06 |
| qwen2.5-0.5b-instruct | f16 | 0.2418 | 0.0666 | 0.00372 | 719/719 | 8.43e-04 | 9.83e-06 |
| qwen2.5-0.5b-instruct | q8_0 | 3.0739 | 2.3557 | 0.12238 | 681/719 | 3.07e-01 | 1.19e-02 |
| qwen2.5-0.5b-instruct | q4_0 | 17.3796 | 15.7522 | 0.95318 | 520/719 | 8.64e+00 | 6.20e-01 |
| llama-3.2-1b-instruct | f32 | 0.0238 | 0.0097 | 0.00083 | 673/673 | 1.38e-05 | 3.26e-07 |
| llama-3.2-1b-instruct | f16 | 0.0210 | 0.0100 | 0.00085 | 673/673 | 1.76e-05 | 3.43e-07 |
| llama-3.2-1b-instruct | q8_0 | 1.5714 | 0.7270 | 0.06951 | 656/673 | 3.75e-02 | 1.95e-03 |
| llama-3.2-1b-instruct | q4_0 | 10.9996 | 6.6724 | 0.65460 | 511/673 | 5.55e+00 | 2.04e-01 |
