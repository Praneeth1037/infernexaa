# Infernexa: Inference Techniques Map

Every inference optimization technique in the project, in one place: what it fixes, which workload it helps, how you study it in Infernexa, when, and where to read about it. Use it next to the [study plan](Plan.md) and the [business story](<Business Case and Story.md>).

## How to work on any technique

Every technique goes through the plan's three steps, then one more for interviews.

1. **Use:** turn it on in vLLM, run the three workloads, and record the change. Read the part of vLLM's source that implements it.
2. **Build:** write a small version in Infernexa, with a correctness test first (output must match the version without the technique, or stay within the quality budget).
3. **Compare:** benchmark yours against vLLM's on the same workload, and write one sentence on why the gap exists.
4. **Explain:** add one row to `bench/report.md` and one paragraph to your interview notes: the bottleneck, the technique, the measured change, the trade-off.

**Mac vs GPU.** The *logic* of almost every technique (KV cache, block allocator, scheduler, quantization math, speculative decoding's accept/reject rule) can be written and tested on the Mac on CPU. Only the *speed numbers* need a CUDA GPU. Write and test on the Mac, then run the measurement on SOL or Colab.

## The bottleneck decides the technique

Before picking a technique, know which resource is the limit. Each workload stresses a different one.

| Bottleneck | Symptom | Workload that hits it | Techniques that help |
| --- | --- | --- | --- |
| Memory bandwidth (decode) | Low TPOT at batch 1; GPU compute mostly idle | Developer assistant (long answers) | Batching, weight quantization, KV quantization, kernel fusion, speculative decoding |
| Compute (prefill) | TTFT grows with prompt length | Document analysis (long prompts) | Prefix caching, FlashAttention, FP8 compute, chunked prefill |
| KV cache capacity | Requests wait or get preempted; batch size can't grow | Document analysis, any high concurrency | Paged KV, GQA, KV quantization, KV offloading |
| Scheduling and queueing | TTFT spikes during bursts | Support chatbot | Continuous batching, chunked prefill, token budgets, admission control |
| CPU and launch overhead | Gaps between kernels in the profiler timeline | All, worst at small batch | CUDA graphs, `torch.compile`, kernel fusion |

## Technique catalog

**Status** says how far the plan takes each technique:
- **Build:** you implement it in Infernexa.
- **Use:** you run it in vLLM, TensorRT-LLM or Model Optimizer and measure it.
- **Know:** you study it well enough to explain and whiteboard it.

### A. KV cache and memory

| Technique | What it does | Fixes | Helps most | Status | Infernexa | Week | IE | HO |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KV cache | Stores each token's keys and values so decode doesn't recompute the whole prefix | Quadratic recompute during generation | All | Build | `engine/generate.py`; test: cache-on output equals cache-off | 3 | 2.2.3 | ch. 2, 5 "Estimating KV Cache Size" |
| Grouped-query attention (GQA) | Several query heads share one KV head, shrinking the cache | KV capacity | All | Build (in the model) | `model/llama.py`; Qwen2.5-0.5B shares each KV head across 7 query heads | 2 | 2.2.3, 2.5 | ch. 6 "Scalable Attention Mechanisms" |
| Paged KV cache (PagedAttention) | Stores the cache in fixed-size blocks with a block table, like OS virtual memory | Fragmentation and wasted KV memory | High concurrency | Build | `engine/kv_blocks.py`: allocator, block tables, paged attention path | 11 | 5.3 | ch. 6, ch. 8 (vLLM) |
| Prefix caching | Reuses KV blocks for a shared prompt prefix (system prompt, same document) | Repeated prefill | Document analysis | Build | Hashed blocks; cold vs warm runs on the long-document workload | 11 | 5.3.1 | ch. 6 "Prefix Caching", "RadixAttention" |
| KV cache quantization | Stores K and V in FP8 (or lower) instead of BF16 | KV capacity, so more requests fit per GPU | Document analysis, high concurrency | Use + Build | FP8 KV run on an L4 or SOL GPU; measure batch size gained and quality | 10 | 5.1 | ch. 6 "Quantization" |
| KV cache offloading | Moves cold KV blocks to CPU memory or SSD | KV capacity for very long or many contexts | Long documents, many tenants | Know | Read LMCache; optional extension | 11 | 5.3.2 | ch. 7 "Advanced KV Caching", "Hands-on LMCache" |
| Cache-aware routing | Sends requests to the replica that already holds their prefix | Prefix cache hit rate across replicas | Multi-replica serving | Know | Discuss in the design notes | 11 | 5.3.3 | ch. 6 "Scaling Prefix Cache" |

### B. Batching and scheduling

| Technique | What it does | Fixes | Helps most | Status | Infernexa | Week | IE | HO |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Static batching | Groups requests and runs them together until the longest finishes | Batch-1 underuse of the GPU | Offline jobs | Build (as the baseline to beat) | Measure padding waste with mixed lengths | 4 | 7.2.1 | ch. 6 "Dynamic Batching" |
| Continuous batching | Adds and removes requests at every decode step | Idle slots and queueing | Support chatbot | Build | `engine/scheduler.py` with a token budget; test: batched output equals one-at-a-time | 11 | 4.3, 7.2.1 | ch. 6 "Continuous Batching", ch. 8 "Scheduler Deep Dive" |
| Chunked prefill | Splits a long prompt into chunks that share steps with ongoing decodes | Long prompts stalling other users' streaming | Mixed chatbot + document traffic | Build | Measure other users' TPOT and the long request's TTFT, with and without | 11 | 5.3.4 | ch. 6 "Continuous Batching with Chunked Prefill" |
| Preemption | Pauses a request (swap or recompute) when KV memory runs out | Out-of-memory under load | Bursts | Build (simple) | Scheduler test for eviction and resume | 11 | 7.2 | ch. 8 |
| Admission control | Rejects overload (HTTP 429) instead of letting latency grow without limit | Unbounded queueing | Bursts | Proposed addition | Bounded queue in `api/` (see the business story's production section) | 11 | 7.2.3 | ch. 3–4 |
| Prefill/decode disaggregation | Runs prefill and decode on separate GPUs and transfers the KV cache | Prefill and decode interfering | Large deployments | Know | Read; optional extension | 12 | 5.5 | ch. 7 "Prefill-Decode Disaggregation" |

### C. Compression: quantization, sparsity, pruning

| Technique | What it does | Fixes | Helps most | Status | Infernexa | Week | IE | HO |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| INT8 weight-only (W8A16) | Stores weights in INT8 with per-channel scales | Weight memory and decode bandwidth | Developer assistant | Build | `passes/quantize_int8.py`, calibrated on 128 samples | 9 | 5.1.2 | ch. 6 "Quantization" |
| FP8 (W8A8) | Weights and activations in FP8 on Tensor Cores | Prefill compute and memory | Document analysis | Use + Build | Model Optimizer FP8; your FP8 run on L4 or SOL (the T4 has no FP8) | 9–10 | 5.1.1 | ch. 6 |
| INT8 SmoothQuant | Moves activation outliers into the weights so both fit in INT8 | Activation outliers | Prefill-heavy | Use | Model Optimizer checkpoint served in vLLM | 9 | 5.1.2 | ch. 6 |
| INT4 AWQ / GPTQ (W4A16) | 4-bit weights with per-group scales chosen from activations | Weight memory and decode bandwidth | Developer assistant | Use + Build | `passes/quantize_awq.py` + Triton W4A16 matmul `kernels/qmatmul.py` | 10 | 5.1.2 | ch. 6; ch. 9 step 6 |
| NVFP4 / MXFP4 | Block-scaled 4-bit floats on Blackwell | Memory and compute | Large models | Know | Read; months 4–6 extension | 10 | 5.1.1 | — |
| 2:4 sparsity | Zeros 2 of every 4 weights in a pattern Tensor Cores can skip | Compute | Prefill (rarely decode at batch 1) | Build | `passes/sparsity_24.py`, with quality numbers | 10 | — | ch. 6 "Pruning" |
| Structured pruning | Removes whole MLP channels, heads or layers | Model size and compute | All | Build (one experiment) | Drop 25% of MLP channels and measure quality | 10 | — | ch. 6 "Pruning" |
| Distillation | Trains a small model to imitate a large one | Model size | All | Know | Read; months 4–6 extension | 10 | 1.3.3 | ch. 6 "Distillation" |

### D. Kernels and compilation

| Technique | What it does | Fixes | Helps most | Status | Infernexa | Week | IE | HO |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Kernel fusion | Merges several operations into one kernel, so data is read from GPU memory once | Memory traffic | Decode | Build | Triton RMSNorm and RoPE; fusion pass in `passes/` | 6, 8 | 4.1.3 | ch. 6 "Kernel Fusion" |
| FlashAttention-style attention | Computes attention in tiles with an online softmax, never storing the full score matrix | Attention memory traffic, long sequences | Document analysis | Build | `kernels/attention.py`, tested against SDPA | 8 | 2.5 | ch. 6 "Custom Attention Kernels" |
| `torch.compile` | Captures the model graph and generates fused Triton kernels automatically | Python and launch overhead, missed fusions | All | Use | Eager vs compile vs your passes | 7 | 4.2.1 | — |
| CUDA graphs | Records a decode step once and replays it with one launch | CPU launch overhead | Decode at small batch | Use + Build | `torch.cuda.graph` on the decode step; profiler before and after | 7 | 4.1 | — |

### E. Decoding

| Technique | What it does | Fixes | Helps most | Status | Infernexa | Week | IE | HO |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sampling (greedy, temperature, top-k, top-p) | Chooses the next token from the logits | Correctness and output control | All | Build | `engine/generate.py`, with a seeded test | 3 | 2.2 | ch. 2 |
| Speculative decoding | A small draft model proposes several tokens; the large model verifies them in one pass | Decode latency at low batch | Developer assistant | **Know only in the plan; proposed to Build** | See the gaps section below | — | 5.2 | ch. 7 "Speculative Decoding", "Hands-on" |

### F. Parallelism

| Technique | What it does | Fixes | Helps most | Status | Infernexa | Week | IE | HO |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Data parallelism (replicas) | Runs independent copies of the model | Throughput | All | Use | Compare 2 replicas vs TP=2 on the same GPUs | 12 | 7.2 | ch. 7 "Data Parallelism" |
| Tensor parallelism | Splits each layer's matrices across GPUs, with an all-reduce per layer | Latency, and models too big for one GPU | Large models | Build | `parallel/tp.py`; output matches single-GPU | 12 | 5.4.1 | ch. 7 "Tensor Parallelism" |
| Sequence parallelism | Splits RMSNorm and dropout activations along the sequence | Activation memory under TP | Long sequences | Build | In `parallel/tp.py` | 12 | 5.4 | ch. 7 |
| Pipeline and expert parallelism | Splits layers across GPUs; spreads MoE experts across GPUs | Very large or MoE models | MoE | Know | Read | 12 | 5.4.2 | ch. 7 "Expert Parallelism" |

## Expected effect of each technique per workload

These are **hypotheses**, from the bottleneck physics in IE ch. 2.4 and HO ch. 5. Measure each one; a result that disagrees is a good interview story.

| Technique | Chatbot (TTFT under bursts) | Document analysis (long prompts) | Developer assistant (long answers) |
| --- | --- | --- | --- |
| Continuous batching | Large gain in goodput | Moderate | Large gain in throughput |
| Chunked prefill | Better TPOT for others | Long request's TTFT may rise | Small |
| Prefix caching | Small (short shared system prompt) | Large TTFT gain on warm cache | Small |
| INT4 weight-only | Small | Small (prefill is compute-bound) | Large TPOT gain |
| FP8 KV cache | More concurrent users | More documents fit in memory | Small |
| CUDA graphs | Moderate at low batch | Small | Moderate TPOT gain |
| Speculative decoding | Small | Small | Large TPOT gain at low batch; less at high batch |
| Tensor parallelism (0.5B model, PCIe) | Likely slower: all-reduce costs more than it saves | Likely slower | Likely slower |

## Gaps: techniques the plan doesn't build yet

The plan covers almost every technique. Two are worth adding, because interviewers ask about them and they fit the business story.

1. **Speculative decoding (build a simple version).** Currently "know, not build". It is one of the most-asked inference topics and targets the developer assistant directly. A minimal draft-and-verify loop is small: Qwen2.5-0.5B drafts for Qwen2.5-1.5B (same tokenizer), with the standard accept/reject rule. Test: greedy output equals the 1.5B model alone. Measure the acceptance rate and TPOT at batch 1 and 8. Then compare with vLLM's `--speculative-config`. Fits in week 11 or 12, about 3 to 4 hours. Read IE 5.2 and HO ch. 7.
2. **LoRA adapter serving (use, optional build).** The business story says a fine-tuned small model fits the domain better. LoRA lets one GPU serve several fine-tuned variants (one per customer or task) on one base model. Minimum: serve one LoRA adapter in vLLM (`--enable-lora`) and measure the overhead. This is optional; skip it if time is short.

Both change the plan's hours, so agree on them with Akhil first.

## Quick reference: vLLM switches for the "Use" step

Check each against `vllm serve --help` for the version you pin; flags change between releases.

| Technique | vLLM setting |
| --- | --- |
| Prefix caching | `--enable-prefix-caching` / `--no-enable-prefix-caching` |
| Chunked prefill | `--enable-chunked-prefill`, `--max-num-batched-tokens` |
| Batch limits | `--max-num-seqs`, `--max-num-batched-tokens` |
| Weight quantization | `--quantization awq` (or `fp8`, `gptq`), or a pre-quantized checkpoint |
| KV cache quantization | `--kv-cache-dtype fp8` |
| CUDA graphs off (for comparison) | `--enforce-eager` |
| Speculative decoding | `--speculative-config '{...}'` |
| Tensor parallelism | `--tensor-parallel-size 2` |
| LoRA | `--enable-lora`, `--lora-modules name=path` |
| KV memory share | `--gpu-memory-utilization` |

## Reading by technique group

| Group | *Inference Engineering* (Kiely) | *Hands-On LLM Serving* (Wang and Hu) |
| --- | --- | --- |
| Why each bottleneck exists | ch. 2.4 Calculating Inference Bottlenecks | ch. 5 Challenges When Serving LLMs |
| KV cache and caching | ch. 5.3 Caching | ch. 6 Prefix Caching; ch. 7 Advanced KV Caching |
| Batching and scheduling | ch. 4.3 Inference Engines; ch. 7.2.1 Concurrency and Batch Sizing | ch. 6 Request Batching; ch. 8 vLLM Scheduler Deep Dive |
| Quantization and compression | ch. 5.1 Quantization | ch. 6 Model Compression; ch. 9 steps 5–6 |
| Kernels and attention | ch. 2.5 Optimizing Attention; ch. 4.1 CUDA | ch. 6 Scaling Attention and Kernel Optimization |
| Speculative decoding | ch. 5.2 Speculative Decoding | ch. 7 Speculative Decoding |
| Parallelism and disaggregation | ch. 5.4 Model Parallelism; ch. 5.5 Disaggregation | ch. 7 Multi-GPU and Multi-Node; Prefill-Decode Disaggregation |
| Putting it together | ch. 4.5 Benchmarking | ch. 9 LLM Optimization in Practice |
