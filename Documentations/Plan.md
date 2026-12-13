# Infernexa: AI Infra Study Plan

Dec 13, 2026 · @Jyotsna Akhil Paila

## Overview

In 13 weeks, from 14 December 2026 to 14 March 2027 (about 84 hours), Akhil and Pardha build **Infernexa**, one capstone that takes a Hugging Face LLM, optimizes it automatically, serves it, and proves every gain with measured numbers. The plan starts from 1/5 in PyTorch internals, CUDA and transformer math, and ends with a project that touches every item in the NVIDIA Deep Learning SWE, Inference and Model Optimization (NCG 2027) job description.

**Honest scope.** 80 hours gives solid foundations and a real, defensible capstone. It does not give expert depth in everything. Expert depth comes from the optional months 4 to 6 extension at the end of this doc.

**How every phase runs: use, build, compare.**

1. **Use:** Run the feature in vLLM or TensorRT-LLM. Measure it and read the relevant source code.
2. **Build:** Write a small version of it inside Infernexa.
3. **Compare:** Benchmark yours against theirs, and write down why the gap exists.

**Weekly rhythm with Pardha (shared repo).** Both of you work on the same phase each week.

| Day | What happens | Time |
| --- | --- | --- |
| Start of week | Split the week's deliverables into two parts, one each | 15 min |
| Midweek | Each builds their part and reads the assigned chapters | 4 to 6 h |
| End of week | Swap: review each other's PR in the shared repo, then run the other's code | 1 h |
| Weekend sync | Discuss the phase's questions, log numbers in the results file, update interview notes | 45 min |

Swap parts the next week so both of you touch every component. Pardha runs GPU jobs on ASU SOL; Akhil uses Colab, Kaggle and short cheap rentals (see Budget and hardware).

**Each phase lists:** goals, concepts to learn in depth, deliverables, reading by book chapter, questions to think about, latest developments (checked December 2026), and interview prep notes.

## The capstone: Infernexa

Infernexa is an automated LLM optimization and serving engine: give it a Hugging Face model, and it captures the graph, applies optimization passes, runs custom kernels, shards across GPUs, serves requests, and reports the measured gain of every step.

**Interview pitch (one line):** "I built a system that cuts the cost of serving an LLM, and it shows with numbers how much each technique saves."

**Central engineering question:** How can we serve more requests on the available GPU while keeping responses fast and output quality acceptable?

It has two halves. The serving half is a small version of vLLM, built to understand it. The optimizer half is a small version of NVIDIA's TensorRT Model Optimizer, which is what the target team builds.

| Module | What you build | Half | Phase |
| --- | --- | --- | --- |
| `model/` | Llama/Qwen-style decoder in plain PyTorch that loads real HF weights (Qwen2.5-0.5B or Llama-3.2-1B) | Core | 1 |
| `engine/` | Prefill/decode loop, KV cache, sampling, then paged KV blocks, continuous batching, chunked prefill | Serving | 2, 6 |
| `kernels/` | Triton RMSNorm, RoPE, fused attention (FlashAttention-style), INT4/INT8 quantized matmul; one CUDA C++ lab | Optimizer | 3, 5 |
| `capture/` | torch.export and Dynamo graph capture, FX graph inspection, graph-break report, torch.compile comparison | Optimizer | 4 |
| `passes/` | Plug-in passes: operator fusion, INT8/FP8 PTQ, INT4 AWQ/GPTQ, 2:4 sparsity, structured pruning | Optimizer | 4, 5 |
| `parallel/` | Tensor parallelism (column/row-parallel linear, all-reduce) and sequence parallelism over 2 GPUs | Serving | 6 |
| `bench/` | Workload generator, TTFT/TPOT/goodput harness, quality evals, Nsight traces, results dashboard | Both | 2 onward |
| `api/` | Thin OpenAI-style `/v1/chat/completions` with streaming (trimmed: no auth, no multi-tenant) | Serving | 6 |
| `diffusion/` | Same quantization pass applied to a small diffusion model | Optimizer | 7 |

**Pipeline flow:** HF model → `capture/` (exported graph) → `passes/` (quantize, prune, fuse) → `kernels/` (swap in Triton ops) → `parallel/` (shard) → `engine/` (serve) → `bench/` (measure vs. baseline, vLLM and TRT-LLM).

**What is trimmed from the original blueprint to fit 80 hours:** API auth, bounded admission, the experiment controller's process management, the config selector, failure/recovery drills and runbooks. The workloads, the measurement rules and the before-and-after report stay.

## Workloads and measurement rules

Every optimization is judged on three simulated customer workloads, with the same rules each time, so a number in the final report can be trusted. These are synthetic workloads on one model, not real customers, and the report says so.

| Workload | Simulated customer | Shape | Bottleneck it stresses |
| --- | --- | --- | --- |
| Chatbot | Customer-support bot | 128-token prompts, 128-token answers, bursty arrivals | TTFT under load, scheduling |
| Long document | Document-analysis app | 2,048-token prompts, 32-token answers, shared prefixes | Prefill compute, KV cache capacity, prefix caching |
| Long answer | Developer assistant | 512-token prompts, 512-token answers | Decode memory bandwidth, TPOT |
| Quality set | (held out) | Frozen known-answer set, e.g. a 200-question slice of MMLU or GSM8K, plus perplexity on WikiText-2 | Accuracy loss from quantization, pruning or kernels |

**Metric definitions** (keep client-side and engine-side numbers separate):

- **TTFT:** time from request sent to the first non-empty generated token at the client.
- **TPOT (ITL):** (last-token time − first-token time) / (N − 1) for N output tokens.
- **Throughput:** output tokens per wall-clock second across all requests.
- **Goodput:** requests per second that meet the SLO (for example TTFT < 500 ms and TPOT < 50 ms). Failures and rejections count against it.
- **Memory:** peak allocated and reserved GPU memory, KV cache bytes, and KV utilization.
- **Quality:** score on the held-out set, and max/mean numerical error against the FP16 reference for kernels.

**Experiment protocol (the rules that make numbers trustworthy):**

1. Pin the model revision, GPU type, driver, CUDA, PyTorch, vLLM and Triton versions in a manifest.
2. Warm up before timing; time GPU work with CUDA events or `torch.cuda.synchronize()`, never bare `time.time()`.
3. Repeat each run at least 3 times and report the median and spread (p50, p90, p99 for latency).
4. Change one factor at a time, and separate cold-cache from warm-cache runs.
5. Keep raw per-request records (JSONL) and failures; a slower or inconclusive result is still a result.
6. A faster microbenchmark is not a faster server: every kernel win must also be measured end to end.

**The before-and-after report** (`bench/report.md`, updated each phase) holds one row per optimization: what changed, the workload, the before and after numbers, the quality delta, and one sentence on why. This file becomes the interview story.

## Week-by-week schedule

The core runs 13 weeks: 8 hours a week through December, then 6 hours a week from January, for about 84 hours. Week 3 falls over the holidays; if it slips, absorb it by shortening week 13's diffusion work.

| Week | Starts | Phase | Main deliverable | Hours | Where it runs |
| --- | --- | --- | --- | --- | --- |
| 1 | 14 Dec | 0. Foundations | Tensor/autograd drills, attention by hand, Karpathy GPT trained on Mac | 8 | Mac (MPS) |
| 2 | 21 Dec | 1. Model core | Llama/Qwen decoder in PyTorch that loads HF weights and matches HF logits | 8 | Mac |
| 3 | 28 Dec | 2. Naive engine | Generation loop, KV cache, sampling; vLLM baseline on the 3 workloads | 8 | Mac + Colab T4 |
| 4 | 4 Jan | 2. Naive engine | `bench/` harness (TTFT, TPOT, goodput), prefill vs decode roofline analysis | 6 | Colab / Kaggle |
| 5 | 11 Jan | 3. GPU + CUDA | GPU architecture notes, CUDA C++ lab: vector add, reduction, tiled matmul | 6 | Colab T4 |
| 6 | 18 Jan | 3. Triton + profiling | Triton RMSNorm and RoPE kernels, Nsight Systems and PyTorch Profiler traces | 6 | SOL (Pardha) / L4 |
| 7 | 25 Jan | 4. Graph capture | Dynamo and torch.export capture, graph-break report, torch.compile + CUDA graphs | 6 | Colab / SOL |
| 8 | 1 Feb | 4. Passes + fusion | `passes/` framework, a fusion pass, Triton fused attention kernel | 6 | SOL / L4 |
| 9 | 8 Feb | 5. Quantization I | INT8 and FP8 PTQ: Model Optimizer first, then your own pass | 6 | L4 rental / SOL |
| 10 | 15 Feb | 5. Quantization II | INT4 AWQ/GPTQ, Triton quantized matmul, 2:4 sparsity, pruning, KV cache quantization | 6 | L4 / SOL |
| 11 | 22 Feb | 6. Serving | Paged KV cache, continuous batching, chunked prefill, prefix caching, thin API | 6 | SOL / Kaggle |
| 12 | 1 Mar | 6. Parallelism + TRT-LLM | Tensor and sequence parallelism on 2 GPUs; vLLM vs TRT-LLM vs Infernexa comparison | 6 | Kaggle 2×T4 / SOL |
| 13 | 8 Mar | 7. Diffusion + wrap-up | Quantize a small diffusion model, final report, demo video, first OSS PR | 6 | L4 / SOL |

**Checkpoints:** end of week 4 (a working engine with honest baseline numbers), end of week 8 (first optimized model beating your naive engine), end of week 13 (full report).

## Phase 0–1: Foundations and model core (weeks 1–2, 16 h)

**Goal:** Go from 1/5 to a working mental model of a decoder-only transformer, and own a clean PyTorch implementation that produces the same logits as Hugging Face.

**Use, build, compare:** Run `Qwen2.5-0.5B-Instruct` with HF Transformers on your Mac. Build your own `model/llama.py`. Compare its logits to HF's (max abs error < 1e-3 in FP32) and time both.

**Concepts to learn in depth**

- PyTorch: tensors, strides and views vs copies, broadcasting, dtypes (FP32, FP16, BF16), `nn.Module`, autograd, device placement (MPS/CUDA), `state_dict` and safetensors loading.
- Transformer math: embeddings, Q/K/V projections, scaled dot-product attention with the causal mask, softmax numerical stability, multi-head attention, the MLP (SwiGLU), residual stream.
- Modern Llama-family pieces: RMSNorm vs LayerNorm, RoPE, grouped-query attention (MHA vs MQA vs GQA), tied embeddings, MoE at a conceptual level.
- Tokenization (BPE), the chat template, logits to probabilities, autoregressive generation.
- FLOPs and memory per forward pass: parameters × 2 bytes for BF16 weights; about 2 × params FLOPs per token.

**Deliverables**

- [ ] Notebook: attention computed by hand on a 4-token example, then matched to `F.scaled_dot_product_attention`.
- [ ] Karpathy's nanoGPT-style model trained on a small text set on Mac MPS.
- [ ] `model/llama.py` loading Qwen2.5-0.5B (or Llama-3.2-1B) weights from safetensors, with a test that matches HF logits.
- [ ] `docs/shapes.md`: every tensor shape through one layer, for batch B, sequence S, heads H, KV heads H\_kv, head dim D.
- [ ] Repo skeleton: `pyproject.toml`, pytest, pre-commit, CI that runs CPU tests on every PR.

**Reading**

- Inference Engineering (IE): ch. 2.1–2.2 (neural networks, LLM mechanics, attention, MoE).
- Hands-On LLM Serving (HO): ch. 2, "Inside the Mind of a Transformer" and "Model Prediction, Line by Line".
- Andrej Karpathy, "Let's build GPT: from scratch, in code, spelled out" (video) and the nanoGPT repo.
- Paper: "Attention Is All You Need"; RoFormer (RoPE); the GQA paper.

**Questions to think about**

1. Why divide by √d in attention? What breaks in FP16 if you don't?
2. Why does GQA shrink the KV cache but barely change quality? By how much does it shrink it for your model?
3. Where do the parameters live in a 1B model: attention, MLP or embeddings? Count them.
4. Why does RoPE rotate Q and K but not V?
5. Why do your logits differ slightly from HF's in BF16 but not in FP32?

**Latest developments (December 2026)**

- New open models (Qwen 3.x, Llama, Nemotron 3) mix GQA or MLA attention, MoE layers and, in some hybrids, state-space layers. Study GQA first, then read about DeepSeek's MLA as the next step.
- Low-precision formats now start at training time: NVIDIA publishes NVFP4 checkpoints for its Nemotron 3 models, quantized with Model Optimizer. You will meet these in phase 5.

**Interview prep**

- Whiteboard: write attention with a causal mask from memory, with shapes.
- Explain in 2 minutes: the life of one token through a decoder layer.
- Compute the weight memory of Llama-3-70B in BF16, FP8 and INT4 (about 140, 70 and 35 GB).
- Coding: practice 2 LeetCode medium problems a week from here on; the JD asks for strong algorithms fundamentals.

**Split with Pardha:** week 1, one does the attention notebook while the other sets up the repo and CI; week 2, one writes attention + RoPE, the other writes RMSNorm, MLP and weight loading. Swap reviews.

## Phase 2: Naive inference engine and KV cache (weeks 3–4, 14 h)

**Goal:** Turn the model into an engine that generates text, measure it honestly on the three workloads, and explain where the time goes using arithmetic intensity.

**Use, build, compare:** Serve the same model with vLLM on a Colab T4 and run `vllm bench serve` on the three workloads. Build `engine/` with a KV cache and your `bench/` harness. Compare TTFT, TPOT and throughput at concurrency 1, 4 and 16, and explain the gap (expect vLLM to be 5–20× faster under concurrency).

**Concepts to learn in depth**

- Prefill vs decode: prefill is one big matmul over all prompt tokens (compute-bound); decode is one token at a time (memory-bandwidth-bound).
- KV cache: why it exists, its size formula (2 × layers × KV heads × head dim × bytes × tokens), and contiguous vs pre-allocated layouts.
- Arithmetic intensity, the ops:byte ratio and the roofline model; why batch size 1 decode leaves the GPU idle.
- Sampling: greedy, temperature, top-k, top-p, repetition penalty, stop tokens, determinism.
- Static batching and padding waste; why requests with different lengths hurt.
- Measurement: TTFT, TPOT/ITL, throughput, goodput, p50/p90/p99, CUDA events, warm-up, the observer effect.

**Deliverables**

- [ ] `engine/generate.py`: prefill + decode loop with a KV cache, streaming tokens, greedy and top-p sampling.
- [ ] Test: cache-on output equals cache-off output token for token (greedy).
- [ ] `bench/workloads.py`: seeded generator for chatbot, long-document and long-answer workloads, with real tokenizer lengths.
- [ ] `bench/run.py`: async client that records per-request JSONL and computes TTFT, TPOT, throughput and goodput.
- [ ] `bench/report.md`, first rows: HF generate vs your engine vs vLLM, with a hardware/software manifest.
- [ ] A one-page roofline note: predicted vs measured decode speed for your model on a T4 (320 GB/s) and an L4 (300 GB/s).

**Reading**

- IE: ch. 1.4 (latency and throughput metrics), 2.4 (calculating inference bottlenecks), 4.5 (benchmarking and load testing).
- HO: ch. 2 (KV cache, prefill and decode, serving with vLLM), ch. 4 "Measuring Performance in LLM Serving", ch. 5 (model size, KV cache size, arithmetic intensity).
- vLLM docs: benchmarking CLI. Blog: "Inside vLLM: Anatomy of a High-Throughput LLM Inference System" (Aleksa Gordić).

**Questions to think about**

1. Your model's decode step reads all weights once per token. What is the best possible tokens/sec on a T4 at batch 1? How close do you get?
2. At what batch size does decode stop being memory-bound on an L4?
3. Why is TTFT dominated by prefill for the long-document workload but by queueing for the chatbot workload?
4. How much KV cache does one 2,048-token request use in your model? How many fit in 16 GB after the weights?
5. Is a client-measured TTFT the same as the engine's TTFT? What sits in between?

**Latest developments (December 2026)**

- vLLM is on the v0.3x line (v0.33 in November 2026) with Model Runner V2, CUDA graphs by default and PyTorch 2.14 underneath. Its CLI `vllm bench serve` is the standard way to measure.
- Benchmarks now report goodput against SLOs, not raw throughput; disaggregated serving papers (DistServe and successors) made this the norm.
- Tooling such as NVIDIA's AIPerf (formerly GenAI-Perf) and SemiAnalysis's InferenceMAX open benchmark publish per-GPU throughput-vs-latency curves; read one to see how professionals plot results.

**Interview prep**

- Derive the KV cache size for Llama-3-8B at 8K context and batch 32, out loud.
- Explain why decode is memory-bound using numbers, not adjectives.
- Be ready for "How would you benchmark an LLM server?": workloads, metrics, warm-up, repeats, one change at a time.

**Split with Pardha:** one builds `engine/`, the other builds `bench/`; the vLLM baseline runs on SOL and Colab so you can compare two GPUs.

## Phase 3: GPU architecture, CUDA, profiling and Triton kernels (weeks 5–6, 12 h)

**Goal:** Understand how a GPU executes your model, find the real bottleneck with a profiler, and write your first correct, measured Triton kernels.

**Use, build, compare:** Profile vLLM and your engine with Nsight Systems and the PyTorch Profiler, and find the top 5 kernels by time. Build Triton RMSNorm and RoPE kernels, plus a CUDA C++ lab. Compare against PyTorch eager, `torch.compile` and vLLM's own fused kernels, in microbenchmarks and end to end.

**Concepts to learn in depth**

- GPU architecture: SMs, warps (32 threads), warp schedulers, CUDA cores vs Tensor Cores, register file, shared memory/L1, L2, HBM; occupancy; T4, L4, A100, H100 and B200 specs.
- CUDA programming model: grids, blocks, threads, kernel launches, memory coalescing, bank conflicts, `__syncthreads`, warp shuffles, streams and async execution, launch overhead.
- Kernel patterns: elementwise, reduction, tiled matmul; why kernel fusion saves HBM traffic.
- Triton: programs and blocks, `tl.load`/`tl.store` with masks, autotuning, `num_warps` and `num_stages`; how Triton lowers to PTX.
- Profiling: Nsight Systems timelines (CPU launch gaps, sync points), Nsight Compute (achieved bandwidth, roofline, stall reasons), PyTorch Profiler and `torch.cuda.Event` timing.
- Numerics: FP16 vs BF16 range, accumulating in FP32, tolerance-based testing.

**Deliverables**

- [ ] `kernels/cuda_lab/`: vector add, block reduction and shared-memory tiled matmul in CUDA C++, built with `torch.utils.cpp_extension.load_inline`.
- [ ] `kernels/rmsnorm.py` and `kernels/rope.py` in Triton, with pytest checks across shapes and dtypes against the PyTorch reference.
- [ ] Microbenchmark plot: achieved GB/s vs the GPU's peak for RMSNorm at several hidden sizes.
- [ ] Integrate both kernels into `model/` behind a flag; measure end-to-end TPOT change on the long-answer workload.
- [ ] `docs/profile-01.md`: an annotated Nsight Systems screenshot of one decode step, naming the bottleneck.

**Reading**

- IE: ch. 3.1–3.2 (GPU compute, memory and caches, Hopper, Ada, Blackwell, Rubin), ch. 4.1 (CUDA kernels, kernel selection, kernel fusion), 4.5.3 (profiling).
- HO: ch. 5 "The Role of Accelerator Chips" and "Reading GPU specs", ch. 6 "Kernel Fusion and Custom Attention Kernels".
- NVIDIA CUDA C++ Programming Guide, chapters 1–5; GPU MODE lectures 1–8 (YouTube); Triton tutorials 01 (vector add), 02 (fused softmax), 05 (layer norm).
- Simon Boehm, "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance".

**Questions to think about**

1. Your RMSNorm reads and writes each element once. What is the best possible runtime on an L4? How close are you?
2. Why does a fused RMSNorm help end-to-end less than the microbenchmark suggests?
3. In the Nsight timeline, are there gaps between kernels during decode? What causes them, and what fixes them (hint: CUDA graphs, phase 4)?
4. When does a Triton kernel beat `torch.compile`'s generated Triton code, and when is it a waste of time?
5. What does 50% occupancy cost you in a memory-bound kernel? In a compute-bound one?

**Latest developments (December 2026)**

- [FlashAttention-4](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/) targets Blackwell (TMEM, async tensor core instructions, warp specialization) and is written in NVIDIA's CuTe DSL, a Python DSL for CUTLASS-style kernels. PyTorch FlexAttention can use it as a backend, 1.2–3.2× faster than its Triton path (March 2026).
- Kernel authoring is moving to Python DSLs: Triton (and its lower-level Gluon dialect), CuTe DSL, and NVIDIA's cuTile. Learn Triton first; read one CuTe DSL example to see the difference.
- Blackwell (B200, B300) is the main datacenter GPU in 2026, with Rubin announced next; both push FP4 Tensor Cores.
- Hardware note: recent Triton releases focus on Ampere and newer. If a kernel fails on a free T4, run it on SOL or an L4 rental.

**Interview prep**

- Explain the memory hierarchy with numbers (registers, shared memory \~100s of KB per SM, L2 tens of MB, HBM 0.3–8 TB/s).
- Walk through optimizing a reduction kernel step by step.
- Tell the story of your Nsight trace: "I saw X, guessed Y, changed Z, measured W."
- Expect questions on coalescing, bank conflicts and warp divergence.

**Split with Pardha:** one writes RMSNorm, the other RoPE; both do the CUDA lab separately (it is for learning, not for the repo). Pardha captures Nsight traces on SOL; Akhil analyzes them.

## Phase 4: Graph capture, compilation and optimization passes (weeks 7–8, 12 h)

**Goal:** Turn any Hugging Face model into a standard graph that Infernexa can rewrite, then build the pass framework every later optimization plugs into. This is the heart of the JD's "automated deployment solution".

**Use, build, compare:** Run `torch.compile` on the HF model and on yours, and read TensorRT-LLM AutoDeploy's transform list. Build `capture/` (torch.export to an FX/ATen graph) and `passes/` with a first pattern-matching pass that swaps RMSNorm and attention subgraphs for your Triton kernels. Compare eager vs `torch.compile` vs your passes vs `torch.compile` + CUDA graphs on TPOT and compile time.

**Concepts to learn in depth**

- The torch 2.x stack: TorchDynamo (Python bytecode capture, guards, graph breaks, recompiles), AOTAutograd, PrimTorch/ATen op sets, TorchInductor (Triton codegen), and backends.
- `torch.export`: `ExportedProgram`, strict vs non-strict mode, dynamic shapes (`Dim`), the ATen IR, `run_decompositions`, saving/loading; AOTInductor for deployment.
- FX graphs: nodes, `call_function`/`call_module`, `subgraph_rewriter`, the pattern matcher, writing a graph pass and validating it numerically.
- `torch.compile` modes (`default`, `reduce-overhead`, `max-autotune`), regional compilation, compile time vs run time.
- CUDA graphs: why they remove CPU launch overhead in decode, static shapes and buckets, interaction with dynamic KV cache.
- How production systems use this: vLLM's custom compile passes, TensorRT-LLM's AutoDeploy, and how TensorRT builds an optimized engine from a graph.

**Deliverables**

- [ ] `capture/export.py`: exports your model and an unmodified HF model (Qwen, Llama, and one other family) to ATen graphs with dynamic batch and sequence dims.
- [ ] `capture/graph_breaks.py`: a report of graph breaks and recompiles using `torch._dynamo.explain` and `TORCH_LOGS`.
- [ ] `passes/base.py`: a `Pass` interface (`match`, `rewrite`, `verify`) and a pipeline runner that logs each pass's effect.
- [ ] `passes/fuse_rmsnorm.py` and `passes/fuse_attention.py`: replace subgraphs with your Triton ops (registered with `torch.library.custom_op`).
- [ ] `kernels/attention.py`: a FlashAttention-style Triton kernel (online softmax, tiling), tested against SDPA.
- [ ] Report rows: eager, compile, compile + CUDA graphs, Infernexa passes; plus compile time.

**Reading**

- IE: ch. 2.5 (optimizing attention), ch. 4.1.3 (kernel fusion), ch. 4.2 (PyTorch, model file formats, ONNX Runtime and TensorRT).
- HO: ch. 6 "Scaling Attention and Kernel Optimization".
- PyTorch docs: torch.compile tutorial, "torch.export" tutorial, "Dynamo deep dive", "Writing graph transformations on ATen IR"; Ezyang's blog posts on the PT2 stack.
- Papers: PyTorch 2 (ASPLOS 2024), FlashAttention 1 and 2, Triton tutorial 06 (fused attention).
- NVIDIA blog: [Automating Inference Optimizations with TensorRT-LLM AutoDeploy](https://developer.nvidia.com/blog/automating-inference-optimizations-with-nvidia-tensorrt-llm-autodeploy/) (Feb 2026).

**Questions to think about**

1. Which Python constructs in the HF model cause graph breaks? Which can you fix without editing HF code?
2. Why does `torch.export` want to capture a whole graph while `torch.compile` tolerates breaks? Which fits an automated deployment tool, and why?
3. How do you prove a rewrite pass did not change the model's output? What tolerance is fair?
4. Why do CUDA graphs help decode much more than prefill?
5. How would your pass framework handle a new model family it has never seen?

**Latest developments (December 2026)**

- TensorRT-LLM [AutoDeploy](https://developer.nvidia.com/blog/automating-inference-optimizations-with-nvidia-tensorrt-llm-autodeploy/) captures off-the-shelf PyTorch models with `torch.export`, pattern-matches attention, RoPE, MoE and SSM blocks into canonical ops, then applies sharding, quantization, KV cache insertion, kernel fusion and CUDA graphs. It supports over 100 LLMs. Infernexa is a small version of exactly this.
- TensorRT-LLM [removed its TensorRT engine backend](https://nvidia.github.io/TensorRT-LLM/legacy/tensorrt-backend-removal.html): PyTorch is now its only execution backend, and `trtllm-build` is gone. The torch 2.x stack is now the center of NVIDIA's LLM inference.
- [PyTorch 2.12](https://pytorch.org/blog/pytorch-2-12/) (May 2026) can export MX formats (MXFP4/6/8) with `torch.export`, and captures `torch.cond` in CUDA graphs. vLLM v0.33 (Nov 2026) builds on PyTorch 2.14 and Triton 3.8.

**Interview prep**

- Explain Dynamo, AOTAutograd and Inductor in one minute each, and what a guard is.
- "Design a system that takes any PyTorch model and deploys it optimized": walk through capture, canonicalize, pass pipeline, verify, compile, serve.
- Explain online softmax and why FlashAttention is IO-aware.

**Split with Pardha:** one owns `capture/` and the graph-break report, the other owns `passes/` and the attention kernel. Pair on the custom-op registration, which joins the two.

## Phase 5: Quantization, pruning and sparsity (weeks 9–10, 12 h)

**Goal:** Shrink and speed up the model with quantization and sparsity passes, and prove with the quality set which trade-offs are safe. This is the core of the NVIDIA team's TensorRT Model Optimizer work.

**Use, build, compare:** Quantize the model with [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) (INT8 SmoothQuant, FP8, INT4 AWQ) and serve the checkpoints in vLLM. Build `passes/quantize_*.py` and a Triton INT4/INT8 weight-only matmul. Compare memory, TPOT, throughput and quality for BF16 vs each format, in Model Optimizer + vLLM vs Infernexa.

**Concepts to learn in depth**

- Number formats: FP32, BF16, FP16, FP8 (E4M3, E5M2), INT8, INT4, and the block-scaled formats MXFP8/MXFP4 and NVFP4 (16-element blocks with FP8 scales).
- Quantization math: scale and zero-point, symmetric vs asymmetric, per-tensor vs per-channel vs per-group, rounding, clipping and calibration.
- What to quantize: weight-only (W4A16, W8A16) vs weights and activations (W8A8, FP8, W4A4), KV cache quantization; why activation outliers make LLMs hard.
- Methods: PTQ vs QAT and quantization-aware distillation; SmoothQuant, AWQ, GPTQ; mixed precision chosen per layer.
- Why weight-only INT4 speeds up memory-bound decode but not compute-bound prefill; dequantize-in-kernel.
- Pruning and sparsity: unstructured vs structured pruning (heads, MLP channels, layers), 2:4 semi-structured sparsity on Tensor Cores, Wanda and SparseGPT, distillation to recover quality; neural architecture search at a conceptual level (Minitron, Puzzle).

**Deliverables**

- [ ] Model Optimizer runs: FP8, INT8 SmoothQuant and INT4 AWQ checkpoints, served in vLLM, with report rows.
- [ ] `passes/quantize_int8.py`: per-channel weight-only INT8 PTQ with calibration on 128 samples.
- [ ] `passes/quantize_awq.py`: a simplified AWQ (activation-aware per-group INT4 scales); compare its perplexity to Model Optimizer's AWQ.
- [ ] `kernels/qmatmul.py`: Triton W4A16 matmul that dequantizes in registers; correctness tests and a decode-speed comparison vs BF16.
- [ ] FP8 run on an L4 or SOL GPU (T4 has no FP8 Tensor Cores): weights + KV cache in FP8.
- [ ] `passes/sparsity_24.py`: 2:4 magnitude pruning with `to_sparse_semi_structured`, plus one structured-pruning experiment (drop 25% of MLP channels), with quality numbers.
- [ ] A Pareto chart: quality vs tokens/sec for every variant.

**Reading**

- IE: ch. 5.1 (number formats, quantization approaches, measuring quality impact).
- HO: ch. 6 "Model Compression" (quantization, distillation, pruning), ch. 9 step 6 (benchmarking a quantized Qwen3 in vLLM).
- Papers: LLM.int8(), SmoothQuant, GPTQ, AWQ, SparseGPT, Wanda, "Compact Language Models via Pruning and Knowledge Distillation" (Minitron), the NVFP4 blog.
- Model Optimizer docs and examples: `llm_ptq`, `llm_sparsity`, `pruning`.

**Questions to think about**

1. Why does INT4 weight-only make decode faster even though the math still runs in BF16?
2. Your AWQ result is worse than Model Optimizer's. Which detail explains the gap: group size, the scale search, or calibration data?
3. When is FP8 KV cache safe, and what does it buy you in batch size?
4. Why does 2:4 sparsity rarely speed up batch-1 decode in practice?
5. Perplexity barely moved but a GSM8K score dropped 5 points. Which metric do you trust, and why?

**Latest developments (December 2026)**

- NVFP4 (W4A4 with 16-element FP8-scaled blocks) on Blackwell is now the headline format. Model Optimizer added NVFP4 quantization-aware distillation tutorials, Hessian-aware NVFP4 weight scales (Sep 2026), AutoQuantize for automatic per-layer mixed precision (Aug 2026) and AutoQuant KV for per-layer KV cache formats (Oct 2026). Source: [Model Optimizer README](https://github.com/NVIDIA/Model-Optimizer).
- NVIDIA ships official NVFP4 checkpoints (Nemotron 3 Ultra, Nemotron 3.5 Super VL) made with Model Optimizer, so FP4 is moving from research to default.
- Model Optimizer's Puzzletron (May 2026) does heterogeneous pruning plus NAS, and its tutorials chain pruning, distillation and FP8 quantization, which mirrors the JD's "NAS, pruning, sparsity, quantization".
- vLLM made low-precision KV caches common: NVFP4 KV cache on more GPUs and FP8 KV by default for some models (v0.32, Oct 2026).

**Interview prep**

- Explain AWQ vs GPTQ vs SmoothQuant in 30 seconds each, and when to pick each.
- Draw the NVFP4 layout and compute its effective bits per weight (4 + 8/16 = 4.5).
- "Your quantized model is 2% worse. How do you debug it?": per-layer sensitivity, outlier channels, calibration set, mixed precision.
- Your Pareto chart is the strongest single artifact in this project. Know every point on it.

**Split with Pardha:** week 9, one runs Model Optimizer and vLLM baselines, the other writes the INT8 pass; week 10, one writes AWQ and the quantized matmul, the other does sparsity and pruning.

## Phase 6: Serving at scale and parallelism (weeks 11–12, 12 h)

**Goal:** Serve many users at once without wasting memory, split the model across 2 GPUs, and place Infernexa honestly next to vLLM and TensorRT-LLM.

**Use, build, compare:** Read vLLM's scheduler and KV block manager, and run vLLM and TensorRT-LLM (`trtllm-serve`) on the same model and workloads. Build paged KV, continuous batching, chunked prefill, prefix caching and tensor parallelism into `engine/` and `parallel/`. Compare goodput at rising request rates across all three, and explain every gap (CUDA graphs, attention kernels, scheduler overhead, Python).

**Concepts to learn in depth**

- PagedAttention: KV blocks, block tables, the free-block pool, copy-on-write, fragmentation and why it saved 60–80% of KV memory.
- Scheduling: static vs dynamic vs continuous (iteration-level) batching, chunked prefill, token budgets, preemption (swap vs recompute), fairness.
- Prefix caching: hash-based block reuse (vLLM) vs RadixAttention trees (SGLang); cache-aware routing.
- Advanced techniques to know (not build): speculative decoding (draft model, Medusa, EAGLE), prefill/decode disaggregation, KV cache offloading (LMCache), long-context handling.
- Parallelism: data, tensor, pipeline, sequence/context and expert parallelism; column- vs row-parallel linears (Megatron style); all-reduce, all-gather, reduce-scatter with NCCL; NVLink vs PCIe; where sequence parallelism splits LayerNorm/RMSNorm activations.
- Automated sharding: deriving a TP plan from the graph (as AutoDeploy does) vs hand-written plans; PyTorch DTensor and `parallelize_module`.
- Serving API: OpenAI-compatible streaming over SSE (kept thin: no auth, no multi-tenancy).

**Deliverables**

- [ ] `engine/kv_blocks.py`: block allocator and block tables; a paged attention path (Triton, or PyTorch gather for a first version).
- [ ] `engine/scheduler.py`: continuous batching with a token budget, chunked prefill and simple preemption; tests for admission and eviction.
- [ ] Prefix caching with hashed blocks; cold vs warm runs on the long-document workload.
- [ ] `parallel/tp.py`: column/row-parallel linears and attention heads split across 2 GPUs with `torch.distributed` (NCCL), plus sequence parallelism for RMSNorm; output matches single-GPU.
- [ ] A sharding pass in `passes/` that applies the TP plan to the captured graph automatically.
- [ ] `api/server.py`: thin FastAPI `/v1/chat/completions` with streaming.
- [ ] Head-to-head report: Infernexa vs vLLM vs TensorRT-LLM; goodput vs request-rate curves; 1 vs 2 GPU scaling.

**Reading**

- IE: ch. 4.3–4.4 (vLLM, SGLang, TensorRT-LLM, NVIDIA Dynamo), ch. 5.2–5.5 (speculative decoding, caching, model parallelism, disaggregation), ch. 7.2.1 (concurrency and batch sizing).
- HO: ch. 3 (building serving from scratch, batching, streaming), ch. 6 "Request Batching" and "Prefix Caching", ch. 7 (speculative decoding, multi-GPU, disaggregation, advanced KV caching), ch. 8 (vLLM scheduler deep dive, TensorRT-LLM, SGLang), ch. 9 step 8 (distributed serving).
- Papers: Orca (continuous batching), vLLM/PagedAttention, SGLang/RadixAttention, Sarathi-Serve (chunked prefill), Megatron-LM (tensor parallelism), DistServe.
- Code: Nano-vLLM (about 1,200 lines; read it before writing your scheduler), vLLM `v1/core/sched/` and `v1/core/kv_cache_manager.py`.

**Questions to think about**

1. What block size would you pick, and what does it trade between fragmentation and kernel efficiency?
2. Why does chunked prefill improve TPOT for other users but can raise the long request's TTFT?
3. On 2×T4 over PCIe, does tensor parallelism make your 0.5B model faster or slower? Why? When would it win?
4. How many all-reduces happen per layer in Megatron-style TP, and where does sequence parallelism change that?
5. Your engine is 3× slower than vLLM. Rank the reasons by size using your profiles.

**Latest developments (December 2026)**

- vLLM v0.31–0.33 (Oct–Nov 2026) reworked the scheduler (active-sequence caps, adaptive long-prefill thresholds), made Model Runner V2 the base for speculative decoding (GPU n-gram, draft models) and added prefill context parallelism. Source: [vLLM releases](https://github.com/vllm-project/vllm/releases).
- [SGLang v1.0](https://www.lmsys.org/blog/2026-12-04-sglang-v1) (4 Dec 2026) consolidates HiCache (hierarchical KV cache), speculative decoding, prefill/decode disaggregation and diffusion serving, with a new Rust router and plugin-registered kernels and attention backends.
- TensorRT-LLM now runs only on its PyTorch backend, with AutoDeploy doing automatic sharding; NVIDIA Dynamo orchestrates disaggregated serving across nodes.
- Disaggregated prefill/decode and KV cache offloading (LMCache, HiCache) are standard at scale; low-precision KV caches (FP8, NVFP4) stretch capacity further.

**Interview prep**

- Explain PagedAttention like an OS virtual-memory system: pages, page tables, copy-on-write.
- System design: "Serve Llama-70B to 10,000 users with p99 TTFT under 1 s." Cover memory math, quantization, TP degree, batching, prefix caching and autoscaling.
- Draw column- and row-parallel linears and mark where the all-reduce goes.

**Split with Pardha:** week 11, one builds the block allocator and paged attention, the other the scheduler and API; week 12, Pardha runs TP and TRT-LLM on SOL while Akhil runs TP on Kaggle 2×T4 and writes the sharding pass.

## Phase 7: Diffusion extension and wrap-up (week 13, 6 h)

**Goal:** Show that the Infernexa pipeline generalizes beyond LLMs by quantizing a diffusion model, then package the project so an interviewer can verify it in 5 minutes.

**Use, build, compare:** Quantize a small diffusion model (for example SD-Turbo, SDXL-Turbo, or a small Flux/SANA variant) with Model Optimizer's Diffusers example. Run your own INT8 or FP8 pass on its denoiser (UNet or DiT) through `capture/` and `passes/`. Compare latency per image, memory and quality (CLIP score or FID on a small prompt set) for BF16 vs Model Optimizer vs Infernexa.

**Concepts to learn in depth**

- How diffusion inference works: text encoder, denoiser (UNet or DiT), VAE decoder; the number of steps; classifier-free guidance doubling the batch.
- Why diffusion is compute-bound (large batched matmuls and convolutions over latents) unlike LLM decode, and what that means for quantization (W8A8 or FP8 helps; weight-only INT4 helps less).
- Few-step models (distillation, consistency models), caching across denoising steps, and attention optimizations for long image/video token sequences.
- Quality metrics for images: CLIP score, FID, side-by-side visual checks.

**Deliverables**

- [ ] `diffusion/quantize.py`: Infernexa pass applied to the denoiser; outputs a comparison grid of images.
- [ ] Report rows for BF16, Model Optimizer FP8/INT8 and Infernexa, with latency, memory and CLIP score.
- [ ] Final `bench/report.md` and a 2-page `README` with the architecture diagram, results table, Pareto chart and "how to reproduce".
- [ ] A 3-minute demo video and a 1-page interview story each (see below).
- [ ] First open-source PR submitted (see the milestones section).

**Reading**

- IE: ch. 2.3 (image generation mechanics), 2.4.3 (image generation bottlenecks), 6.5–6.6 (image and video generation optimization).
- HO: ch. 10 "Multimodal Serving".
- Model Optimizer `diffusers` examples; Hugging Face Diffusers optimization docs.

**Questions to think about**

1. Why can you quantize the denoiser aggressively but often must keep the VAE in higher precision?
2. Where does quantization error compound over 20–50 denoising steps?
3. Which Infernexa passes carried over unchanged, and which assumed an LLM? What would make them generic?

**Latest developments (December 2026)**

- Model Optimizer supports post-training quantization for Diffusers pipelines alongside LLMs and VLMs. SGLang v1.0 now serves diffusion models too, so LLM serving engines are becoming multimodal.
- Image and video models are moving to DiT architectures and few-step generation, which makes attention and FP8/FP4 quantization the main levers.

**Interview story (fill with your real numbers)**

Use the blueprint's narrative: workload and target → profiler finding → hypothesis → implementation → correctness check → repeated measurement → trade-off. For example: "On the long-answer workload, decode was memory-bound at 40% of peak bandwidth. I wrote an INT4 AWQ pass and a Triton W4A16 kernel, kept perplexity within X%, and cut TPOT by Y×. It lost to vLLM's Marlin kernel by Z% because …". Prepare one story per phase; a negative result told honestly is a strong story.

## JD coverage map

Every item in the NVIDIA Deep Learning Software Engineer, Inference and Model Optimization (NCG 2027) description maps to at least one phase and one artifact you can show.

| JD item | Phase | Evidence in Infernexa |
| --- | --- | --- |
| Optimize LLMs and diffusion models for inference | 2–7 | `bench/report.md`, Pareto chart, diffusion results |
| Neural architecture search | 5 (concept), ext. | Minitron/Puzzletron reading; structured-pruning experiment; NAS in months 4–6 |
| Pruning and sparsity | 5 | `passes/sparsity_24.py`, MLP-channel pruning with quality numbers |
| Quantization | 5, 7 | INT8, FP8, INT4 AWQ passes; Model Optimizer comparison; diffusion quantization |
| Automated deployment strategies | 4, 6 | `capture/` + `passes/` pipeline, automatic sharding pass |
| TRT Model Optimizer | 5, 7 | Model Optimizer PTQ runs for LLM and Diffusers; OSS milestone |
| Train, develop, deploy generative models with NVIDIA's stack | 0–1, 6 | nanoGPT training, own model core, served via vLLM, TensorRT-LLM and Infernexa |
| TorchDynamo, torch.export, torch.compile | 4 | Exported graphs of 3 model families, graph-break report, compile comparison |
| Standardized graph from arbitrary torch models | 4 | ATen graph export of unmodified HF models, canonicalizing passes |
| Tensor parallelism, sequence parallelism | 6 | `parallel/tp.py`, SP for RMSNorm, 1 vs 2 GPU results |
| Efficient attention kernels with KV caching | 2, 4, 6 | KV cache, Triton FlashAttention-style kernel, paged attention |
| Use performant kernels in a deployment solution | 4 | Custom ops registered and swapped in by passes |
| Profile GPU kernel-level performance | 3, every phase | Nsight Systems/Compute traces, roofline notes |
| TRT, TRT-LLM | 4, 6 | TensorRT reading (IE 4.2.3), `trtllm-serve` head-to-head |
| Modular, scalable software platform, broad model support | 4 | `Pass` interface, plug-in passes, tests across model families |
| Python, PyTorch, HuggingFace | all | Whole repo |
| CUDA, CUTLASS, Triton kernels | 3–5 | CUDA C++ lab, Triton RMSNorm, RoPE, attention, quantized matmul; CuTe DSL in months 4–6 |
| GPU architecture and compilation stack | 3, 4 | Architecture notes, Triton-to-PTX, Inductor codegen reading |
| Debugging, performance analysis, test design | all | pytest numerical tests, CI, measurement protocol |
| Algorithms and programming fundamentals | all | 2 LeetCode mediums per week from week 1 |
| Contributions to PyTorch, JAX or ML frameworks | 7, ext. | OSS milestones below |
| Written and verbal communication, teamwork | all | Weekly PR reviews with Pardha, README, report, demo video |

## Open-source contribution milestones

The target is one submitted PR by week 13 and one merged PR by month 6. Start small: a reproduced bug, a test or a doc fix is a real first contribution, and reviewers remember people who follow through.

| By | Milestone | Where to look |
| --- | --- | --- |
| Week 4 | Build vLLM from source, run its tests, join the vLLM and SGLang Slack; file one clear issue or reproduce an open one from your benchmarking | vLLM issues labeled `good first issue` or `bug` in `benchmarks/` |
| Week 8 | Read Model Optimizer's CONTRIBUTING.md; fix a doc, example or test in Model Optimizer or PyTorch (graph breaks you found in HF models are good material) | [Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) examples; PyTorch issues labeled `module: dynamo` or `oncall: export` |
| Week 10 | Comment on one open quantization or sparsity issue with a reproduction and numbers from your Pareto runs | Model Optimizer, vLLM `quantization/` |
| Week 13 | Submit one PR: a test, a bug fix, a missing example, or a small kernel or benchmark improvement | vLLM, SGLang or Model Optimizer |
| Month 4–6 | Get one PR merged; stretch: onboard a model to TensorRT-LLM AutoDeploy or add a Model Optimizer example for a new model family | TensorRT-LLM AutoDeploy, Model Optimizer |

The strongest fit for this JD is Model Optimizer or TensorRT-LLM AutoDeploy, because they are the team's own products. vLLM and SGLang have more newcomer-friendly issues and faster review.

## Budget and hardware plan

The plan fits $10–30 a month for Akhil: write and test code on the Mac, run on free GPUs, and pay only for short FP8 and benchmark runs. Pardha's ASU SOL access covers the longer GPU jobs both of you need.

| Resource | Used for | Cost |
| --- | --- | --- |
| Mac (MPS, CPU) | Phases 0–1, all code writing, CPU unit tests, mock-engine tests | Free |
| Google Colab free (T4, 16 GB) | vLLM baseline, CUDA lab, first profiles | Free, sessions time out |
| Kaggle notebooks (T4 or 2×T4) | Weekly benchmarks, 2-GPU tensor parallelism over PCIe | Free weekly GPU quota |
| ASU SOL via Pardha (A100/H100 class) | Nsight traces, TRT-LLM, FP8, long benchmark sweeps | Free (Pardha's allocation) |
| Vast.ai or RunPod RTX 4090 (Ada, has FP8) | Akhil's own FP8 and kernel runs | About $0.30–0.90/h |
| Vast.ai or RunPod H100 | One optional run to show H100 numbers | About $2.10–4.00/h |

Prices from [Neurohive's cloud GPU pricing guide](https://neurohive.io/en/guides/cloud-gpu-pricing/), October 2026 snapshot; marketplace prices move weekly.

**Estimated paid usage:** December $0; January about 10 h on a 4090 ($3–9); February about 20 h on a 4090 plus 2 h on an H100 ($10–25); March about 10 h ($3–9). Rules that keep it low:

- Develop and debug on the Mac or a free notebook; rent only to run a finished script.
- Script every run (`scripts/run_bench.sh`) so a paid session starts measuring within 5 minutes.
- Store models and results in a Hugging Face or Google Drive cache, not on the rented disk.
- Stop instances the moment a run ends; set a spending cap on the provider account.
- T4 limits: no BF16 or FP8 Tensor Cores and limited support in newer Triton/vLLM features. Use T4 for learning, and SOL or a 4090 for numbers you will quote.

## Months 4–6 extension (optional, toward expert depth)

The core gives breadth with one real artifact per topic. These tracks turn the topics an interviewer probes hardest into depth. Pick two.

| Track | What to build | Why it matters for the role |
| --- | --- | --- |
| Kernels | A CUTLASS or CuTe DSL GEMM; a Marlin-style INT4 kernel; Nsight Compute tuning to 70%+ of peak | "High-performance kernels in CUDA, CUTLASS" |
| Low precision | NVFP4 on a Blackwell rental; QAT or quantization-aware distillation; per-layer mixed precision search | Model Optimizer's main direction in 2026 |
| Automated deployment | Support 5+ model families including one MoE and one VLM in `capture/` + `passes/`; onboard a model to TRT-LLM AutoDeploy | "Broad model support", automated deployment |
| Advanced serving | Speculative decoding (EAGLE-style), prefill/decode disaggregation, KV offloading, expert parallelism for MoE | Current frontier in vLLM, SGLang, Dynamo |
| NAS and pruning | Minitron-style width/depth pruning plus distillation on a 1B model; read Puzzletron | "Neural architecture search and pruning" |
| Open source | Two or more merged PRs in vLLM, SGLang, PyTorch or Model Optimizer | "Ways to stand out" |

## Resources

**Books (attached):** *Inference Engineering* (IE) and *Hands-On LLM Serving and Optimization* by Chi Wang and Peiheng Hu (HO). Chapter references are in each phase.

**Courses and videos:** Andrej Karpathy, "Let's build GPT" and "Deep Dive into LLMs"; GPU MODE lectures; Hugging Face LLM Course; Stanford CS336 (Language Modeling from Scratch) lectures on systems.

**Docs and code:** [vLLM](https://github.com/vllm-project/vllm) and its benchmarking CLI; Nano-vLLM; [SGLang](https://github.com/sgl-project/sglang); [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM); [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer); PyTorch torch.compile and torch.export tutorials; Triton tutorials; CUDA C++ Programming Guide; Nsight Systems user guide.

**Sources for the latest developments (checked 13 December 2026):**

- [vLLM releases](https://github.com/vllm-project/vllm/releases) (v0.31–0.33, Oct–Nov 2026)
- [SGLang v1.0 announcement](https://www.lmsys.org/blog/2026-12-04-sglang-v1) (4 Dec 2026)
- [TensorRT-LLM AutoDeploy blog](https://developer.nvidia.com/blog/automating-inference-optimizations-with-nvidia-tensorrt-llm-autodeploy/) (9 Feb 2026)
- [TensorRT-LLM: TensorRT backend removed](https://nvidia.github.io/TensorRT-LLM/legacy/tensorrt-backend-removal.html)
- [NVIDIA Model Optimizer README and news](https://github.com/NVIDIA/Model-Optimizer)
- [PyTorch 2.12 release](https://pytorch.org/blog/pytorch-2-12/) (May 2026)
- [FlexAttention + FlashAttention-4](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/) (Mar 2026)
- [Cloud GPU pricing, Neurohive](https://neurohive.io/en/guides/cloud-gpu-pricing/) (Nov 2026)
