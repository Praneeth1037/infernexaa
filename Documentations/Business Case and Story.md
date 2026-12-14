# Infernexa: The Business Story

Why the project exists, told as one company's move from a closed-model API to open models on its own GPUs. Each chapter of the story maps to a phase of the [study plan](Plan.md), so the story you tell in an interview is the same work you did in the repo.

**Honesty rule.** The company below is fictional and the workloads are simulated; the plan already says the report must state that. In an interview, say "I designed Infernexa around a realistic migration scenario", never "my company did this". Every number you quote must come from your own runs in `bench/report.md`. The dollar figures in this document are labeled assumptions that show how the math works; replace them with measured values.

## The company

**HelpDeskCo** (fictional) is a B2B SaaS company that sells customer-support software. It has three AI features, which are exactly Infernexa's three workloads:

| Feature | What the user does | Infernexa workload |
| --- | --- | --- |
| Support chatbot | A customer's end user asks a question and expects a fast, streaming answer | Chatbot: 128-token prompts, 128-token answers, bursty arrivals |
| Document analysis | A support agent asks many questions about the same long contract or policy | Long document: 2,048-token prompts, 32-token answers, shared prefixes |
| Developer assistant | An integration engineer asks for code that calls HelpDeskCo's API | Long answer: 512-token prompts, 512-token answers |

## Chapter 1: The API era (the right call at the start)

HelpDeskCo launched all three features on a closed-model API: one API key, no GPUs, no inference team. That was the right decision. Before a product has found its market, requirements change weekly, and paying per token costs nothing when nobody is using the product.

Both books agree. *Inference Engineering* (IE) ch. 1.1 says most products start with pay-per-token APIs while looking for product-market fit, and ch. 1.3 says "before product-market fit, it's not worth spending time or money on doing your own inference." *Hands-On LLM Serving* (HO) ch. 1 opens with a startup example that starts on a managed provider for the same reason.

**Interview line:** "Starting on a closed API was correct. The question was never 'API or not', it was 'at what point does owning inference pay off?'"

## Chapter 2: Growth breaks the API model

A year later, HelpDeskCo has enterprise customers and real traffic. Six problems appear, each tied to one feature.

| # | Problem | Where it hurts | Why the API cannot fix it |
| --- | --- | --- | --- |
| 1 | **The bill grows linearly with usage.** Every new customer adds tokens, and document analysis re-sends the same 2,000-token contract with every question. | Document analysis | Per-token pricing has no economies of scale for you; cost is "a linear function of usage" (IE 7.4.2) |
| 2 | **Latency is out of your hands.** First-token time swings with the provider's load, and rate limits reject requests during traffic bursts. | Support chatbot | Shared endpoints are tuned for the provider's throughput, not your latency; you cannot change batching, hardware or scheduling (IE 1.1, Preface) |
| 3 | **The provider's uptime caps yours.** A provider outage is a HelpDeskCo outage. | All features | IE's Preface puts closed APIs at about two nines of uptime and dedicated open-model deployments at four nines or better |
| 4 | **Customers refuse to send their data out.** Healthcare and finance customers will not let contracts leave a boundary they control (GDPR, HIPAA, data residency). | Document analysis | Data leaves your infrastructure by definition (HO ch. 1, the CRM example; IE 1.2.3) |
| 5 | **A general model is a poor fit for the domain.** The frontier model is verbose and slow for short structured answers, and a small model fine-tuned on HelpDeskCo's own API docs would do better. | Developer assistant | Vendors may not serve your fine-tuned weights, or charge more for it; HO ch. 1 notes OpenAI charged 50% more to serve fine-tuned models in early 2025 |
| 6 | **No control over the model itself.** The provider updates or retires model versions on its own schedule, so behavior can change under you. | All features | You cannot pin the weights you do not own |

## Chapter 3: The decision, made honestly

HelpDeskCo decides to move to **open models on dedicated GPUs**. This is not because open is always better; it is because the company now meets the three conditions IE ch. 1.1 gives for switching: **scale** (enough traffic that paying per GPU beats paying per token), **specialization** (custom models, strict latency and uptime needs) and **orchestration** (several models in one pipeline).

**Closed API vs open model on your own GPUs**

| Dimension | Closed-model API | Open model, self-hosted |
| --- | --- | --- |
| Cost model | Price per token; linear in usage | Price per GPU-hour; falls per request as you serve more on each GPU |
| Cost at low volume | Cheap: pay only for what you use | Expensive: an idle GPU still costs money |
| Cost at high volume | Expensive | IE's Preface cites "often at least 80 percent less expensive at scale" |
| Latency | Provider decides; noisy neighbors, rate limits | You tune batching, caching, kernels and hardware for your SLO |
| Uptime | Capped by the provider | Yours to engineer |
| Data privacy | Data leaves your boundary | Data stays in your VPC or data center |
| Domain fit | General-purpose; fine-tuning limited or pricier | Fine-tune and serve a small specialist model |
| Model control | Versions change under you | Pinned weights, reproducible behavior |
| Raw capability | Frontier quality on the hardest tasks | Usually a smaller model; must prove it is good enough |
| Engineering effort | One API key | An inference team, on-call, capacity planning |

**What the move costs (say this before the interviewer does):**

- **Engineering time.** Total cost of ownership is GPU cost plus the engineers who build and run the stack (IE 7.4.2).
- **A spending floor.** Dedicated GPUs cost money even at 3 a.m. with no traffic.
- **Quality risk.** A 0.5B to 3B model is not a frontier model. It is only acceptable if it passes the quality bar for that specific task.
- **Operational risk.** You now own outages, scaling and upgrades.

**The hybrid answer.** HelpDeskCo keeps the closed API as a fallback and for the rare questions the small model cannot handle. Moving to open models is not all-or-nothing.

## Chapter 4: The unit economics

After the move, the business question changes from "how many tokens did we use?" to:

> **How many requests can one GPU serve per second while still meeting the latency target at acceptable quality?**

That number is **goodput**, and it sets the cost of every request:

```
API cost per request       = input_tokens × input_price + output_tokens × output_price
Dedicated cost per request = GPU_price_per_hour ÷ (goodput_per_GPU × 3,600)
GPUs needed                = peak_requests_per_second ÷ goodput_per_GPU
Monthly dedicated TCO      = GPUs × 730 hours × GPU_price_per_hour + engineering cost
```

**Worked example (all inputs are assumptions, for illustration only):**

- API price: $1.00 per million input tokens, $4.00 per million output tokens.
- Traffic: 1 million requests a day (600K chatbot, 300K document, 100K developer), with peaks at 3× the average, so about 35 requests per second at peak.
- GPU price: $1.00 per GPU-hour.

| | Per request | Per day | Per month |
| --- | --- | --- | --- |
| Chatbot on the API (128 in, 128 out) | $0.00064 | $384 | |
| Document analysis on the API (2,048 in, 32 out) | $0.00218 | $653 | |
| Developer assistant on the API (512 in, 512 out) | $0.00256 | $256 | |
| **API total** | | **$1,293** | **≈ $38,800** |
| Self-hosted, unoptimized: goodput 2 req/s per GPU → 18 GPUs | | | ≈ $13,100 + engineering |
| Self-hosted, optimized: goodput 10 req/s per GPU → 4 GPUs | | | ≈ $2,900 + engineering |

Three lessons from this table, all good interview material:

1. **Optimization is the business case.** The same self-hosted move costs 4.5× more GPU money before optimization than after. Raising goodput is directly cutting cost, which is why Infernexa measures goodput rather than raw speed.
2. **Engineering cost matters at this volume.** One inference engineer can cost more per month than the optimized GPU bill, so at 1M requests a day the case rests as much on latency, privacy and domain fit as on GPU cost. At 10× the traffic, the cost case becomes overwhelming.
3. **The comparison is only fair if quality holds.** The API serves a frontier model; the GPUs serve a small one. Without the quality gate in Chapter 5, the cost numbers mean nothing.

Infernexa's job is to replace the assumed goodput numbers with measured ones.

## Chapter 5: Pick the smallest model that is good enough, per task

IE ch. 1.3: "the most important decision in model performance optimization isn't the runtime engine or speculation algorithm, it's which model you choose." The rule is to find the smallest, easiest-to-run model that passes your evals for the task.

For each feature, HelpDeskCo:

1. Writes a task-specific eval (IE 1.3.1: evals tailored to your product beat public benchmarks).
2. Tries the smallest candidate first (Qwen2.5-0.5B, then 1.5B, then 3B) and stops at the first that passes.
3. Considers fine-tuning a small model if none pass (IE 1.3.2), and keeps the closed API as the fallback for what still fails.

In Infernexa, the held-out quality set plays the role of these evals, and every optimization must pass it before it counts.

## Chapter 6: Optimize per workload

Each feature has a different bottleneck, so each gets a different optimization recipe. This is the core of the project.

| Feature | Proposed SLO (agree on these) | What hurts | Bottleneck | Optimizations that matter | Built in phase |
| --- | --- | --- | --- | --- | --- |
| Support chatbot | p95 TTFT < 500 ms, TPOT < 50 ms | Slow first response under bursty traffic | Queueing and scheduling | Continuous batching, token-budget scheduling, chunked prefill, CUDA graphs | 2, 4, 6 |
| Document analysis | p95 TTFT < 2 s | Long prompts and the same document re-sent with every question | Prefill compute and KV cache capacity | Prefix caching, paged KV cache, chunked prefill, FP8 KV cache | 2, 5, 6 |
| Developer assistant | TPOT < 30 ms | Long answers that stream slowly | Decode memory bandwidth | INT4/INT8 weight quantization, fused Triton kernels, CUDA graphs | 3, 4, 5 |

## Chapter 7: The migration, step by step (the build)

Each step below is one phase of the plan, told from the company's point of view.

| Step | The company's problem | What you build in Infernexa | What you measure | Read |
| --- | --- | --- | --- | --- |
| 1. Own the model (Phase 1, wk 1–2) | "We can't optimize a model we don't understand." | A Qwen2.5 decoder in plain PyTorch that matches Hugging Face's logits | Logit error vs HF; parameter count; KV bytes per token | IE 2.1–2.2; HO ch. 2 |
| 2. First self-hosted deployment (Phase 2, wk 3–4) | "Before we promise savings, what does one GPU actually do?" | Generation engine with a KV cache; workload generator and benchmark harness; vLLM baseline | TTFT, TPOT, throughput, goodput at concurrency 1, 4 and 16 | IE 1.4, 2.4, 4.5; HO ch. 2, 4, 5 |
| 3. Find the real bottleneck (Phase 3, wk 5–6) | "The developer assistant streams slowly. Why?" | Profiles with Nsight; Triton RMSNorm and RoPE kernels | Achieved memory bandwidth vs peak; end-to-end TPOT change | IE 3.1–3.2, 4.1; HO ch. 5, 6 |
| 4. Stop hand-tuning (Phase 4, wk 7–8) | "Product wants to try a new model every month; we can't rewrite each one." | Graph capture with `torch.export` and a pass framework that applies optimizations automatically | Eager vs compiled vs Infernexa passes; compile time | IE 2.5, 4.1–4.2; HO ch. 6 |
| 5. Fit more users per GPU (Phase 5, wk 9–10) | "Each GPU must carry more traffic without worse answers." | INT8, FP8 and INT4 quantization passes; 2:4 sparsity; pruning | Pareto chart of quality vs speed; memory per GPU | IE 5.1; HO ch. 6, ch. 9 step 6 |
| 6. Survive real traffic (Phase 6, wk 11–12) | "Bursts at 9 a.m. and long contracts are killing latency." | Paged KV cache, continuous batching, chunked prefill, prefix caching, tensor parallelism, streaming API | Goodput vs request rate; cold vs warm prefix cache; 1 vs 2 GPUs; Infernexa vs vLLM vs TensorRT-LLM | IE 4.3–4.4, 5.2–5.5; HO ch. 3, 6, 7, 8, 9 |
| 7. A new product line (Phase 7, wk 13) | "Marketing wants generated images for help articles." | The same quantization pass applied to a diffusion model | Latency per image, memory, CLIP score | IE 2.3, 6.5–6.6; HO ch. 10 |

**The ending.** The final `bench/report.md` answers the board's question for each feature: cost per request on the API vs self-hosted before and after optimization, at the same SLO and a measured quality difference. That table is the end of the story.

## What "production-ready" means for this project

The plan builds production *engineering practice*: pinned versions, run manifests, tests in CI, reproducible benchmarks, quality gates and a streaming API. To fit 84 hours, it deliberately trims some production *operations* features: API auth, bounded admission, failure and recovery drills, and runbooks.

If you want to say "production-ready" in an interview, propose adding back a small set during Phase 6, about 4 to 6 hours in total:

1. **Admission control:** a bounded queue that rejects overload with HTTP 429 instead of letting latency grow without limit.
2. **Health and readiness endpoints** on the API.
3. **Metrics:** request volume, input and output lengths, error codes, TTFT and TPOT percentiles, queue depth and GPU utilization (the list in IE 7.4.3).
4. **One container image** with pinned versions, so the same server runs on SOL and a rented GPU.

Otherwise, describe it accurately: "a production-style inference stack with measured results", not "a production service".

## How to tell it in an interview

**30-second version:** "Infernexa is built around a common migration: a company starts on a closed-model API, then hits cost, latency, privacy and domain-fit limits as it grows, and moves to open models on its own GPUs. The business question then becomes how many requests one GPU can serve within the latency target at acceptable quality. Infernexa takes a Hugging Face model, optimizes it automatically with graph capture, quantization and custom Triton kernels, serves it, and measures the gain of every step against vLLM and TensorRT-LLM on three customer workloads."

**2-minute version:** tell Chapters 2, 4 and 6 in that order: the problems, the goodput equation, then one workload's bottleneck and the optimization that fixed it, with your measured before and after numbers and the quality difference.

**Questions to expect, and the short answer:**

| Question | Answer in one line |
| --- | --- |
| Why not just stay on the API? | At scale, per-token cost grows linearly while dedicated cost per request falls with goodput, and the API can't give us latency control, data residency or cheap fine-tuned models. |
| When would you *not* self-host? | Before product-market fit, at low or very spiky volume, or when only a frontier model passes the evals. |
| How do you know quality didn't drop? | Every optimization must pass a held-out quality set within a fixed budget, or it is rejected. |
| How do you compare cost fairly? | Same workloads, same SLO, measured goodput, full TCO including engineering, over at least a week of traffic (IE 7.4.2). |
| Why is your engine slower than vLLM? | Name the measured reasons, ranked by size: CUDA graphs, attention kernels, scheduler overhead, Python. |
| Which optimization mattered most? | Answer per workload, from your report, with the bottleneck it targeted. |
| What would you do next? | Speculative decoding for the chatbot, KV cache offloading for long documents, fine-tuning a small model for the developer assistant. |

## Reading map for the story

| Topic | *Inference Engineering* (Kiely) | *Hands-On LLM Serving* (Wang and Hu) |
| --- | --- | --- |
| Closed vs open models, why companies switch | Preface; ch. 1.1 Scale and Specialization | Preface; ch. 1 "Why Study Model Serving?" |
| Knowing your app and its constraints | ch. 1.2 About Your App (online vs offline, consumer vs B2B, compliance) | ch. 1 deployment scenarios |
| Picking the model | ch. 1.3 Model Selection, 1.3.1 Evals, 1.3.2 Fine-Tuning | ch. 9 (benchmarking Qwen3 and its quantized version) |
| Cost math | ch. 7.4.2 Cost Estimation | ch. 7 "Cost and Latency Calculations", "Self-Hosting LLMs" |
| Running it in production | ch. 7.4.3 Observability | ch. 3–4 (serving system design, best practices) |
| An end-to-end optimization project | | ch. 9 "LLM Optimization in Practice" (an 8-step plan close to Infernexa's loop) |
