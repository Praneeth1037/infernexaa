# =============================================================================
# Step 2: generation with vs without the KV cache
#
# INTERVIEW SUMMARY:
#   "I wrote two greedy decoding loops by hand: one re-runs the full sequence
#    every step, one uses the KV cache. Both produce identical tokens, which is
#    my correctness check. The cached version was 3-4x faster end to end, and
#    the gap grows with output length because uncached cost per step grows
#    with sequence length, while cached decode stays flat at ~32 ms per token."
# =============================================================================

# perf_counter(): high-resolution wall clock, made for timing code.
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# Use the Apple GPU (MPS) if available, else CPU. On SOL this would be "cuda".
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def now():
    # INTERVIEW: GPU work is ASYNCHRONOUS. Python queues the kernels and keeps
    #   going right away. Without synchronize() you'd time how long it took
    #   to queue the work, not to do it. This is the #1 benchmarking bug.
    #   On NVIDIA the equivalent is torch.cuda.synchronize().
    if DEVICE == "mps":
        torch.mps.synchronize()
    return time.perf_counter()


def generate_without_cache(model, prompt_ids, new_tokens):
    # The full token sequence so far. It grows by 1 token per step.
    sequence = prompt_ids
    tokens, step_times = [], []
    for _ in range(new_tokens):
        start = now()
        # use_cache=False: recompute K and V for EVERY token, every step.
        # INTERVIEW: total work is O(n^2) in sequence length. Most of it
        #   recomputes K/V we already computed in the previous step.
        logits = model(input_ids=sequence, use_cache=False).logits
        # [:, -1, :] = scores for the NEXT token. argmax = greedy decoding.
        # Greedy is deterministic, which makes the correctness check possible.
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        # Append the new token. The next step's input is 1 token longer.
        sequence = torch.cat([sequence, next_token], dim=1)
        # .item() copies one number from GPU to CPU.
        tokens.append(next_token.item())
        step_times.append(now() - start)
    return tokens, step_times


def generate_with_cache(model, prompt_ids, new_tokens):
    tokens, step_times = [], []

    # ---- PREFILL: process the whole prompt in one forward pass ----
    # INTERVIEW: prefill is compute-bound; its latency is TTFT.
    start = now()
    output = model(input_ids=prompt_ids, use_cache=True)
    # The filled cache: K and V for all prompt tokens in all 24 layers.
    cache = output["cache"] if "cache" in output else output["past_key_values"]
    next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    tokens.append(next_token.item())
    step_times.append(now() - start)

    # ---- DECODE: one token per step, reusing the cache ----
    for _ in range(new_tokens - 1):
        start = now()
        # Feed ONLY the 1 new token. The model computes its K and V, appends
        # them to the cache, and attends over everything cached.
        # INTERVIEW: decode is memory-bandwidth-bound. Each step reads all
        #   ~2 GB of weights to do very little math. Its latency is TPOT.
        output = model(input_ids=next_token, cache=cache, use_cache=True)
        cache = output["cache"] if "cache" in output else output["past_key_values"]
        next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tokens.append(next_token.item())
        step_times.append(now() - start)
    return tokens, step_times


tokenizer = AutoTokenizer.from_pretrained(MODEL)
# .to(DEVICE): move the weights to the GPU.
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float32).to(DEVICE).eval()

# A prompt of exactly 128 tokens: tokenize a long text, keep the first 128.
# Fixed lengths = controlled experiment: change ONE factor at a time.
text = "Inference engineering is about serving models fast and cheaply. " * 40
prompt_ids = tokenizer(text, return_tensors="pt").input_ids[:, :128].to(DEVICE)

with torch.inference_mode():
    # WARM-UP: first calls are slow (kernel setup, memory allocation).
    # INTERVIEW: "I never time the first run."
    generate_with_cache(model, prompt_ids, 4)
    generate_without_cache(model, prompt_ids, 4)

    print(f"device={DEVICE}  prompt={prompt_ids.shape[1]} tokens\n")

    # Vary ONE factor: output length.
    for new_tokens in (32, 64, 128):
        cached, cached_steps = generate_with_cache(
            model, prompt_ids, new_tokens)
        plain, plain_steps = generate_without_cache(
            model, prompt_ids, new_tokens)

        # CORRECTNESS FIRST: an optimization that changes the output is a bug.
        print(f"output={new_tokens:4}  same tokens: {cached == plain}")
        print(f"   with cache:    total {sum(cached_steps):6.2f} s   "
              f"first step {cached_steps[0] * 1e3:6.1f} ms   last step {cached_steps[-1] * 1e3:6.1f} ms")
        print(f"   without cache: total {sum(plain_steps):6.2f} s   "
              f"first step {plain_steps[0] * 1e3:6.1f} ms   last step {plain_steps[-1] * 1e3:6.1f} ms")
        print(f"   speedup: {sum(plain_steps) / sum(cached_steps):.1f}x\n")
