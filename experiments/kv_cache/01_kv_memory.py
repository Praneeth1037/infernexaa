# =============================================================================
# KV cache memory experiment (Qwen2.5-0.5B-Instruct)
#
# INTERVIEW SUMMARY (say this first):
#   "Before optimizing anything, I wanted to know what the KV cache costs.
#    I derived the bytes-per-token formula from the model config, then
#    measured the real cache tensors after a prefill pass. They matched
#    exactly: 24,576 bytes per token in FP32, 12,288 in BF16. GQA makes the
#    cache 7x smaller than full multi-head attention. That number tells me
#    how many concurrent requests fit on a GPU, which drives cost per request."
# =============================================================================

# PyTorch: tensor math on CPU or GPU. Everything the model computes is a tensor.
import torch

# Hugging Face Transformers.
# AutoModelForCausalLM: reads config.json ("architectures": Qwen2ForCausalLM)
#   and builds the matching class. "Causal LM" = predicts the next token from
#   previous tokens only (decoder-only, like GPT, Llama, Qwen).
# AutoTokenizer: text <-> token IDs (Qwen uses byte-level BPE, ~151K vocab).
from transformers import AutoModelForCausalLM, AutoTokenizer

# Model ID on the Hugging Face Hub. Small enough for a laptop, but the same
# architecture family as Llama, so everything here transfers to bigger models.
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# Load the tokenizer from the local Hugging Face cache.
tokenizer = AutoTokenizer.from_pretrained(MODEL)

# Load the model weights.
# INTERVIEW: weight memory = parameters x bytes per parameter.
#   494M params x 4 bytes (FP32) ~= 2.0 GB; in BF16 ~= 1.0 GB; INT4 ~= 0.25 GB.
#   I use FP32 here for exact numbers; production serving uses BF16 or lower.
# .eval(): turns off training-only layers such as dropout.
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()

# The architecture numbers from config.json.
# INTERVIEW: "I can estimate the memory of any model from its config.json
#   before I ever load it on a GPU" - that is how you capacity-plan.
config = model.config


# -----------------------------------------------------------------------------
# 1. PREDICT: the KV cache formula
# -----------------------------------------------------------------------------

# 24 decoder layers. Each layer has its own attention, so its own K/V cache.
layers = config.num_hidden_layers

# 14 query heads: each head attends to the context in its own subspace.
q_heads = config.num_attention_heads

# 2 key/value heads. This is GQA (grouped-query attention):
#   14 query heads share 2 KV heads, so 7 query heads read each KV head.
# INTERVIEW: MHA = one KV head per query head; MQA = a single KV head for all;
#   GQA sits in between - most of MHA's quality with most of MQA's memory savings.
kv_heads = config.num_key_value_heads

# Head dimension = hidden size / query heads = 896 / 14 = 64.
head_dim = config.hidden_size // q_heads

# FP32 = 4 bytes per number. BF16/FP16 = 2. FP8 = 1.
bytes_per_element = 4

# KV bytes per token = 2 (K and V) x layers x KV heads x head dim x bytes.
#   = 2 x 24 x 2 x 64 x 4 = 24,576 bytes per token (FP32).
# INTERVIEW: say each factor out loud; interviewers ask you to derive this.
#   Note what is NOT in it: the number of query heads, and the MLP size.
#   Only the attention K/V projections are cached.
per_token = 2 * layers * kv_heads * head_dim * bytes_per_element

print(
    f"layers={layers}  query heads={q_heads}  KV heads={kv_heads}  head dim={head_dim}")
print(
    f"Formula: 2 x {layers} x {kv_heads} x {head_dim} x {bytes_per_element} = {per_token:,} bytes per token")


# -----------------------------------------------------------------------------
# 2. MEASURE: fill a real cache and count its bytes
# -----------------------------------------------------------------------------

# A prompt of known length (~240 tokens).
text = "Inference engineering is about serving models fast and cheaply. " * 20

# Tokenize. Shape (1, 241) = (batch size, sequence length).
input_ids = tokenizer(text, return_tensors="pt").input_ids

# inference_mode(): no autograd graph, no gradient bookkeeping.
# INTERVIEW: it is stricter and slightly faster than torch.no_grad();
#   use it for any pure inference path.
with torch.inference_mode():
    # PREFILL: one forward pass over all prompt tokens at once.
    # It computes K and V for every token in every layer and stores them.
    # INTERVIEW: prefill is compute-bound (big matrix multiplies over many
    #   tokens) and sets TTFT; decode is memory-bandwidth-bound and sets TPOT.
    output = model(input_ids=input_ids, use_cache=True)

# Get the cache object. Transformers 5.x calls it "cache"; older versions
# call it "past_key_values". This line works with both.
cache = output["cache"] if "cache" in output else output["past_key_values"]

# The K tensor of layer 0.
keys = cache.layers[0].keys

# Shape (1, 2, 241, 64) = (batch, KV heads, tokens, head dim).
# INTERVIEW: the tokens dimension grows by 1 every decode step. Hugging Face
#   grows this tensor by concatenation per request; vLLM instead stores it in
#   fixed-size blocks (PagedAttention) to avoid fragmentation and copying.
print(
    f"Layer 0 keys shape: {tuple(keys.shape)}  = (batch, KV heads, tokens, head dim)")

# Sum the real bytes of every K and V tensor in every layer.
measured = 0
for layer in cache.layers:
    # numel() = number of elements; element_size() = bytes per element.
    measured += layer.keys.numel() * layer.keys.element_size()
    measured += layer.values.numel() * layer.values.element_size()

# Number of tokens that went through prefill (sequence-length dimension).
tokens = input_ids.shape[1]
print(f"Tokens in cache: {tokens}")

# Prediction vs measurement. They must match exactly.
# INTERVIEW: "I always predict a number before measuring it. When they
#   disagree, either my model of the system or the code is wrong."
print(f"Measured: {measured:,} bytes   Formula: {per_token * tokens:,} bytes   Match: {measured == per_token * tokens}")


# -----------------------------------------------------------------------------
# 3. INTERPRET: what GQA saves and what one request costs
# -----------------------------------------------------------------------------

# Same formula with one KV head per query head (full multi-head attention).
mha_per_token = 2 * layers * q_heads * head_dim * bytes_per_element
print(f"With full multi-head attention ({q_heads} KV heads): {mha_per_token:,} bytes per token, "
      f"{mha_per_token // per_token}x more")

# Production serving precision: BF16 halves the cache (2 bytes, not 4).
# INTERVIEW: an FP8 KV cache halves it again; it is one of the cheapest
#   ways to fit more concurrent users, at a small, measurable quality risk.
bf16_per_token = per_token // 2

# KV cache per request for the three Infernexa workloads (prompt + output):
#   chatbot 128 + 128, long answer 512 + 512, long document 2048 + 32.
for name, length in [("chatbot", 256), ("long answer", 1024), ("long document", 2080)]:
    print(f"{name:14} {length:5} tokens in BF16: {bf16_per_token * length / 2**20:6.1f} MiB per request")

# INTERVIEW - capacity math (the reason this experiment exists):
#   concurrent requests ~= (GPU memory - weights - activations) / KV per request
#   Example, 16 GB T4, BF16: weights ~1 GB, so ~15 GB / 24.4 MiB ~= 600
#   long-document requests before overhead. Real capacity is lower
#   (activations, fragmentation, memory the engine reserves).
#   More KV bytes per request -> fewer users per GPU -> higher cost per request.
