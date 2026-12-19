    Card 0; ZE_AFFINITY_MASK picks another. Utilization 0.98 means nothing else can share the card
    --max-model-len -1 fits the context to the free KV: 308,864 on mine
    --host 0.0.0.0 to serve the LAN
    Effort 0.2 is the default, the template's own is 0.9 (thinks much longer). Clients can still ask per request

 
The parts: what each one buys and how to drop it
ESIMD decode attention (ops/attention.py + the .so, built for this image only)

    Attention per decode step at 128K: 13.3 → 7.2 ms (with fp8 KV). Under 32K it saves ~1–2 ms
    Drop: delete both lines, or INK2_ESIMD_DECODE_ATTN: "0"

fp8 KV (attention.py, ops/attention_prefill.py, dspark.py)

    308K context with images, against 241K text-only in bf16. Cost: prefill ~6% slower (pages go through a bf16 copy)
    Only worth it with ESIMD: the stock Triton kernel is slower on fp8 than on bf16 above 8K
    Drop: --kv-cache-dtype auto and the two attention lines

INT4 draft head (dspark.py)

    −1.1 ms per draft round, +0.24 GB VRAM. Its acceptance cost isn't measured yet
    Drop: INK2_DRAFT_HEAD_INT4: "0". Keep the mount, fp8 KV needs it

Images (model.py, vision.py, ops/vision.py)

    One image per request, up to 2,704 tokens (2560x1440 fits, a 4K screenshot is refused). Costs ~0.6 GB of weights
    Drop: the three lines, add --language-model-only

Keep

    logits_processor.py (vllm#69186): the fp32 head on XPU, ~45% faster decode per the plugin author
    INK2_CUTLASS_MOE=1: +20–30% decode with DSpark (author's figure)

Flags

    --max-num-batched-tokens 1024: against 256, first token 40% sooner and +34% decode at 4 sessions; costs ~21K tokens of context
    --max-num-seqs 4: costs a single stream nothing
    --async-scheduling: not measured on its own
