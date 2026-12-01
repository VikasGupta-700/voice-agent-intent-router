# Design & Architecture Decision Records (ADRs)

## 1. Real-Time Voice Latency Budget
In SIP/RTP voice pipelines (ASR -> Router -> LLM -> TTS), total end-to-end turn latency must stay under 200–400ms. Calling a frontier LLM to decide *which* workflow to run adds 300–800ms of wasted TTFT. This router executes in **<0.1ms P95** in-process.

## 2. Confidence-Threshold Fallback
If `max(softmax_probs) < confidence_threshold`, the router sets `escalated_by_fallback=True` and routes to `complex_dispute` (Tier-2 Frontier LLM), trading marginal token cost for zero silent failures on ambiguous utterances.
