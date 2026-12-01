# 🎙️ Voice Agent Intent & Cost Router

[![CI](https://github.com/VikasGupta-700/voice-agent-intent-router/actions/workflows/ci.yml/badge.svg)](https://github.com/VikasGupta-700/voice-agent-intent-router/actions/workflows/ci.yml)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-voice--agent--intent--router-FFD21E?style=flat-square)](https://huggingface.co/VikasGupta700/voice-agent-intent-router)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-voice--agent--intent--eval-FFD21E?style=flat-square)](https://huggingface.co/datasets/VikasGupta700/voice-agent-intent-eval)

A sub-millisecond **Intent & LLM Tier Router** built for real-time **Voice AI / CPaaS** platforms. Routes live conversational turns across deterministic IVR, fast Small Language Models (SLMs), Frontier LLMs, and live human-agent handoff to protect sub-200ms voice turn budgets while cutting token spend.

---

## Routing Tiers

![Architecture](docs/architecture.svg)

| Intent Class | Target Execution Tier | Est. Cost / 1K Turns |
| :--- | :--- | :--- |
| `faq_deterministic` | Tier-0: Deterministic IVR / Cache | \$0.05 |
| `crm_lookup` | Tier-1: Fast SLM + CRM Tool Call | \$0.45 |
| `rag_policy_qa` | Tier-1: Fast SLM + Hybrid RAG | \$0.80 |
| `complex_dispute` | Tier-2: Frontier Reasoning LLM | \$4.50 |
| `human_escalation` | Tier-3: Live SIP/Agent Handoff | \$0.00 |

Low-confidence predictions automatically fall back to `complex_dispute` (Tier-2) to prevent premature misrouting.

---

## Reproducible Benchmark Results

Evaluated via 5-fold cross-validation on **250 voice/CPaaS utterances** (`data/voice_intents_eval.jsonl` via `python eval/benchmark.py`):

| Metric | Observed Result |
| :--- | :--- |
| Dataset Size | 250 utterances (5 classes × 50) |
| 5-Fold CV Accuracy / Macro F1 | 100.0% / 1.000 (on template benchmark) |
| Mean / P95 Routing Latency | 0.060 ms / 0.089 ms |
| Simulated Cost Reduction vs. All-Frontier | **74.22%** |
| Test Suite (`python -m pytest`) | 3/3 passed |

---

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
python eval/benchmark.py
uvicorn router.api:app --app-dir src --reload
```
