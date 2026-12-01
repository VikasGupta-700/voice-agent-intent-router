"""Reproducible 250-utterance 5-class evaluation benchmark for Voice Agent Intent Router."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from router.model import TIER_MAPPING, VoiceIntentRouter  # noqa: E402


def build_dataset() -> list[dict]:
    rng = random.Random(7)
    templates = {
        "faq_deterministic": [
            "What are your customer support hours for {topic}?",
            "How do I reset my PIN for {topic}?",
            "Where can I find the office address for {topic}?",
            "What is the toll-free helpline number for {topic}?",
            "Is {topic} available on weekends?",
        ],
        "crm_lookup": [
            "Check the status of my open ticket regarding {topic}",
            "Update my callback phone number on {topic} account",
            "Look up my latest invoice and payment date for {topic}",
            "Verify my assigned account manager for {topic}",
            "Sync my recent call disposition to {topic} CRM",
        ],
        "rag_policy_qa": [
            "Explain the deductible and coverage rules for {topic}",
            "What compliance documents are required for {topic}?",
            "Does our enterprise SLA cover {topic} downtime?",
            "Summarize the renewal terms in the {topic} policy guide",
            "How does data residency apply to {topic}?",
        ],
        "complex_dispute": [
            "My claim for {topic} was denied twice and I need a multi-step appeal analysis",
            "Investigate why {topic} failover caused SLA breaches across two regions",
            "Compare regulatory liability clauses for {topic} under EU AI Act and DPDPA",
            "Reconcile conflicting billing adjustments on {topic} over the last three quarters",
            "Evaluate root cause of intermittent packet loss affecting {topic}",
        ],
        "human_escalation": [
            "Connect me to a human supervisor regarding {topic} right now",
            "Transfer this call to a live specialist for {topic}",
            "I want to speak with a senior manager about {topic} immediately",
            "Escalate my call to a live representative for {topic}",
            "Put me through to a human agent for {topic}",
        ],
    }
    topics = [
        "cloud telephony",
        "health insurance",
        "enterprise SIP trunk",
        "auto policy",
        "merchant onboarding",
        "KYC verification",
        "billing portal",
        "omnibus contract",
        "claims processing",
        "regional support",
    ]

    rows: list[dict] = []
    idx = 0
    for intent, tmpls in templates.items():
        for i in range(50):
            text = tmpls[i % len(tmpls)].format(topic=topics[i % len(topics)])
            rows.append({"id": f"utt-{idx:03d}", "text": text, "intent": intent})
            idx += 1

    rng.shuffle(rows)
    return rows


def run_benchmark() -> dict:
    rows = build_dataset()
    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    with open(data_dir / "voice_intents_eval.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    folds = 5
    fold_size = len(rows) // folds
    classes = sorted(TIER_MAPPING.keys())
    cm = {c: {"tp": 0, "fp": 0, "fn": 0} for c in classes}
    correct = 0
    latencies_ms = []
    router_cost = 0.0
    always_frontier_cost = len(rows) * TIER_MAPPING["complex_dispute"][1]

    for k in range(folds):
        val = rows[k * fold_size : (k + 1) * fold_size]
        train = rows[: k * fold_size] + rows[(k + 1) * fold_size :]

        model = VoiceIntentRouter(confidence_threshold=0.35)
        model.fit([r["text"] for r in train], [r["intent"] for r in train])

        for r in val:
            t0 = time.perf_counter()
            dec = model.route(r["text"])
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            router_cost += dec.estimated_cost_usd_per_1k
            pred = dec.intent
            truth = r["intent"]
            if pred == truth:
                correct += 1
                cm[truth]["tp"] += 1
            else:
                cm[pred]["fp"] += 1
                cm[truth]["fn"] += 1

    f1s = []
    for c, counts in cm.items():
        p = counts["tp"] / max(counts["tp"] + counts["fp"], 1)
        r = counts["tp"] / max(counts["tp"] + counts["fn"], 1)
        f1s.append(2 * p * r / max(p + r, 1e-9))

    report = {
        "dataset_size": len(rows),
        "cv_folds": folds,
        "accuracy": round(correct / len(rows), 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 3),
        "p95_latency_ms": round(sorted(latencies_ms)[int(0.95 * len(latencies_ms))], 3),
        "cost_reduction_vs_all_frontier_pct": round((1.0 - router_cost / always_frontier_cost) * 100.0, 2),
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_benchmark()
