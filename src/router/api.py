"""FastAPI service for real-time Voice/CPaaS intent & LLM tier routing."""

from __future__ import annotations

import time
from typing import List

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .model import VoiceIntentRouter

app = FastAPI(
    title="Voice Agent Intent & Cost Router",
    version="1.0.0",
    description="Sub-15ms intent router for Voice/CPaaS AI agents across deterministic IVR, SLM, and Frontier LLM tiers.",
)

_SEED_DATA = [
    ("What are your customer support hours?", "faq_deterministic"),
    ("Where is my nearest branch office?", "faq_deterministic"),
    ("Reset my IVR PIN code", "faq_deterministic"),
    ("Check status of my open ticket", "crm_lookup"),
    ("Update my callback phone number in CRM", "crm_lookup"),
    ("Look up my latest invoice amount", "crm_lookup"),
    ("Does my policy cover international travel hospitalization?", "rag_policy_qa"),
    ("Explain the deductible terms for commercial auto claims", "rag_policy_qa"),
    ("What documents are required for KYC verification?", "rag_policy_qa"),
    ("My claim was denied twice despite submitting hospital bills and I need a formal appeal review", "complex_dispute"),
    ("Analyze why our SIP trunk failover triggered SLA penalties across three regions", "complex_dispute"),
    ("Compare multi-year enterprise renewal terms and compliance clauses", "complex_dispute"),
    ("Connect me to a human supervisor right now", "human_escalation"),
    ("I want to speak with a live representative immediately", "human_escalation"),
    ("Transfer my call to a senior billing specialist", "human_escalation"),
]

router_model = VoiceIntentRouter(confidence_threshold=0.45)
router_model.fit([t for t, _ in _SEED_DATA], [y for _, y in _SEED_DATA])


class RouteRequest(BaseModel):
    call_id: str = Field(..., min_length=1)
    transcript_turn: str = Field(..., min_length=1)


class RouteResponse(BaseModel):
    call_id: str
    intent: str
    target_tier: str
    confidence: float
    escalated_by_fallback: bool
    estimated_cost_usd_per_1k: float
    latency_ms: float


class BatchRouteRequest(BaseModel):
    turns: List[RouteRequest] = Field(..., min_length=1, max_length=100)


class BatchRouteResponse(BaseModel):
    results: List[RouteResponse]
    total_latency_ms: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "classes": router_model.classes}


@app.post("/v1/route", response_model=RouteResponse)
def route_turn(req: RouteRequest) -> RouteResponse:
    t0 = time.perf_counter()
    dec = router_model.route(req.transcript_turn)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return RouteResponse(
        call_id=req.call_id,
        intent=dec.intent,
        target_tier=dec.target_tier,
        confidence=dec.confidence,
        escalated_by_fallback=dec.escalated_by_fallback,
        estimated_cost_usd_per_1k=dec.estimated_cost_usd_per_1k,
        latency_ms=latency_ms,
    )


@app.post("/v1/route/batch", response_model=BatchRouteResponse)
def route_batch(req: BatchRouteRequest) -> BatchRouteResponse:
    t0 = time.perf_counter()
    results = [route_turn(turn) for turn in req.turns]
    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return BatchRouteResponse(results=results, total_latency_ms=total_ms)
