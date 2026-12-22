"""Tests for Voice Agent Intent & Cost Router."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from router.api import app, router_model  # noqa: E402
from router.model import VoiceIntentRouter  # noqa: E402

client = TestClient(app)


def test_health() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_routes_faq_to_tier0() -> None:
    r = client.post("/v1/route", json={"call_id": "call-101", "transcript_turn": "What are your customer support hours?"})
    assert r.status_code == 200
    assert r.json()["intent"] == "faq_deterministic"
    assert r.json()["target_tier"] == "tier0_deterministic_ivr"


def test_routes_escalation_to_live_agent() -> None:
    r = client.post("/v1/route", json={"call_id": "call-102", "transcript_turn": "Connect me to a human supervisor right now"})
    assert r.status_code == 200
    assert r.json()["intent"] == "human_escalation"
    assert r.json()["target_tier"] == "tier3_live_agent_handoff"


def test_low_confidence_fallback_escalates_to_tier2() -> None:
    r = client.post("/v1/route", json={"call_id": "call-103", "transcript_turn": "xyzzy qwerty"})
    assert r.status_code == 200
    body = r.json()
    assert body["escalated_by_fallback"] is True
    assert body["target_tier"] == "tier2_frontier_llm"
    assert body["latency_ms"] >= 0.0


def test_batch_route_endpoint() -> None:
    r = client.post(
        "/v1/route/batch",
        json={
            "turns": [
                {"call_id": "c-1", "transcript_turn": "Reset my IVR PIN code"},
                {"call_id": "c-2", "transcript_turn": "Check status of my open ticket"},
            ]
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert len(body["results"]) == 2
    assert body["results"][0]["intent"] == "faq_deterministic"
    assert body["results"][1]["intent"] == "crm_lookup"


def test_router_save_and_load_roundtrip(tmp_path: Path) -> None:
    model_dir = tmp_path / "saved_router"
    router_model.save(model_dir)
    loaded = VoiceIntentRouter.load(model_dir)
    dec_orig = router_model.route("Connect me to a human supervisor right now")
    dec_loaded = loaded.route("Connect me to a human supervisor right now")
    assert dec_loaded.intent == dec_orig.intent
    assert dec_loaded.confidence == dec_orig.confidence
