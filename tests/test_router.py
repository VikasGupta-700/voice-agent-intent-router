"""Tests for Voice Agent Intent & Cost Router."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from router.api import app  # noqa: E402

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
