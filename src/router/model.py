"""Low-latency TF-IDF + Softmax multi-class intent & model tier router (pure NumPy)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> List[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


@dataclass
class RouteDecision:
    intent: str
    target_tier: str
    confidence: float
    escalated_by_fallback: bool
    estimated_cost_usd_per_1k: float


TIER_MAPPING: Dict[str, tuple[str, float]] = {
    "faq_deterministic": ("tier0_deterministic_ivr", 0.05),
    "crm_lookup": ("tier1_slm_tool_call", 0.45),
    "rag_policy_qa": ("tier1_slm_rag", 0.80),
    "complex_dispute": ("tier2_frontier_llm", 4.50),
    "human_escalation": ("tier3_live_agent_handoff", 0.00),
}


class VoiceIntentRouter:
    """Sub-15ms multinomial logistic regression router with confidence-threshold fallback."""

    def __init__(self, confidence_threshold: float = 0.55) -> None:
        self.confidence_threshold = confidence_threshold
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.classes: List[str] = []
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None

    def _vectorize(self, texts: Sequence[str], fit: bool = False) -> np.ndarray:
        tokenized = [_tokenize(t) for t in texts]
        if fit:
            df: Counter[str] = Counter()
            for toks in tokenized:
                df.update(set(toks))
            self.vocab = {tok: idx for idx, tok in enumerate(df.keys())}
            n_docs = len(texts)
            self.idf = np.array(
                [math.log((1 + n_docs) / (1 + df[tok])) + 1.0 for tok in self.vocab],
                dtype=np.float64,
            )

        assert self.idf is not None
        mat = np.zeros((len(texts), len(self.vocab)), dtype=np.float64)
        for i, toks in enumerate(tokenized):
            counts = Counter(toks)
            total = max(len(toks), 1)
            for tok, cnt in counts.items():
                col = self.vocab.get(tok)
                if col is not None:
                    mat[i, col] = (cnt / total) * self.idf[col]
            norm = np.linalg.norm(mat[i])
            if norm > 0:
                mat[i] /= norm
        return mat

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def fit(self, texts: Sequence[str], labels: Sequence[str], lr: float = 1.2, epochs: int = 450, l2: float = 1e-4) -> None:
        self.classes = sorted(set(labels))
        cls_to_idx = {c: i for i, c in enumerate(self.classes)}
        X = self._vectorize(texts, fit=True)
        Y = np.zeros((len(texts), len(self.classes)), dtype=np.float64)
        for i, lbl in enumerate(labels):
            Y[i, cls_to_idx[lbl]] = 1.0

        self.W = np.zeros((X.shape[1], len(self.classes)), dtype=np.float64)
        self.b = np.zeros(len(self.classes), dtype=np.float64)
        n = float(len(texts))

        for _ in range(epochs):
            probs = self._softmax(X @ self.W + self.b)
            err = probs - Y
            self.W -= lr * ((X.T @ err) / n + l2 * self.W)
            self.b -= lr * np.mean(err, axis=0)

    def route(self, utterance: str) -> RouteDecision:
        assert self.W is not None and self.b is not None
        X = self._vectorize([utterance], fit=False)
        probs = self._softmax(X @ self.W + self.b)[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        intent = self.classes[idx]

        escalated = False
        if conf < self.confidence_threshold:
            intent = "complex_dispute"
            escalated = True

        tier, cost = TIER_MAPPING[intent]
        return RouteDecision(
            intent=intent,
            target_tier=tier,
            confidence=round(conf, 4),
            escalated_by_fallback=escalated,
            estimated_cost_usd_per_1k=cost,
        )

    def save(self, directory: Path) -> None:
        """Persist trained router weights, vocabulary, and config to disk."""
        assert self.W is not None and self.b is not None and self.idf is not None
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(str(directory / "weights.npz"), W=self.W, b=self.b, idf=self.idf)
        (directory / "metadata.json").write_text(
            json.dumps(
                {
                    "confidence_threshold": self.confidence_threshold,
                    "classes": self.classes,
                    "vocab": self.vocab,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> VoiceIntentRouter:
        """Load a serialized VoiceIntentRouter from disk."""
        meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        arrays = np.load(str(directory / "weights.npz"))
        router = cls(confidence_threshold=float(meta["confidence_threshold"]))
        router.classes = list(meta["classes"])
        router.vocab = {str(k): int(v) for k, v in meta["vocab"].items()}
        router.W = arrays["W"]
        router.b = arrays["b"]
        router.idf = arrays["idf"]
        return router
