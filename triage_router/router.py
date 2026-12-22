"""Triage router: fast model vs reasoning model (stdlib only).

IMPORTANT: both models are SIMULATED. Their cost / latency / accuracy
profiles below are assumptions for measuring the routing trade-off,
not measurements of any real model. No API keys, no network calls.

The router scores query difficulty from surface features (length,
reasoning keywords, entities/numbers, ambiguity markers). Easy queries
go to the fast simulated model; hard queries go to the reasoning
simulated model. If the fast model's simulated confidence is low, the
query escalates to the reasoning model (paying both costs).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# --- SIMULATED model profiles (assumptions, not real measurements) ---
FAST = {"name": "fast (simulated)", "cost_usd": 0.001, "latency_ms": 200,
        "accuracy_easy": 0.95, "accuracy_hard": 0.55}
REASONING = {"name": "reasoning (simulated)", "cost_usd": 0.020,
             "latency_ms": 2500, "accuracy_easy": 0.97,
             "accuracy_hard": 0.92}

REASONING_KEYWORDS = {
    "prove", "derive", "calculate", "compare", "contrast", "why",
    "explain", "design", "debug", "optimize", "optimise", "plan",
    "analyze", "analyse", "evaluate", "trade-off", "tradeoff",
    "step-by-step", "multi-step", "root cause", "strategy", "forecast",
    "diagnose", "refactor", "architect", "estimate", "justify",
}
AMBIGUITY_MARKERS = {"something", "somehow", "stuff", "thing", "maybe",
                     "whatever", "someone", "it", "that", "this"}


@dataclass
class Features:
    n_words: int
    reasoning_hits: int
    entities: int        # capitalised words + numbers
    ambiguity_hits: int
    questions: int


def extract_features(query: str) -> Features:
    words = re.findall(r"[A-Za-z0-9'-]+", query)
    lower = query.lower()
    reasoning = sum(1 for kw in REASONING_KEYWORDS if kw in lower)
    entities = sum(1 for w in words[1:] if w[:1].isupper())
    entities += len(re.findall(r"\d+(?:\.\d+)?", query))
    ambiguity = sum(1 for w in words if w.lower() in AMBIGUITY_MARKERS)
    return Features(len(words), reasoning, entities, ambiguity,
                    query.count("?"))


def difficulty_score(query: str) -> float:
    """0 (trivial) .. ~1 (hard). Transparent weighted features."""
    f = extract_features(query)
    score = 0.0
    score += min(f.n_words, 40) / 40 * 0.25
    score += min(f.reasoning_hits, 3) / 3 * 0.45
    score += min(f.entities, 5) / 5 * 0.15
    score += min(f.ambiguity_hits, 3) / 3 * 0.10
    score += min(f.questions, 2) / 2 * 0.05
    return round(min(score, 1.0), 4)


@dataclass
class RouteDecision:
    query: str
    difficulty: float
    initial_route: str          # "fast" | "reasoning"
    final_route: str            # after possible escalation
    escalated: bool
    fast_confidence: float | None
    cost_usd: float
    latency_ms: float


class TriageRouter:
    def __init__(self, threshold: float = 0.35,
                 escalation_confidence: float = 0.80):
        self.threshold = threshold
        self.escalation_confidence = escalation_confidence

    @staticmethod
    def simulated_fast_confidence(difficulty: float) -> float:
        """SIMULATED: confidence falls as difficulty rises."""
        return round(max(0.05, 0.98 - 0.75 * difficulty), 4)

    def route(self, query: str) -> RouteDecision:
        d = difficulty_score(query)
        if d >= self.threshold:
            return RouteDecision(query, d, "reasoning", "reasoning", False,
                                 None, REASONING["cost_usd"],
                                 REASONING["latency_ms"])
        conf = self.simulated_fast_confidence(d)
        if conf < self.escalation_confidence:
            return RouteDecision(
                query, d, "fast", "reasoning", True, conf,
                FAST["cost_usd"] + REASONING["cost_usd"],
                FAST["latency_ms"] + REASONING["latency_ms"])
        return RouteDecision(query, d, "fast", "fast", False, conf,
                             FAST["cost_usd"], FAST["latency_ms"])


def expected_accuracy(decision: RouteDecision, true_label: str) -> float:
    """Expected accuracy under the SIMULATED profiles for the final model."""
    profile = FAST if decision.final_route == "fast" else REASONING
    return profile["accuracy_easy" if true_label == "easy" else "accuracy_hard"]


def evaluate(dataset: list[dict], threshold: float = 0.35) -> dict:
    """dataset: [{query, label: 'easy'|'hard'}, ...]"""
    router = TriageRouter(threshold=threshold)
    decisions = [router.route(item["query"]) for item in dataset]
    n = len(dataset)
    routing_correct = sum(
        (dec.initial_route == "fast") == (item["label"] == "easy")
        for dec, item in zip(decisions, dataset))
    cost = sum(d.cost_usd for d in decisions)
    latency = sum(d.latency_ms for d in decisions)
    base_cost = n * REASONING["cost_usd"]
    base_latency = n * REASONING["latency_ms"]
    acc = sum(expected_accuracy(d, item["label"])
              for d, item in zip(decisions, dataset)) / n
    base_acc = sum(REASONING["accuracy_easy" if i["label"] == "easy"
                             else "accuracy_hard"] for i in dataset) / n
    return {
        "n": n,
        "threshold": threshold,
        "routing_accuracy": routing_correct / n,
        "escalations": sum(d.escalated for d in decisions),
        "fast_final": sum(d.final_route == "fast" for d in decisions),
        "reasoning_final": sum(d.final_route == "reasoning" for d in decisions),
        "total_cost_usd": round(cost, 4),
        "always_reasoning_cost_usd": round(base_cost, 4),
        "cost_saved_pct": round(100 * (1 - cost / base_cost), 1),
        "avg_latency_ms": round(latency / n, 1),
        "always_reasoning_latency_ms": base_latency / n,
        "latency_saved_pct": round(100 * (1 - latency / base_latency), 1),
        "expected_accuracy_simulated": round(acc, 4),
        "always_reasoning_accuracy_simulated": round(base_acc, 4),
        "decisions": decisions,
    }
