import json
import unittest
from pathlib import Path

from triage_router import TriageRouter, difficulty_score, evaluate

HERE = Path(__file__).parent.parent
DATASET = json.loads((HERE / "data/labelled_queries.json").read_text())


class TestDifficulty(unittest.TestCase):
    def test_easy_scores_below_hard(self):
        easy = difficulty_score("What is the capital of France?")
        hard = difficulty_score(
            "Explain why gradient descent gets stuck, compare strategies "
            "step-by-step and justify the trade-offs")
        self.assertLess(easy, hard)

    def test_score_in_range(self):
        for item in DATASET:
            self.assertTrue(0.0 <= difficulty_score(item["query"]) <= 1.0)


class TestRouting(unittest.TestCase):
    def test_easy_goes_fast_hard_goes_reasoning(self):
        r = TriageRouter()
        self.assertEqual(r.route("What is 12 plus 7?").final_route, "fast")
        self.assertEqual(
            r.route("Design a migration plan, compare trade-offs and "
                    "justify each step-by-step decision").final_route,
            "reasoning")

    def test_low_confidence_escalates_and_pays_both(self):
        # Threshold so high the query starts fast, confidence floor so
        # high it must escalate.
        r = TriageRouter(threshold=0.99, escalation_confidence=0.99)
        d = r.route("Explain something complicated")
        self.assertTrue(d.escalated)
        self.assertEqual(d.final_route, "reasoning")
        self.assertAlmostEqual(d.cost_usd, 0.021)

    def test_dataset_size_and_balance(self):
        self.assertGreaterEqual(len(DATASET), 30)
        labels = [i["label"] for i in DATASET]
        self.assertEqual(labels.count("easy"), labels.count("hard"))


class TestEvaluation(unittest.TestCase):
    def test_router_beats_chance_and_saves_cost(self):
        r = evaluate(DATASET, threshold=0.35)
        self.assertGreater(r["routing_accuracy"], 0.8)
        self.assertGreater(r["cost_saved_pct"], 0)
        self.assertGreater(r["latency_saved_pct"], 0)
        # Accuracy trade-off is small under simulated profiles.
        self.assertGreater(r["expected_accuracy_simulated"], 0.90)

    def test_lower_threshold_routes_more_to_reasoning(self):
        low = evaluate(DATASET, threshold=0.20)
        high = evaluate(DATASET, threshold=0.50)
        self.assertGreaterEqual(low["reasoning_final"], high["reasoning_final"])


if __name__ == "__main__":
    unittest.main()
