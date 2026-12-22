"""Demo + evaluation on 36 labelled queries.
Models are SIMULATED (see triage_router/router.py); routing is real.
Run: python3 demo.py
"""
import json
from pathlib import Path

from triage_router import TriageRouter, evaluate

HERE = Path(__file__).parent
dataset = json.loads((HERE / "data/labelled_queries.json").read_text())


def main() -> None:
    router = TriageRouter()
    print("sample routing decisions:")
    for q in ["What is the capital of France?",
              "Explain why this agent loops and design a step-by-step fix"]:
        d = router.route(q)
        print(f"  difficulty={d.difficulty:.3f} route={d.final_route} "
              f"escalated={d.escalated} | {q}")

    r = evaluate(dataset, threshold=0.35)
    print(f"\nevaluation on {r['n']} labelled queries "
          f"({sum(i['label']=='easy' for i in dataset)} easy / "
          f"{sum(i['label']=='hard' for i in dataset)} hard):")
    print(f"  routing accuracy: {r['routing_accuracy']:.3f}")
    print(f"  final routes: fast={r['fast_final']} "
          f"reasoning={r['reasoning_final']} escalations={r['escalations']}")
    print(f"  simulated cost: ${r['total_cost_usd']} vs "
          f"${r['always_reasoning_cost_usd']} always-reasoning "
          f"({r['cost_saved_pct']}% saved)")
    print(f"  simulated avg latency: {r['avg_latency_ms']}ms vs "
          f"{r['always_reasoning_latency_ms']}ms "
          f"({r['latency_saved_pct']}% saved)")
    print(f"  simulated expected accuracy: {r['expected_accuracy_simulated']} "
          f"vs {r['always_reasoning_accuracy_simulated']} always-reasoning")

    print("\nthreshold sweep (accuracy is simulated; cost/latency simulated):")
    print("  thresh  route_acc  cost_saved%  latency_saved%  exp_acc  escalations")
    for t in [0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
        s = evaluate(dataset, threshold=t)
        print(f"  {t:.2f}    {s['routing_accuracy']:.3f}      "
              f"{s['cost_saved_pct']:>6}       {s['latency_saved_pct']:>6}        "
              f"{s['expected_accuracy_simulated']:.4f}   {s['escalations']}")


if __name__ == "__main__":
    main()
