# Triage Router: Fast vs Reasoning Model

A personal, synthetic-data project: route each query to a fast/cheap model
or a slow/strong reasoning model based on estimated difficulty, and measure
the cost/latency/accuracy trade-off. Pure Python stdlib, no API keys.

> **The models are SIMULATED.** Their cost, latency and accuracy profiles
> (fast: $0.001, 200ms, 0.95 easy / 0.55 hard accuracy; reasoning: $0.020,
> 2500ms, 0.97 / 0.92) are stated assumptions in
> `triage_router/router.py`, not measurements of any real model. The
> routing logic and its evaluation on labelled queries are real.

## How it works

- **Difficulty score (0-1)** from transparent surface features: query
  length (0.25), reasoning keywords like *prove / design / compare /
  step-by-step* (0.45), entities/numbers (0.15), ambiguity markers (0.10),
  question count (0.05).
- Difficulty >= threshold (default 0.35) -> reasoning model; otherwise the
  fast model.
- **Escalation:** if the fast model's simulated confidence
  (`0.98 - 0.75 * difficulty`) falls below 0.80, the query escalates to the
  reasoning model and pays both costs.

## Run

```bash
python3 demo.py                          # evaluation + threshold sweep
python3 -m unittest discover -s tests -v # 7 tests
```

## Measured results (36 hand-labelled queries: 18 easy / 18 hard)

At the default threshold 0.35:

- **Routing accuracy: 0.972 (35/36)** — the one miss is honest and
  instructive: the short hard query "Prove sqrt(2) is irrational"
  (difficulty 0.211) was routed fast and did not escalate.
- Final routes: 18 fast / 18 reasoning, with **1 escalation** (a borderline
  easy comparison query whose fast-model confidence was 0.753).
- **Simulated cost: $0.379 vs $0.72 always-reasoning (47.4% saved).**
- **Simulated avg latency: 1355.6ms vs 2500ms (45.8% saved).**
- **Simulated expected accuracy: 0.9253 vs 0.945 always-reasoning** — the
  accuracy cost of routing, driven mostly by the one misrouted hard query.

Threshold sweep (from `demo.py`): routing accuracy peaks at thresholds
0.35-0.40 (0.972); at 0.50 it drops to 0.861 with 5 escalations, while
0.20 routes more to reasoning and recovers simulated accuracy to 0.9361
at higher cost (42.2% saved). Tests: **7 passing**.

## Limitations

- Synthetic labelled set (36 queries, hand-labelled by the author);
  personal project, **not production**.
- Simulated model profiles — real savings/accuracy depend entirely on the
  real models, prices and query mix; re-measure before trusting any number.
- Difficulty is surface features only: short-but-hard queries (the proof
  above) fool it, and there is no learned classifier, per-user adaptation,
  or semantic understanding.

## License

MIT — see `LICENSE`.
