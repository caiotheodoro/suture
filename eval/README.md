# Policyforge eval harness

Deterministic golden harness. Core metrics are oracle-scored
(`forge/src/policyforge_forge/score.py`) — no LLM judges for verdicts.
`forge/tests/` (make validate) covers oracle, generator, scoring,
contamination. Residual prose may use a pairwise judge per CONTRACTS §7.
