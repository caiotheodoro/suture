"""Policyforge forge tests: oracle, generator gate, scoring, contamination."""

import random

from policyforge_forge import contamination, generate
from policyforge_forge.schema import DiscrepancyType, Verdict, Discrepancy, Severity
from policyforge_forge.score import score_predictions, summarize
from policyforge_forge.verify import oracle_gate, verify


def test_pass_pair_fires_nothing():
    rng = random.Random(1)
    t = generate.task(rng, seed=7, n_discrepancies=0)
    assert t.expected.verdict == "PASS"
    assert oracle_gate(t.binder, t.policy, set())


def test_every_discrepancy_type_reachable():
    rng = random.Random(42)
    seen = set()
    for _ in range(600):
        t = generate.task(rng, seed=42, n_discrepancies=1)
        got = {d.type for d in t.expected.discrepancies}
        seen |= got
        assert oracle_gate(t.binder, t.policy, got)
    for dt in DiscrepancyType:
        assert dt in seen, dt


def test_scoring():
    d = Discrepancy(type=DiscrepancyType.COVERAGE_MISSING, severity=Severity.HIGH,
                    field="COVERAGE.property", underwriting_value="x",
                    policy_value="y", citation="", correction="")
    exp = Verdict(verdict="FLAG", discrepancies=[d])
    pred_ok = Verdict(verdict="FLAG", discrepancies=[d])
    pred_miss = Verdict(verdict="PASS", discrepancies=[])
    r = summarize([score_predictions(exp, pred_ok), score_predictions(exp, pred_miss)])
    assert r["severity_weighted_recall"] == 0.5


def test_deterministic_same_seed():
    rng1, rng2 = random.Random(123), random.Random(123)
    t1 = generate.task(rng1, seed=7, n_discrepancies=2)
    t2 = generate.task(rng2, seed=7, n_discrepancies=2)
    assert t1.signature == t2.signature
    assert verify(t1.binder, t1.policy) == verify(t2.binder, t2.policy)


def test_contamination_roc():
    rng = random.Random(11)
    train = [generate.task(rng, seed=7, n_discrepancies=1) for _ in range(20)]
    ev = [generate.task(rng, seed=8, n_discrepancies=1) for _ in range(20)]
    index = contamination.build_train_index(train)
    assert contamination.probe(index, ev)["n_leaked"] == 0
    leaked_index = dict(index)
    leaked_index[ev[0].signature] = "LEAK"
    assert contamination.probe(leaked_index, ev)["n_leaked"] == 1