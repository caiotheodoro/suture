"""P1 forge tests: addresses, ISO catalog, difficulty, scoring, CLI."""

from __future__ import annotations

import json
import random
from pathlib import Path

from suture_forge import generate
from suture_forge.schema import (
    Binder,
    Coverage,
    Discrepancy,
    DiscrepancyType,
    Severity,
    Task,
    Verdict,
)
from suture_forge.score import (
    class_precision,
    class_recall,
    per_class_report,
    score_predictions,
    summarize,
)
from suture_forge.verify import verify


def _disc(typ=DiscrepancyType.COVERAGE_MISSING, sev=Severity.HIGH,
          citation="Declarations / Coverage Schedule"):
    return Discrepancy(
        type=typ, severity=sev, field="COVERAGE.property",
        underwriting_value="x", policy_value="y",
        citation=citation, correction="c",
    )


def _old_task_json() -> str:
    binder = {
        "named_insured": "Acme",
        "additional_insureds": [],
        "effective_date": "2026-09-01",
        "expiration_date": "2027-09-01",
        "coverages": {},
        "forms": [],
        "premium": 1000,
    }
    return json.dumps({
        "task_id": "pol-old-1",
        "seed": 1,
        "binder": binder,
        "policy": binder,
        "image_binder_sha256": "a" * 64,
        "image_policy_sha256": "b" * 64,
        "expected": {"verdict": "PASS", "discrepancies": []},
        "signature": "s" * 64,
    })


def test_old_jsonl_loads_new_fields_with_defaults():
    t = Task.model_validate_json(_old_task_json())
    assert t.difficulty == 0.5
    assert t.binder.mailing_address == ""
    assert t.binder.risk_address == ""
    assert t.policy.mailing_address == ""
    assert t.policy.risk_address == ""


def test_generator_copies_addresses_and_persists_difficulty():
    rng = random.Random(2)
    t = generate.task(rng, seed=2, n_discrepancies=0, difficulty=0.42)
    assert t.difficulty == 0.42
    assert t.binder.mailing_address
    assert t.binder.risk_address
    assert t.policy.mailing_address == t.binder.mailing_address
    assert t.policy.risk_address == t.binder.risk_address


def test_address_mismatch_is_not_a_discrepancy():
    rng = random.Random(1)
    t = generate.task(rng, seed=1, n_discrepancies=0)
    t.policy.mailing_address = "999 Nowhere Ave, Other City, NY 10001"
    t.policy.risk_address = "1 Different Rd, Elsewhere, TX 75001"
    v = verify(t.binder, t.policy)
    assert v.verdict == "PASS"
    assert v.discrepancies == []


def test_render_doc_difficulty_arg_defaults():
    rng = random.Random(1)
    t = generate.task(rng, seed=1, n_discrepancies=0, difficulty=0.5)
    a = generate.render_doc(t.binder, "BINDER")
    b = generate.render_doc(t.binder, "BINDER", 0.5)
    assert a == b
    assert a[:8] == b"\x89PNG\r\n\x1a\n"


def test_forms_are_public_iso_ids():
    dropped = {"CP 00 01", "GL 04 02", "EB 00 01"}
    assert dropped.isdisjoint(set(generate.FORMS))
    required = {"CP 00 10", "CP 10 30", "IL 00 17", "CG 00 01", "CA 00 01"}
    assert required <= set(generate.FORMS)


def test_form_added_uses_real_iso_id():
    rng = random.Random(3)
    seen_added = set()
    for _ in range(80):
        b, p, inj = generate.generate_pair(rng, [DiscrepancyType.FORM_ADDED], 0.3)
        if inj == {DiscrepancyType.FORM_ADDED}:
            added = set(p.forms) - set(b.forms)
            assert added
            assert "GL 21 05" not in added
            seen_added |= added
    assert seen_added


def test_iso_catalog_doc_exists():
    path = Path(__file__).resolve().parents[2] / "docs/corpus/iso-aais-acord.md"
    text = path.read_text()
    for form in ("CP 00 10", "CP 10 30", "IL 00 17", "CG 00 01", "CA 00 01"):
        assert form in text
    assert "CP 00 01" in text
    assert "GL 04 02" in text
    assert "EB 00 01" in text


def test_same_seed_difficulty_changes_png_or_limits():
    rng_lo, rng_hi = random.Random(42), random.Random(42)
    b_lo, p_lo, _ = generate.generate_pair(
        rng_lo, [DiscrepancyType.LIMIT_LOWER], 0.1)
    b_hi, p_hi, _ = generate.generate_pair(
        rng_hi, [DiscrepancyType.LIMIT_LOWER], 0.9)
    common = (set(b_lo.coverages) & set(p_lo.coverages)
              & set(b_hi.coverages) & set(p_hi.coverages))
    assert common
    cov = next(iter(common))
    assert p_lo.coverages[cov].limit != p_hi.coverages[cov].limit
    img_lo = generate.render_doc(b_lo, "BINDER", 0.1, "pol-same")
    img_hi = generate.render_doc(b_lo, "BINDER", 0.9, "pol-same")
    assert img_lo != img_hi


def test_easy_limit_delta_is_large_hard_is_near_miss():
    rng = random.Random(21)
    saw_easy = saw_hard = False
    for _ in range(60):
        t_easy = generate.task(rng, seed=21, n_discrepancies=1, difficulty=0.2)
        t_hard = generate.task(rng, seed=21, n_discrepancies=1, difficulty=0.9)
        for t, easy in ((t_easy, True), (t_hard, False)):
            for d in t.expected.discrepancies:
                if d.type in (DiscrepancyType.LIMIT_LOWER, DiscrepancyType.LIMIT_HIGHER):
                    uw, pol = float(d.underwriting_value), float(d.policy_value)
                    rel = abs(pol - uw) / uw
                    if easy:
                        assert rel > 0.15
                        saw_easy = True
                    else:
                        assert 0.03 < rel < 0.08
                        saw_hard = True
    assert saw_easy and saw_hard


def test_low_difficulty_skips_ocr_high_changes_pixels():
    binder = Binder(
        named_insured="Acme", effective_date="2026-09-01",
        expiration_date="2027-09-01", premium=1000,
        mailing_address="1 Main St", risk_address="1 Main St",
        coverages={"property": Coverage(limit=250000, deductible=1000)},
        forms=["CP 00 10"],
    )
    a = generate.render_doc(binder, "BINDER", 0.0, "tid-ocr")
    b = generate.render_doc(binder, "BINDER", 0.1, "tid-ocr")
    c = generate.render_doc(binder, "BINDER", 0.9, "tid-ocr")
    assert a == b
    assert a != c
    d = generate.render_doc(binder, "BINDER", 0.9, "tid-ocr")
    assert c == d


def test_decoys_rephrase_png_only():
    binder = Binder(
        named_insured="Acme", effective_date="2026-09-01",
        expiration_date="2027-09-01", premium=1000,
        coverages={
            "general_liability": Coverage(limit=1_000_000, deductible=0),
            "property": Coverage(limit=250_000, deductible=1000),
            "auto": Coverage(limit=500_000, deductible=500),
        },
        forms=["CG 00 01"],
    )
    easy = generate._doc_lines(binder, "BINDER", 0.0, "tid-decoy")
    hard = generate._doc_lines(binder, "BINDER", 0.9, "tid-decoy")
    easy_txt, hard_txt = "\n".join(easy), "\n".join(hard)
    assert "general_liability" in easy_txt
    assert "general_liability" in binder.coverages
    assert "CGL" in hard_txt or "BPP" in hard_txt or "business auto" in hard_txt
    assert "CGL" not in easy_txt


def test_unparseable_flag_keeps_expected_weight():
    exp = Verdict(verdict="FLAG", discrepancies=[_disc()])
    row = score_predictions(exp, None)
    assert row["total"] == 1.0
    assert row["caught"] == 0.0
    assert row["parsed"] == 0.0
    assert row["high_total"] == 1.0
    s = summarize([score_predictions(exp, Verdict(verdict="FLAG", discrepancies=[_disc()])),
                   row])
    assert abs(s["severity_weighted_recall"] - 0.5) < 1e-9


def test_caught_type_match_high_classes_need_severity():
    exp_med = Verdict(verdict="FLAG", discrepancies=[
        _disc(DiscrepancyType.LIMIT_LOWER, Severity.MEDIUM)])
    pred_wrong_sev = Verdict(verdict="FLAG", discrepancies=[
        _disc(DiscrepancyType.LIMIT_LOWER, Severity.LOW)])
    assert score_predictions(exp_med, pred_wrong_sev)["caught"] == 0.6
    exp_high = Verdict(verdict="FLAG", discrepancies=[_disc()])
    pred_high_wrong = Verdict(verdict="FLAG", discrepancies=[
        _disc(sev=Severity.LOW)])
    assert score_predictions(exp_high, pred_high_wrong)["caught"] == 0.0


def test_precision_is_caught_over_emitted():
    exp = Verdict(verdict="FLAG", discrepancies=[_disc()])
    noisy = Verdict(verdict="FLAG", discrepancies=[
        _disc(), _disc(DiscrepancyType.FORM_ADDED, Severity.LOW)])
    row = score_predictions(exp, noisy)
    assert row["emitted"] == 2.0
    assert row["fp"] == 1.0
    assert row["precision"] == 0.5
    s = summarize([row])
    assert s["precision"] == 0.5


def test_high_recall_and_citation_exact_match():
    exp = Verdict(verdict="FLAG", discrepancies=[
        _disc(),
        _disc(DiscrepancyType.LIMIT_LOWER, Severity.MEDIUM, citation="Dec p.1"),
    ])
    pred = Verdict(verdict="FLAG", discrepancies=[
        _disc(citation="WRONG"),
        _disc(DiscrepancyType.PREMIUM_MISMATCH, Severity.MEDIUM),
    ])
    row = score_predictions(exp, pred)
    assert row["high_caught"] == 1.0
    assert row["high_total"] == 1.0
    assert row["citation_hits"] == 0.0
    assert row["citation_total"] == 1.0
    s = summarize([row])
    assert s["high_recall"] == 1.0
    assert s["citation_exact_match"] == 0.0
    pred_ok = Verdict(verdict="FLAG", discrepancies=[_disc()])
    row_ok = score_predictions(
        Verdict(verdict="FLAG", discrepancies=[_disc()]), pred_ok)
    assert row_ok["citation_hits"] == 1.0
    assert summarize([row_ok])["citation_exact_match"] == 1.0


def test_split_bin_key_uses_difficulty_decile():
    rng = random.Random(1)
    t = generate.task(rng, seed=1, n_discrepancies=2, difficulty=0.15)
    from suture_forge.cli import _bin_key
    decile, _cls = _bin_key(t)
    assert decile == 1
    assert decile != min(9, len(t.expected.discrepancies))


def test_benchmark_refuses_train_overlap(tmp_path):
    from click.testing import CliRunner
    from suture_forge.cli import cli

    runner = CliRunner()
    train = str(tmp_path / "train.jsonl")
    bench = str(tmp_path / "bench.jsonl")
    res = runner.invoke(cli, ["pilot", "--seed", "777", "--n", "12", "--out", train])
    assert res.exit_code == 0, res.output
    res = runner.invoke(cli, ["benchmark", "--seed", "777", "--n", "12",
                              "--out", bench, "--train", train])
    assert res.exit_code != 0
    assert "overlap" in res.output.lower() or res.exit_code == 1


def test_benchmark_writes_when_train_missing(tmp_path):
    from click.testing import CliRunner
    from suture_forge.cli import cli, _load

    runner = CliRunner()
    out = str(tmp_path / "bench.jsonl")
    res = runner.invoke(cli, ["benchmark", "--seed", "777", "--n", "8",
                              "--out", out, "--train", str(tmp_path / "missing.jsonl")])
    assert res.exit_code == 0, res.output
    tasks = _load(out)
    assert len(tasks) == 8
    assert all(t.difficulty >= 0.0 for t in tasks)


def test_split_keeps_singletons_in_train(tmp_path: Path):
    from suture_forge.cli import split
    from click.testing import CliRunner
    rng = random.Random(3)
    tasks = [generate.task(rng, seed=3, n_discrepancies=0, difficulty=0.11)
             for _ in range(4)]
    tasks += [generate.task(rng, seed=3, n_discrepancies=1, difficulty=0.91)]
    pilot = tmp_path / "pilot.jsonl"
    pilot.write_text("".join(t.model_dump_json() + "\n" for t in tasks))
    runner = CliRunner()
    result = runner.invoke(split, [
        "--pilot", str(pilot),
        "--out-train", str(tmp_path / "train.jsonl"),
        "--out-val", str(tmp_path / "val.jsonl"),
    ])
    assert result.exit_code == 0, result.output
    train_n = (tmp_path / "train.jsonl").read_text().count("\n")
    val_n = (tmp_path / "val.jsonl").read_text().count("\n")
    assert train_n >= val_n


def test_class_recall_and_precision_split_missing_vs_extra():
    gold = [
        Verdict(verdict="FLAG", discrepancies=[_disc(DiscrepancyType.LIMIT_LOWER)]),
        Verdict(verdict="FLAG", discrepancies=[_disc(DiscrepancyType.PREMIUM_MISMATCH)]),
        Verdict(verdict="PASS", discrepancies=[]),
    ]
    pred = [
        Verdict(verdict="FLAG", discrepancies=[_disc(DiscrepancyType.LIMIT_LOWER)]),
        Verdict(verdict="FLAG", discrepancies=[_disc(DiscrepancyType.FORM_ADDED)]),
        Verdict(verdict="FLAG", discrepancies=[_disc(DiscrepancyType.FORM_ADDED)]),
    ]
    assert class_recall(gold, pred, DiscrepancyType.LIMIT_LOWER) == 1.0
    assert class_recall(gold, pred, DiscrepancyType.PREMIUM_MISMATCH) == 0.0
    assert class_precision(gold, pred, DiscrepancyType.LIMIT_LOWER) == 1.0
    assert class_precision(gold, pred, DiscrepancyType.FORM_ADDED) == 0.0
    table = per_class_report(gold, pred)
    assert table["PREMIUM_MISMATCH"]["gold_n"] == 1
    assert table["PREMIUM_MISMATCH"]["recall"] == 0.0
    assert table["FORM_ADDED"]["fp"] == 2
    assert table["FORM_ADDED"]["pred_n"] == 2
    assert table["LIMIT_LOWER"]["fp"] == 0


def test_class_report_cli_joins_gold_and_eval(tmp_path: Path):
    from click.testing import CliRunner
    from suture_forge.cli import cli

    gold_t = generate.task(random.Random(9), seed=9, n_discrepancies=1)
    gold_path = tmp_path / "gold.jsonl"
    gold_path.write_text(gold_t.model_dump_json() + "\n")
    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text(json.dumps({
        "task_id": gold_t.task_id,
        "predicted": {
            "verdict": "FLAG",
            "discrepancies": [{
                "type": gold_t.expected.discrepancies[0].type.value,
                "severity": gold_t.expected.discrepancies[0].severity.value,
                "field": "",
                "underwriting_value": "",
                "policy_value": "",
                "citation": "",
                "correction": "",
            }],
        },
    }) + "\n")
    runner = CliRunner()
    res = runner.invoke(cli, ["class-report", "--gold", str(gold_path),
                              "--pred", str(eval_path)])
    assert res.exit_code == 0, res.output
    assert gold_t.expected.discrepancies[0].type.value in res.output


NUMERIC = (
    DiscrepancyType.LIMIT_LOWER,
    DiscrepancyType.LIMIT_HIGHER,
    DiscrepancyType.DEDUCTIBLE_HIGHER,
)


def test_coverage_limit_and_deductible_are_separate_lines():
    binder = Binder(
        named_insured="Acme", effective_date="2026-09-01",
        expiration_date="2027-09-01", premium=1000,
        coverages={"property": Coverage(limit=250000, deductible=1000)},
        forms=["CP 00 10"],
    )
    lines = generate._doc_lines(binder, "BINDER", 0.0, "tid-split")
    joined = " | ".join(lines)
    assert "limit 250000 / ded" not in joined
    assert "limit 250000 / deductible" not in joined
    limit_i = next(i for i, ln in enumerate(lines) if "limit 250000" in ln)
    ded_i = next(i for i, ln in enumerate(lines) if "deductible 1000" in ln)
    assert limit_i != ded_i


def test_limit_hard_tail_multiplier_stays_five_percent():
    assert generate._limit_mult(0.6, True) == 0.95
    assert generate._limit_mult(0.6, False) == 1.05
    assert generate._limit_mult(0.2, True) == 0.8


def test_choose_injections_boost_always_hits_numeric_when_frac_one():
    rng = random.Random(0)
    hits = 0
    for _ in range(40):
        inj = generate.choose_injections(rng, 1, boost_types=NUMERIC, boost_frac=1.0)
        assert len(inj) == 1
        if inj[0] in NUMERIC:
            hits += 1
    assert hits == 40
    empty = generate.choose_injections(rng, 0, boost_types=NUMERIC, boost_frac=1.0)
    assert empty == []


def test_pilot_boost_types_raises_numeric_share(tmp_path: Path):
    from click.testing import CliRunner
    from suture_forge.cli import cli, _load

    runner = CliRunner()
    out = tmp_path / "boost.jsonl"
    res = runner.invoke(cli, [
        "pilot", "--seed", "13", "--n", "80", "--out", str(out),
        "--boost-types", "LIMIT_LOWER,LIMIT_HIGHER,DEDUCTIBLE_HIGHER",
        "--boost-frac", "1.0",
    ])
    assert res.exit_code == 0, res.output
    tasks = _load(str(out))
    flag = [t for t in tasks if t.expected.verdict == "FLAG"]
    assert flag
    boosted = sum(1 for t in flag if any(d.type in NUMERIC for d in t.expected.discrepancies))
    assert boosted / len(flag) >= 0.85


def test_numeric_slice_counts_fn_by_difficulty():
    from suture_forge.score import numeric_error_slice, predicted_from_eval_row

    gold = generate.task(
        random.Random(4), seed=4, n_discrepancies=1, difficulty=0.9,
        boost_types=(DiscrepancyType.LIMIT_LOWER,), boost_frac=1.0)
    assert any(d.type == DiscrepancyType.LIMIT_LOWER for d in gold.expected.discrepancies)
    cls = DiscrepancyType.LIMIT_LOWER.value
    pred_row = {"task_id": gold.task_id, "predicted": {"verdict": "PASS", "discrepancies": []}}
    table = numeric_error_slice([gold], {gold.task_id: predicted_from_eval_row(pred_row)})
    assert cls in table
    assert table[cls]["fn"] == 1
    assert table[cls]["tp"] == 0
    assert 9 in table[cls]["fn_decile"] or (gold.difficulty >= 0.9 and table[cls]["fn"] == 1)


def test_numeric_slice_ded_lower_and_fp_gold_labels():
    from suture_forge.score import NUMERIC_SLICE_CLASSES, numeric_error_slice

    assert DiscrepancyType.DEDUCTIBLE_LOWER in NUMERIC_SLICE_CLASSES
    lower = generate.task(
        random.Random(5), seed=5, n_discrepancies=1, difficulty=0.4,
        boost_types=(DiscrepancyType.DEDUCTIBLE_LOWER,), boost_frac=1.0)
    assert any(d.type == DiscrepancyType.DEDUCTIBLE_LOWER
               for d in lower.expected.discrepancies)
    blank = generate.task(
        random.Random(6), seed=6, n_discrepancies=0, difficulty=0.3)
    named = generate.task(
        random.Random(8), seed=8, n_discrepancies=1, difficulty=0.2,
        boost_types=(DiscrepancyType.NAMED_INSURED,), boost_frac=1.0)
    higher_pred = Verdict(
        verdict="FLAG", discrepancies=[_disc(DiscrepancyType.DEDUCTIBLE_HIGHER,
                                            Severity.MEDIUM)])
    table = numeric_error_slice(
        [lower, blank, named],
        {lower.task_id: higher_pred, blank.task_id: higher_pred,
         named.task_id: higher_pred},
    )
    hi = table["DEDUCTIBLE_HIGHER"]
    assert hi["fp"] == 3
    assert hi["fp_gold"]["DEDUCTIBLE_LOWER"] == 1
    assert hi["fp_gold"]["PASS"] == 1
    assert hi["fp_gold"]["OTHER"] == 1
    lo = table["DEDUCTIBLE_LOWER"]
    assert lo["fn"] == 1
    assert lo["tp"] == 0
