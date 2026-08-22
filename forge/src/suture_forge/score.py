"""Scoring per CONTRACTS.md §2: severity-weighted recall, precision, parse."""

from __future__ import annotations

from .schema import HIGH_TYPES, SEVERITY_WEIGHTS, DiscrepancyType, Severity, Verdict
from .verify import types_of

_HIGH = Severity.HIGH


def _caught(e, pred_types, pred_sev) -> bool:
    """Caught iff type matches; HIGH classes also match severity."""
    if e.type not in pred_types:
        return False
    if e.type in HIGH_TYPES:
        return e.severity in pred_sev.get(e.type, set())
    return True


def _pred_matches_expected(t, s, expected: Verdict) -> bool:
    for e in expected.discrepancies:
        if e.type == t and (e.type not in HIGH_TYPES or e.severity == s):
            return True
    return False


def score_predictions(expected: Verdict, predicted: Verdict | None) -> dict[str, float]:
    total = sum(SEVERITY_WEIGHTS[e.severity] for e in expected.discrepancies)
    high_total = sum(SEVERITY_WEIGHTS[e.severity] for e in expected.discrepancies
                     if e.type in HIGH_TYPES)
    if predicted is None:
        return {"caught": 0.0, "total": total, "fp": 0.0, "parsed": 0.0,
                "emitted": 0.0, "precision": 0.0, "high_total": high_total,
                "high_caught": 0.0, "citation_hits": 0.0, "citation_total": 0.0}
    pred_types = {d.type for d in predicted.discrepancies}
    pred_sev: dict = {}
    for d in predicted.discrepancies:
        pred_sev.setdefault(d.type, set()).add(d.severity)
    caught = 0.0
    high_caught = 0.0
    citation_total = 0.0
    citation_hits = 0.0
    for e in expected.discrepancies:
        if not _caught(e, pred_types, pred_sev):
            continue
        caught += SEVERITY_WEIGHTS[e.severity]
        if e.type in HIGH_TYPES:
            high_caught += SEVERITY_WEIGHTS[e.severity]
        citation_total += 1.0
        cands = [p for p in predicted.discrepancies
                 if p.type == e.type and (e.type not in HIGH_TYPES or p.severity == e.severity)]
        if cands and any(p.citation == e.citation for p in cands):
            citation_hits += 1.0
    emitted = float(len(predicted.discrepancies))
    fp = sum(1 for p in predicted.discrepancies
             if not _pred_matches_expected(p.type, p.severity, expected))
    precision = ((emitted - fp) / emitted) if emitted else 0.0
    return {"caught": caught, "total": total, "fp": fp, "parsed": 1.0,
            "emitted": emitted, "precision": precision,
            "high_total": high_total, "high_caught": high_caught,
            "citation_hits": citation_hits, "citation_total": citation_total}


def summarize(results: list[dict[str, float]]) -> dict[str, float]:
    n = len(results)
    if not n:
        return {}
    total_w = sum(r["total"] for r in results)
    high_w = sum(r.get("high_total", 0.0) for r in results)
    emitted = sum(r.get("emitted", 0.0) for r in results)
    fp = sum(r["fp"] for r in results)
    cit_hits = sum(r.get("citation_hits", 0.0) for r in results)
    cit_total = sum(r.get("citation_total", 0.0) for r in results)
    return {
        "n_tasks": float(n),
        "parse_rate": sum(r["parsed"] for r in results) / n,
        "severity_weighted_recall": sum(r["caught"] for r in results) / total_w
        if total_w else 1.0,
        "high_recall": sum(r.get("high_caught", 0.0) for r in results) / high_w
        if high_w else 1.0,
        "precision": (emitted - fp) / emitted if emitted else 1.0,
        "citation_exact_match": cit_hits / cit_total if cit_total else 1.0,
        "n_discrepancy_tasks": float(sum(1 for r in results if r["total"] > 0)),
        "false_positives_per_task": fp / n,
    }


def class_recall(expected: list[Verdict], predicted: list[Verdict | None],
                 cls: DiscrepancyType) -> float:
    denom = caught = 0
    for e, p in zip(expected, predicted):
        if cls in types_of(e):
            denom += 1
            if p is not None and cls in types_of(p):
                caught += 1
    return caught / denom if denom else 1.0



def class_precision(expected: list[Verdict], predicted: list[Verdict | None],
                    cls: DiscrepancyType) -> float:
    denom = caught = 0
    for e, p in zip(expected, predicted):
        if p is not None and cls in types_of(p):
            denom += 1
            if cls in types_of(e):
                caught += 1
    return caught / denom if denom else 1.0


def per_class_report(expected: list[Verdict], predicted: list[Verdict | None]
                     ) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for cls in DiscrepancyType:
        gold_n = sum(1 for e in expected if cls in types_of(e))
        pred_n = sum(1 for p in predicted
                     if p is not None and cls in types_of(p))
        fp = sum(1 for e, p in zip(expected, predicted)
                 if p is not None and cls in types_of(p) and cls not in types_of(e))
        out[cls.value] = {
            "gold_n": gold_n,
            "pred_n": pred_n,
            "fp": fp,
            "recall": class_recall(expected, predicted, cls),
            "precision": class_precision(expected, predicted, cls),
        }
    return out


def predicted_from_eval_row(row: dict) -> Verdict | None:
    """Eval JSONL `predicted` dict -> forge Verdict. Unknown types dropped."""
    obj = row.get("predicted")
    if not obj:
        return None
    from .schema import Discrepancy, Severity, Verdict as V
    discs = []
    for d in obj.get("discrepancies") or []:
        try:
            discs.append(Discrepancy(
                type=DiscrepancyType(d["type"]),
                severity=Severity(d["severity"]),
                field=d.get("field") or "",
                underwriting_value=d.get("underwriting_value") or "",
                policy_value=d.get("policy_value") or "",
                citation=d.get("citation") or "",
                correction=d.get("correction") or "",
            ))
        except (KeyError, ValueError):
            continue
    verdict = obj.get("verdict") if obj.get("verdict") in ("PASS", "FLAG") else "FLAG"
    return V(verdict=verdict, discrepancies=discs)


NUMERIC_SLICE_CLASSES = (
    DiscrepancyType.LIMIT_LOWER,
    DiscrepancyType.LIMIT_HIGHER,
    DiscrepancyType.DEDUCTIBLE_HIGHER,
    DiscrepancyType.DEDUCTIBLE_LOWER,
)

_DED_OPPOSITE = {
    DiscrepancyType.DEDUCTIBLE_HIGHER: DiscrepancyType.DEDUCTIBLE_LOWER,
    DiscrepancyType.DEDUCTIBLE_LOWER: DiscrepancyType.DEDUCTIBLE_HIGHER,
    DiscrepancyType.LIMIT_HIGHER: DiscrepancyType.LIMIT_LOWER,
    DiscrepancyType.LIMIT_LOWER: DiscrepancyType.LIMIT_HIGHER,
}


def _fp_gold_label(expected: Verdict, cls: DiscrepancyType) -> str:
    gold = types_of(expected)
    if not gold:
        return "PASS"
    opposite = _DED_OPPOSITE.get(cls)
    if opposite is not None and opposite in gold:
        return opposite.value
    return "OTHER"


def numeric_error_slice(tasks, pred_by_id: dict,
                        classes=NUMERIC_SLICE_CLASSES) -> dict[str, dict]:
    """TP/FN/FP plus FN difficulty decile and FP gold label. Diagnosis only."""
    out: dict[str, dict] = {}
    for cls in classes:
        tp = fn = fp = 0
        fn_decile: dict[int, int] = {}
        fp_gold: dict[str, int] = {}
        for t in tasks:
            gold_has = cls in types_of(t.expected)
            pred = pred_by_id.get(t.task_id)
            pred_has = pred is not None and cls in types_of(pred)
            if gold_has and pred_has:
                tp += 1
            elif gold_has and not pred_has:
                fn += 1
                dec = min(9, int(t.difficulty * 10))
                fn_decile[dec] = fn_decile.get(dec, 0) + 1
            elif pred_has and not gold_has:
                fp += 1
                label = _fp_gold_label(t.expected, cls)
                fp_gold[label] = fp_gold.get(label, 0) + 1
        out[cls.value] = {
            "tp": tp, "fn": fn, "fp": fp, "fn_decile": fn_decile,
            "fp_gold": fp_gold,
        }
    return out

