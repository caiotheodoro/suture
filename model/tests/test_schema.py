"""Parser contract: taxonomy ids, SYSTEM_PROMPT listing, parse, to_forge_verdict."""

from suture_forge.schema import DiscrepancyType, Severity, Verdict
from suture_model.schema import (
    DISCREPANCY_TYPE_IDS,
    SEVERITY_IDS,
    SYSTEM_PROMPT,
    VerdictOut,
    parse,
    to_forge_verdict,
)


def test_taxonomy_matches_contracts_and_forge_enums():
    assert len(DISCREPANCY_TYPE_IDS) == 13
    assert set(DISCREPANCY_TYPE_IDS) == {t.value for t in DiscrepancyType}
    assert SEVERITY_IDS == ("HIGH", "MEDIUM", "LOW")
    assert set(SEVERITY_IDS) == {s.value for s in Severity}


def test_system_prompt_lists_every_taxonomy_id():
    for type_id in DISCREPANCY_TYPE_IDS:
        assert type_id in SYSTEM_PROMPT
    for sev in SEVERITY_IDS:
        assert sev in SYSTEM_PROMPT
    assert "Emit only the JSON." in SYSTEM_PROMPT


def test_parse_empty_is_none():
    assert parse("") is None
    assert parse(None) is None  # type: ignore[arg-type]


def test_parse_valid_verdict_json():
    out = parse('{"verdict": "PASS", "discrepancies": []}')
    assert isinstance(out, VerdictOut)
    assert out.verdict == "PASS"
    assert out.discrepancies == []


def test_parse_prose_wrapped_json():
    raw = 'Here is my review:\n{"verdict": "FLAG", "discrepancies": []}\nDone.'
    out = parse(raw)
    assert isinstance(out, VerdictOut)
    assert out.verdict == "FLAG"


def test_parse_invalid_json_is_none():
    assert parse("not json") is None
    assert parse("{not valid") is None


def test_to_forge_verdict_roundtrip():
    raw = (
        '{"verdict":"FLAG","discrepancies":[{"type":"COVERAGE_MISSING",'
        '"severity":"HIGH","field":"COVERAGE.property",'
        '"underwriting_value":"60,000","policy_value":"50,000",'
        '"citation":"Dec p.1","correction":"issue 60,000"}]}'
    )
    got = to_forge_verdict(raw)
    assert isinstance(got, Verdict)
    assert got.verdict == "FLAG"
    assert len(got.discrepancies) == 1
    assert got.discrepancies[0].type == DiscrepancyType.COVERAGE_MISSING
    assert got.discrepancies[0].severity == Severity.HIGH
    assert got.discrepancies[0].field == "COVERAGE.property"


def test_to_forge_verdict_unparseable_is_none():
    assert to_forge_verdict("garbage") is None
    assert to_forge_verdict("") is None


def test_unknown_type_is_dropped_not_a_parse_miss():
    raw = (
        '{"verdict":"FLAG","discrepancies":['
        '{"type":"NOT_A_REAL_TYPE","severity":"HIGH","field":"x",'
        '"underwriting_value":"a","policy_value":"b",'
        '"citation":"","correction":""}]}'
    )
    assert parse(raw) is not None
    fv = to_forge_verdict(raw)
    assert fv is not None
    assert fv.verdict == "FLAG"
    assert fv.discrepancies == []


def test_unknown_severity_dropped_keeps_known_discrepancy():
    raw = (
        '{"verdict":"FLAG","discrepancies":['
        '{"type":"LIMIT_LOWER","severity":"MEDIUM","field":"COVERAGE.auto",'
        '"underwriting_value":"500000","policy_value":"400000",'
        '"citation":"","correction":""},'
        '{"type":"LIMIT_LOWER","severity":"CRITICAL","field":"COVERAGE.auto",'
        '"underwriting_value":"x","policy_value":"y",'
        '"citation":"","correction":""}]}'
    )
    fv = to_forge_verdict(raw)
    assert fv is not None
    assert [d.type for d in fv.discrepancies] == [DiscrepancyType.LIMIT_LOWER]
    assert fv.discrepancies[0].severity == Severity.MEDIUM
