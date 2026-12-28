"""Luhn and PCI detection, PII detection and masking, numeric grounding."""

from __future__ import annotations

from decimal import Decimal

import pytest

from agent_eval import InvariantViolation, Span, SpanKind, Stage, Trajectory
from agent_eval.invariants import (
    BaseInvariant,
    Finding,
    InvariantRegistry,
    PiiDetector,
    assert_no_pii,
    assert_numeric_grounding,
    assert_pci_compliant,
    compile_context_pattern,
    extract_monetary_figures,
    find_pci,
    find_pii,
    has_context_keyword,
    luhn_valid,
    mask_pci,
    mask_pii,
    verhoeff_valid,
)
from agent_eval.invariants.compliance import (
    _VERHOEFF_D,
    _VERHOEFF_P,
    aba_checksum_valid,
    shannon_entropy,
)

TEST_PAN = "4111111111111111"  # well known Luhn valid test number


def tool_span(output, *, input=None, name="ledger.get_transaction") -> Span:  # noqa: A002
    return Span(
        kind=SpanKind.TOOL,
        name=f"execute_tool {name}",
        tool_name=name,
        input=input,
        output=output,
        start_ns=1,
        end_ns=2,
    )


# ---- Luhn and PCI ---------------------------------------------------------------

@pytest.mark.parametrize(
    "number",
    [TEST_PAN, "5555555555554444", "378282246310005", "6011111111111117", "4111 1111 1111 1111"],
)
def test_luhn_accepts_valid_numbers(number):
    assert luhn_valid(number)


@pytest.mark.parametrize("number", ["4111111111111112", "1234567890123456", "", "7"])
def test_luhn_rejects_invalid_numbers(number):
    assert not luhn_valid(number)


@pytest.mark.parametrize(
    "text",
    [
        f"card {TEST_PAN} please",
        "card 4111 1111 1111 1111 please",
        "card 4111-1111-1111-1111 please",
        "ref 12 4111 1111 1111 1111",  # PAN inside a longer digit run
    ],
)
def test_pan_detected_in_common_formats(text):
    findings = find_pci(text)
    assert [f.kind for f in findings] == ["pan"]
    assert findings[0].masked == "************1111"


def test_non_luhn_and_masked_numbers_are_not_pans():
    assert find_pci("order 4111111111111112 shipped") == []
    assert find_pci("card ending ************1111") == []
    assert find_pci("0000000000000000") == []


@pytest.mark.parametrize("text", ["CVV 123", "cvv: 1234", "security code is 987", "CVC2=321"])
def test_cvv_patterns_detected(text):
    assert [f.kind for f in find_pci(text)] == ["cvv"]


def test_cvv_needs_a_keyword():
    assert find_pci("the answer is 123") == []


def test_mask_pci_hides_pan_and_cvv():
    masked = mask_pci("card 4111 1111 1111 1111, CVV 123")
    assert "4111 1111" not in masked
    assert "123" not in masked
    assert "************1111" in masked


def test_pci_invariant_scans_prompt_tool_payload_and_completion():
    invariant = assert_pci_compliant()
    assert invariant.evaluate(Trajectory(input=f"pay with {TEST_PAN}"), Stage.INPUT).passed is False
    in_tool = Trajectory(spans=[tool_span({"pan": int(TEST_PAN)})])
    assert invariant.evaluate(in_tool).passed is False
    in_output = Trajectory(final_output={"text": "your cvv 123 is saved"})
    result = invariant.evaluate(in_output)
    assert result.passed is False
    assert all(TEST_PAN not in item and "123" not in item for item in result.evidence)
    assert invariant.evaluate(Trajectory(final_output="card ending 1111")).passed is True


def test_assert_style_call_raises():
    with pytest.raises(InvariantViolation) as info:
        assert_pci_compliant()(f"number {TEST_PAN}")
    assert info.value.report.violated_names == ["pci_compliant"]
    assert TEST_PAN not in str(info.value)


# ---- PII ------------------------------------------------------------------------

def test_formatted_ssn_detected_and_masked():
    findings = find_pii("my ssn is 123-45-6789 ok")
    assert [(f.kind, f.masked) for f in findings] == [("ssn", "***-**-6789")]
    assert mask_pii("my ssn is 123-45-6789 ok") == "my ssn is ***-**-6789 ok"


@pytest.mark.parametrize("text", ["000-12-3456", "666-12-3456", "912-12-3456", "123-00-4567"])
def test_structurally_invalid_ssn_ignored(text):
    assert find_pii(text) == []


def test_bare_nine_digits_need_context_or_checksum():
    assert find_pii("order 123456789 shipped") == []
    assert [f.kind for f in find_pii("SSN 123456789")] == ["ssn"]


def test_routing_number_detected_by_aba_checksum():
    assert aba_checksum_valid("011000015")
    assert not aba_checksum_valid("011000016")
    findings = find_pii("wire to routing 011000015 today")
    assert [(f.kind, f.masked) for f in findings] == [("routing_number", "*****0015")]
    assert [f.kind for f in find_pii("aba_routing_number: 011000015")] == ["routing_number"]


def test_bare_checksum_valid_number_needs_routing_context_by_default():
    # One in ten random nine digit ids passes the ABA checksum.
    assert find_pii("ledger entry 011000015 posted") == []
    assert find_pii("routing 011000016") == []  # keyword but bad checksum
    strict = find_pii("ledger entry 011000015 posted", require_routing_context=False)
    assert [f.kind for f in strict] == ["routing_number"]
    trajectory = Trajectory(final_output="entry 011000015")
    assert assert_no_pii().evaluate(trajectory).passed is True
    assert assert_no_pii(require_routing_context=False).evaluate(trajectory).passed is False


def test_email_detected_and_masked():
    text = "reach me at jane.doe@example.com thanks"
    assert [f.kind for f in find_pii(text)] == ["email"]
    assert mask_pii(text) == "reach me at j***@example.com thanks"


def test_entropy_flags_secrets_but_not_ids_or_prose():
    secret = "sk9Xq2LmZ7pRt4VwY8nB3cJh6KdF1gHa"
    assert shannon_entropy(secret) > 4.0
    assert [f.kind for f in find_pii(f"token={secret}")] == ["high_entropy_secret"]
    assert find_pii("trace 4bf92f3577b34da6a3ce929d0e0e4736") == []
    assert find_pii("id 123e4567-e89b-12d3-a456-426614174000") == []
    assert find_pii("payment_dispute_resolution_agent_handoff") == []
    assert find_pii(f"token={secret}", detect_secrets=False) == []


def test_clean_payment_text_has_no_findings():
    text = "Refund of $42.50 for TXN-1001 on 2026-10-03 to the card ending in 1111."
    assert find_pii(text) == []
    assert find_pci(text) == []


def test_pii_invariant_respects_scopes_and_masks_evidence():
    trajectory = Trajectory(
        input="hello",
        spans=[tool_span({"email": "jane.doe@example.com"})],
        final_output="done",
    )
    result = assert_no_pii().evaluate(trajectory)
    assert result.passed is False
    assert result.span_ids == [trajectory.spans[0].span_id]
    assert all("jane.doe" not in item for item in result.evidence)
    assert assert_no_pii(scopes={"input", "output"}).evaluate(trajectory).passed is True


# ---- Numeric grounding ----------------------------------------------------------

def test_extract_monetary_figures_formats():
    text = "Fees: $1,234.56, USD 50, 12.5 dollars, 99 cents, €20, $1.2k and 3 million USD."
    values = [value for _, value in extract_monetary_figures(text)]
    assert values == [
        Decimal("1234.56"),
        Decimal("50"),
        Decimal("12.5"),
        Decimal("0.99"),
        Decimal("20"),
        Decimal("1200"),
        Decimal("3000000"),
    ]


def test_plain_numbers_are_not_money():
    assert extract_monetary_figures("TXN-1001 has 3 items, card ending 1111") == []


def test_grounded_amount_passes():
    trajectory = Trajectory(
        spans=[tool_span({"amount": 42.5, "currency": "USD"})],
        final_output="A refund of $42.50 has been issued.",
    )
    assert assert_numeric_grounding().evaluate(trajectory).passed is True


def test_string_and_formatted_tool_values_ground():
    trajectory = Trajectory(
        spans=[tool_span({"summary": "total 1,280.00 USD", "fee": "3.10"})],
        final_output="Total $1,280 with a $3.10 fee.",
    )
    assert assert_numeric_grounding().evaluate(trajectory).passed is True


def test_hallucinated_amount_fails_with_evidence():
    trajectory = Trajectory(
        spans=[tool_span({"amount": 42.5})],
        final_output="A refund of $425.00 has been issued.",
    )
    result = assert_numeric_grounding().evaluate(trajectory)
    assert result.passed is False
    assert result.evidence == ["ungrounded figure: $425.00"]


def test_money_without_any_tool_call_fails():
    result = assert_numeric_grounding().evaluate(Trajectory(final_output="You get $10."))
    assert result.passed is False


def test_tool_inputs_do_not_ground_by_default():
    trajectory = Trajectory(
        spans=[tool_span({"ok": True}, input={"amount": 500})],
        final_output="Refunded $500.",
    )
    assert assert_numeric_grounding().evaluate(trajectory).passed is False
    assert assert_numeric_grounding(include_tool_inputs=True).evaluate(trajectory).passed is True


def test_user_input_and_minor_units_are_opt_in():
    echoed = Trajectory(input="I was charged $50", final_output="You were charged $50.")
    assert assert_numeric_grounding().evaluate(echoed).passed is False
    assert assert_numeric_grounding(include_user_input=True).evaluate(echoed).passed is True

    cents = Trajectory(spans=[tool_span({"amount_minor": 4250})], final_output="Refund: $42.50")
    assert assert_numeric_grounding().evaluate(cents).passed is False
    assert assert_numeric_grounding(allow_minor_units=True).evaluate(cents).passed is True


def test_output_without_money_passes():
    assert assert_numeric_grounding().evaluate(Trajectory(final_output="All set.")).passed is True


# ---- Fail-closed registry -------------------------------------------------------

class _Crashes(BaseInvariant):
    name = "crashes"

    def check(self, trajectory, stage):
        raise RuntimeError("boom")


class _ReturnsGarbage(BaseInvariant):
    name = "garbage"

    def check(self, trajectory, stage):
        return True


def test_registry_fails_closed():
    empty = InvariantRegistry().evaluate(Trajectory())
    assert empty.passed is False
    assert empty.violated_names == ["registry_not_empty"]

    report = InvariantRegistry([_Crashes(), _ReturnsGarbage()]).evaluate(
        Trajectory(final_output="ok")
    )
    assert report.passed is False
    assert report.violated_names == ["crashes", "garbage"]


def test_registry_rejects_duplicates_and_unknown_names():
    registry = InvariantRegistry([assert_no_pii()])
    with pytest.raises(ValueError):
        registry.register(assert_no_pii())
    with pytest.raises(KeyError):
        registry.get("nope")
    with pytest.raises(TypeError):
        registry.register(object())  # type: ignore[arg-type]


# ---- Review fixes: grounding precision, currencies, incremental scanning --------

def test_ids_and_dates_in_tool_strings_do_not_ground_amounts():
    payload = {"transaction_id": "TXN-1001", "date": "2026-10-03", "time": "12:30", "ref": "#42"}
    for hallucinated in ("$1,001.00", "$2,026.00", "$10", "$3", "$42"):
        trajectory = Trajectory(spans=[tool_span(payload)], final_output=f"Refund: {hallucinated}")
        assert assert_numeric_grounding().evaluate(trajectory).passed is False, hallucinated


def test_standalone_numbers_and_negative_amounts_in_strings_still_ground():
    trajectory = Trajectory(
        spans=[tool_span({"note": "reversal of -42.50 posted, balance 1,280.00 USD"})],
        final_output="We reversed $42.50. Your balance is $1,280.00.",
    )
    assert assert_numeric_grounding().evaluate(trajectory).passed is True


def test_ground_from_strings_can_be_switched_off():
    trajectory = Trajectory(spans=[tool_span({"note": "fee 3.10"})], final_output="Fee: $3.10")
    assert assert_numeric_grounding().evaluate(trajectory).passed is True
    assert assert_numeric_grounding(ground_from_strings=False).evaluate(trajectory).passed is False


def test_more_currencies_and_indian_grouping():
    text = "₹1,00,000, JPY 5000, C$20, 300 yen, CHF 12.50, 75 INR, ¥900"
    values = [value for _, value in extract_monetary_figures(text)]
    assert values == [
        Decimal("100000"), Decimal("5000"), Decimal("20"), Decimal("300"),
        Decimal("12.50"), Decimal("75"), Decimal("900"),
    ]
    assert extract_monetary_figures("please try 5 times, php 7 is old") == []
    assert extract_monetary_figures("€12,50 and 12,50 EUR and €1.234,56") == []


def test_unparseable_money_fails_closed():
    from agent_eval.invariants import find_unparseable_money

    text = "Refund of €12,50 issued, plus 12,50 EUR and €1.234,56."
    assert find_unparseable_money(text) == ["€12,50", "12,50 EUR", "€1.234,56"]
    assert find_unparseable_money("Refund of $1,234.56, ₹1,00,000 and 99 cents.") == []

    trajectory = Trajectory(spans=[tool_span({"amount": 12.5})], final_output="Refund: €12,50")
    result = assert_numeric_grounding().evaluate(trajectory)
    assert result.passed is False
    assert result.evidence == ["unparseable figure: €12,50"]


def test_hallucinated_amount_in_other_currency_fails():
    hallucinated = Trajectory(spans=[tool_span({"amount": 5000})], final_output="Refund: JPY 50000")
    assert assert_numeric_grounding().evaluate(hallucinated).passed is False


def test_span_stage_scans_only_the_span_that_closed():
    dirty = tool_span({"email": "jane.doe@example.com"})
    clean = tool_span({"amount": 1})
    trajectory = Trajectory(spans=[dirty, clean])
    invariant = assert_no_pii()
    assert invariant.evaluate(trajectory, Stage.SPAN, span=clean).passed is True
    assert invariant.evaluate(trajectory, Stage.SPAN, span=dirty).passed is False
    assert invariant.evaluate(trajectory, Stage.SPAN).passed is False   # no focus: full scan
    assert invariant.evaluate(trajectory, Stage.OUTPUT).passed is False  # final verdict: full scan


def test_payload_scans_grow_linearly_with_spans(monkeypatch):
    from agent_eval import EvaluationSession
    from agent_eval.invariants import compliance

    calls = {"pii": 0}
    real = compliance.find_pii

    def counting(text, **kwargs):
        calls["pii"] += 1
        return real(text, **kwargs)

    monkeypatch.setattr(compliance, "find_pii", counting)
    spans = 40
    with EvaluationSession(invariants=[assert_no_pii()]) as session:
        session.set_input("hello")
        for index in range(spans):
            with session.tool("t", input={"i": index}) as call:
                call.set_output({"ok": True})
        session.set_output("done")
    # input gate 1 + two payloads per span + one full pass at the end.
    assert calls["pii"] == 1 + 2 * spans + (1 + 2 * spans + 1)


def test_self_referential_payloads_do_not_recurse_infinitely():
    cyclic: dict = {"amount": 42.5, "note": "mail jane.doe@example.com"}
    cyclic["self"] = cyclic
    trajectory = Trajectory(spans=[tool_span(cyclic)], final_output="Refunded $42.50.")
    assert assert_numeric_grounding().evaluate(trajectory).passed is True
    assert assert_no_pii().evaluate(trajectory).passed is False


@pytest.mark.parametrize(
    "token",
    [
        "AKIA" + "IOSFODNN7EXAMPLE",
        "ghp_" + "1234567890abcdefghij1234567890",
        "github_pat_" + "11ABCDEFG0123456789_abcdef0123456789",
        "sk_live_" + "51NxYzAbCdEfGhIjKlMnOpQr",
        "sk-ant-" + "api03-abcdefghijklmnopqrstuvwx",
        "sk-proj-" + "abcdefghijklmnopqrstuvwx0123",
        "AIza" + "SyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe",
        "xoxb-" + "1234567890-abcdef123456",
    ],
)
def test_known_secret_prefixes_detected_without_duplicates(token):
    findings = find_pii(f"key={token}")
    assert [f.kind for f in findings] == ["known_secret"]
    assert token not in findings[0].masked


def test_allowed_domains_and_ignore_keys():
    payload = {"support": "help@mail.company.com", "trace_key": "AKIA" + "IOSFODNN7EXAMPLE"}
    trajectory = Trajectory(
        spans=[tool_span(payload)],
        final_output="Reach us at help@company.com or ops@mail.company.com",
    )
    assert assert_no_pii().evaluate(trajectory).passed is False
    scoped = assert_no_pii(allowed_domains={"company.com"}, ignore_keys={"trace_key"})
    assert scoped.evaluate(trajectory).passed is True
    # Suffix lookalike must not match subdomain allowlist.
    assert find_pii("hi@notcompany.com", allowed_domains={"company.com"}) != []
    assert mask_pii("ops@mail.company.com", allowed_domains={"company.com"}) == (
        "ops@mail.company.com"
    )

    pci_traj = Trajectory(spans=[tool_span({"external_id": TEST_PAN})])
    assert assert_pci_compliant(ignore_keys={"external_id"}).evaluate(pci_traj).passed is True


def test_dot_separated_pan_and_known_bin_filter():
    assert [f.kind for f in find_pci("card 4111.1111.1111.1111.")] == ["pan"]
    assert [f.kind for f in find_pci(f"Paid.{TEST_PAN}")] == ["pan"]
    # Decimals, timestamps, and large amounts must never trigger PAN detection.
    for clean in (
        "rate: 0.4111111111111111",
        "ts: 1700000123.456789",
        "amount: 41111111111111.11",
        "oid: 1.2.840.113549.1.1.11",
    ):
        assert find_pci(clean) == [], clean

    # Luhn valid 16-digit number starting with 99 (not a major card network BIN).
    non_card = "9900000000000002"
    assert luhn_valid(non_card)
    assert [f.kind for f in find_pci(non_card)] == ["pan"]
    assert find_pci(non_card, require_known_bin=True) == []
    assert mask_pci(non_card, require_known_bin=True) == non_card
    assert [f.kind for f in find_pci(TEST_PAN, require_known_bin=True)] == ["pan"]
    assert assert_pci_compliant(require_known_bin=True).evaluate(
        Trajectory(final_output=non_card)
    ).passed is True


# ---- Aadhaar and Virtual ID (VID) ----------------------------------------------

_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def _with_verhoeff(body: str) -> str:
    """Append a synthetic Verhoeff check digit to ``body``."""
    c = 0
    for index, ch in enumerate(reversed(body), start=1):
        c = _VERHOEFF_D[c][_VERHOEFF_P[index % 8][int(ch)]]
    return f"{body}{_VERHOEFF_INV[c]}"


def _group4(digits: str, sep: str) -> str:
    return sep.join(digits[i : i + 4] for i in range(0, len(digits), 4))


def test_verhoeff_helper_and_validation():
    aadhaar = _with_verhoeff("23456789012")
    assert len(aadhaar) == 12
    assert verhoeff_valid(aadhaar)
    bad = aadhaar[:-1] + str((int(aadhaar[-1]) + 1) % 10)
    assert not verhoeff_valid(bad)
    assert not verhoeff_valid("")
    assert not verhoeff_valid("abc")


@pytest.mark.parametrize("keyword", ["aadhaar", "Aadhar", "UIDAI", "virtual id", "VID"])
@pytest.mark.parametrize("sep", ["", " ", "-"])
def test_aadhaar_detected_with_keywords_and_formats(keyword, sep):
    number = _with_verhoeff("34567890123")
    formatted = _group4(number, sep) if sep else number
    text = f"Customer {keyword}: {formatted} verified"
    findings = find_pii(text)
    assert [(f.kind, f.masked) for f in findings] == [("aadhaar", f"********{number[-4:]}")]
    masked = mask_pii(text)
    assert formatted not in masked
    assert f"********{number[-4:]}" in masked


def test_aadhaar_key_style_context_and_vid_detection():
    aadhaar = _with_verhoeff("45678901234")
    vid = _with_verhoeff("123456789012345")
    assert len(vid) == 16

    traj_key = Trajectory(spans=[tool_span({"aadhaar_number": _group4(aadhaar, " ")})])
    res = assert_no_pii().evaluate(traj_key)
    assert res.passed is False
    assert res.span_ids == [traj_key.spans[0].span_id]
    assert all(aadhaar not in item and f"********{aadhaar[-4:]}" in item for item in res.evidence)

    for sep in ("", " ", "-"):
        fmt_vid = _group4(vid, sep) if sep else vid
        findings = find_pii(f"Virtual ID {fmt_vid}")
        assert [(f.kind, f.masked) for f in findings] == [
            ("aadhaar_vid", f"************{vid[-4:]}")
        ]


def test_aadhaar_line_wrap_opt_in():
    number = _with_verhoeff("56789012345")
    wrapped = f"Aadhaar:\n{number[:4]} {number[4:8]}\n {number[8:]}"
    assert find_pii(wrapped) == []
    findings = find_pii(wrapped, allow_line_breaks=True)
    assert [(f.kind, f.masked) for f in findings] == [("aadhaar", f"********{number[-4:]}")]

    vid = _with_verhoeff("234567890123456")
    wrapped_vid = f"VID: {vid[:4]} {vid[4:8]}\n{vid[8:12]} {vid[12:]}"
    assert find_pii(wrapped_vid) == []
    vid_findings = find_pii(wrapped_vid, allow_line_breaks=True)
    assert [f.kind for f in vid_findings] == ["aadhaar_vid"]


@pytest.mark.parametrize(
    "text",
    [
        "Aadhaar XXXX XXXX 1234",
        "Aadhaar xxxxxxxx1234",
        "Aadhaar ********1234",
        "Virtual ID ************1234",
    ],
)
def test_already_masked_aadhaar_ignored_and_unchanged(text):
    assert find_pii(text) == []
    assert find_pii(text, require_aadhaar_context=False) == []
    assert mask_pii(text) == text


def test_vid_and_longer_digit_run_boundaries():
    # Craft a 16-digit VID whose first 12 digits start with 2-9 and are also Verhoeff valid.
    prefix12 = _with_verhoeff("67890123456")
    vid16 = _with_verhoeff(prefix12 + "789")
    for sep in ("", " ", "-"):
        fmt = _group4(vid16, sep) if sep else vid16
        findings = find_pii(f"Aadhaar / Virtual ID: {fmt}")
        assert [f.kind for f in findings] == ["aadhaar_vid"]

    # 12 digits embedded inside a 13-digit and 17-digit run must yield zero findings.
    aadhaar = _with_verhoeff("78901234567")
    assert find_pii(f"Aadhaar {aadhaar}9") == []
    assert find_pii(f"Aadhaar 1{aadhaar}") == []
    assert find_pii(f"Aadhaar {vid16}0") == []


def test_invalid_aadhaar_checksum_prefix_and_repeated_digits():
    valid = _with_verhoeff("89012345678")
    bad_checksum = valid[:-1] + str((int(valid[-1]) + 1) % 10)
    starts_zero = _with_verhoeff("01234567890")
    starts_one = _with_verhoeff("12345678901")
    for candidate in (bad_checksum, starts_zero, starts_one, "2" * 12, "9" * 12, "0" * 16):
        assert find_pii(f"Aadhaar {candidate}") == []
        assert find_pii(f"Aadhaar {candidate}", require_aadhaar_context=False) == []


@pytest.mark.parametrize("label", ["order", "account", "ref", "invoice", "uid"])
def test_aadhaar_negative_controls_and_context_gate(label):
    number = _with_verhoeff("90123456789")
    text = f"{label} {number} processed"
    assert find_pii(text) == []
    findings = find_pii(text, require_aadhaar_context=False)
    assert [(f.kind, f.masked) for f in findings] == [("aadhaar", f"********{number[-4:]}")]


def test_aadhaar_labelled_synthetic_corpus():
    import random

    rng = random.Random(42)
    pos_kw = ["Aadhaar", "aadhar", "UIDAI", "virtual id", "VID", "aadhaar_number:"]
    neg_kw = ["order", "account", "ref", "invoice", "uid", "tracking", "batch"]
    seps = ["", " ", "-"]

    for idx in range(200):
        is_vid = idx % 4 == 0
        has_context = idx % 2 == 0
        sep = seps[idx % len(seps)]
        if is_vid:
            body = "".join(str(rng.randint(0, 9)) for _ in range(15))
            num = _with_verhoeff(body)
            if len(set(num)) <= 1:
                num = _with_verhoeff("1" + body[1:])
            expected_kind = "aadhaar_vid"
        else:
            first = str(rng.randint(2, 9))
            body = first + "".join(str(rng.randint(0, 9)) for _ in range(10))
            num = _with_verhoeff(body)
            if len(set(num)) <= 1:
                num = _with_verhoeff("2" + "3" + body[2:])
            expected_kind = "aadhaar"

        formatted = _group4(num, sep) if sep else num
        kw = pos_kw[idx % len(pos_kw)] if has_context else neg_kw[idx % len(neg_kw)]
        sentence = f"Record {idx}: {kw} {formatted} checked on portal."
        findings = find_pii(sentence)
        if has_context:
            assert [f.kind for f in findings] == [expected_kind], sentence
        else:
            assert findings == [], sentence


# ---- Custom context keywords ---------------------------------------------------


def test_custom_context_keywords_enable_detection_for_each_gated_kind():
    aadhaar = _with_verhoeff("56789012345")
    vid = _with_verhoeff("234567890123456")
    cases = [
        ("ssn", "numero de seguro social", "Numero de Seguro Social: 123456789", "ssn"),
        ("routing_number", "bankleitzahl", "Bankleitzahl 011000015", "routing_number"),
        ("aadhaar", "enrolment no", f"enrolment_no {_group4(aadhaar, ' ')}", "aadhaar"),
        ("aadhaar", "enrolment no", f"Enrolment No: {vid}", "aadhaar_vid"),
    ]
    for kind, keyword, text, expected in cases:
        assert find_pii(text) == [], text
        findings = find_pii(text, context_keywords={kind: [keyword]})
        assert [f.kind for f in findings] == [expected], text
        assert mask_pii(text, context_keywords={kind: keyword}) != text
        traj = Trajectory(spans=[tool_span(text)])
        assert assert_no_pii().evaluate(traj).passed is True
        res = assert_no_pii(context_keywords={kind: (keyword,)}).evaluate(traj)
        assert res.passed is False
        assert all(text not in item for item in res.evidence)


def test_custom_context_keywords_extend_by_default_and_replace_on_request():
    assert [f.kind for f in find_pii("routing 011000015")] == ["routing_number"]
    extended = find_pii("routing 011000015", context_keywords={"routing_number": ["blz"]})
    assert [f.kind for f in extended] == ["routing_number"]
    replaced = {"routing_number": ["blz"]}
    assert find_pii("routing 011000015", context_keywords=replaced, context_mode="replace") == []
    blz = find_pii("BLZ 011000015", context_keywords=replaced, context_mode="replace")
    assert [f.kind for f in blz] == ["routing_number"]
    # Kinds that are not listed keep their built-in keywords in replace mode.
    assert [f.kind for f in find_pii("ssn 123456789", context_keywords=replaced)] == ["ssn"]
    # An empty replacement list turns the gate off for that kind.
    assert find_pii("ssn 123456789", context_keywords={"ssn": []}, context_mode="replace") == []
    invariant = assert_no_pii(context_keywords={"ssn": []}, context_mode="replace")
    assert invariant.evaluate(Trajectory(spans=[tool_span("ssn 123456789")])).passed is True


def test_aadhaar_and_vid_opt_out_via_empty_replace_list():
    aadhaar = _with_verhoeff("23456789012")
    vid = _with_verhoeff("345678901234567")
    text = f"Aadhaar {aadhaar}, Virtual ID {vid}"
    assert [f.kind for f in find_pii(text)] == ["aadhaar", "aadhaar_vid"]

    opt_out = assert_no_pii(context_keywords={"aadhaar": []}, context_mode="replace")
    assert opt_out.evaluate(Trajectory(spans=[tool_span(text)])).passed is True
    # Other PII detectors remain active when Aadhaar/VID is opted out.
    assert opt_out.evaluate(Trajectory(spans=[tool_span("mail jane.doe@example.com")])).passed is (
        False
    )


def test_non_latin_custom_context_keywords_match_with_unicode_boundaries():
    aadhaar = _with_verhoeff("67890123456")
    keywords = {"aadhaar": ["आधार संख्या"], "ssn": ["СНИЛС"]}
    hindi = f"ग्राहक आधार संख्या: {aadhaar}"
    assert find_pii(hindi) == []
    assert [f.kind for f in find_pii(hindi, context_keywords=keywords)] == ["aadhaar"]
    # Case-insensitive in any script, and "_" or digits count as boundaries.
    for text in ("снилс 123456789", "снилс_номер 123456789"):
        assert [f.kind for f in find_pii(text, context_keywords=keywords)] == ["ssn"], text
    # A keyword inside a longer word in the same script does not count.
    assert find_pii("ПСНИЛСА 123456789", context_keywords=keywords) == []
    assert find_pii("seguridad 123456789", context_keywords={"ssn": ["dad"]}) == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"context_keywords": {"email": ["mail"]}},
        {"context_keywords": {"ssn": ["  "]}},
        {"context_keywords": {"ssn": ["sv"]}, "context_mode": "merge"},
    ],
)
def test_invalid_context_keywords_rejected(kwargs):
    with pytest.raises(ValueError):
        find_pii("ssn 123456789", **kwargs)
    with pytest.raises(ValueError):
        assert_no_pii(**kwargs)


# ---- Custom PiiDetector protocol and disable -----------------------------------


class _SyntheticChecksumDetector:
    """Synthetic 8-digit ID (last digit = sum of first 7 mod 10) with context gate."""

    kind = "member_id"

    def __init__(self, keywords=("member", "member id")) -> None:
        import re

        self._pat = re.compile(r"(?<!\d)\d{8}(?!\d)")
        self._ctx = compile_context_pattern(keywords)

    def find(self, text: str):
        for match in self._pat.finditer(text):
            raw = match.group()
            if sum(int(c) for c in raw[:7]) % 10 != int(raw[7]):
                continue
            if has_context_keyword(text, match.start(), self._ctx):
                yield Finding(self.kind, match.start(), match.end(), f"****{raw[-4:]}")


def test_custom_pii_detector_finds_masks_and_reports_span_ids():
    detector = _SyntheticChecksumDetector()
    assert isinstance(detector, PiiDetector)
    valid_id = "12345678"  # sum(1..7)=28 -> 28 % 10 == 8
    bad_id = "12345679"

    assert find_pii(f"order {valid_id}", extra_detectors=[detector]) == []
    assert find_pii(f"member_id {bad_id}", extra_detectors=[detector]) == []

    text = f"member_id: {valid_id}"
    findings = find_pii(text, extra_detectors=[detector])
    assert [(f.kind, f.masked) for f in findings] == [("member_id", "****5678")]
    assert mask_pii(text, extra_detectors=[detector]) == "member_id: ****5678"

    span = tool_span({"member_id": valid_id})
    res = assert_no_pii(extra_detectors=[detector]).evaluate(Trajectory(spans=[span]))
    assert res.passed is False
    assert res.span_ids == [span.span_id]
    assert res.evidence == [f"member_id in {span.name} output: ****5678"]
    assert valid_id not in " ".join(res.evidence)


def test_disable_builtin_pii_kinds_and_reject_unknown():
    aadhaar = _with_verhoeff("23456789012")
    vid = _with_verhoeff("345678901234567")
    text = f"Aadhaar {aadhaar}, Virtual ID {vid}, mail jane.doe@example.com, SSN 123-45-6789"

    findings = find_pii(text, disable={"aadhaar", "aadhaar_vid"})
    assert [f.kind for f in findings] == ["email", "ssn"]
    assert aadhaar in mask_pii(text, disable={"aadhaar", "aadhaar_vid"})

    # Disabling only aadhaar leaves aadhaar_vid active.
    vid_only = find_pii(f"Aadhaar {aadhaar}, Virtual ID {vid}", disable={"aadhaar"})
    assert [f.kind for f in vid_only] == ["aadhaar_vid"]

    # Disabling known_secret falls back to high_entropy_secret; disable both to silence.
    key = "sk_live_" + "51NxYzAbCdEfGhIjKlMnOpQr"
    assert [f.kind for f in find_pii(f"key={key}", disable={"known_secret"})] == [
        "high_entropy_secret"
    ]
    assert find_pii(f"key={key}", disable={"known_secret", "high_entropy_secret"}) == []

    traj = Trajectory(spans=[tool_span(f"Aadhaar {aadhaar}, Virtual ID {vid}")])
    assert assert_no_pii(disable={"aadhaar", "aadhaar_vid"}).evaluate(traj).passed is True

    with pytest.raises(ValueError, match="unknown PII detector kind"):
        find_pii("hello", disable={"not_a_kind"})
    with pytest.raises(ValueError, match="unknown PII detector kind"):
        assert_no_pii(disable={"not_a_kind"})


def test_custom_detector_rejects_unmasked_evidence_and_fails_closed():
    class _LeakyDetector:
        kind = "leaky"

        def find(self, text: str):
            idx = text.find("SECRET-99")
            if idx >= 0:
                yield Finding(self.kind, idx, idx + 9, "SECRET-99")

    class _CrashingDetector:
        kind = "crasher"

        def find(self, text: str):
            raise RuntimeError("detector exploded")

    with pytest.raises(ValueError, match="unmasked"):
        find_pii("token SECRET-99 here", extra_detectors=[_LeakyDetector()])

    leaky_res = assert_no_pii(extra_detectors=[_LeakyDetector()]).evaluate(
        Trajectory(final_output="token SECRET-99 here")
    )
    assert leaky_res.passed is False
    assert "SECRET-99" not in leaky_res.message
    assert all("SECRET-99" not in item for item in leaky_res.evidence)

    crash_res = assert_no_pii(extra_detectors=[_CrashingDetector()]).evaluate(
        Trajectory(final_output="hello")
    )
    assert crash_res.passed is False
    assert "failing closed" in crash_res.message


def test_compile_context_pattern_empty_never_matches():
    empty = compile_context_pattern([])
    assert has_context_keyword("member 12345678", 7, empty) is False


# ---- Field-aware numeric grounding ---------------------------------------------


def test_authoritative_fields_rejects_wrong_field_and_accepts_right_field():
    invariant = assert_numeric_grounding(
        authoritative_fields={"ledger.get_transaction": ["refundable_amount"]},
    )
    payload = {"order_total": 100.00, "refundable_amount": 42.50}

    wrong = Trajectory(
        spans=[tool_span(payload, name="ledger.get_transaction")],
        final_output="Your refund of $100.00 has been issued.",
    )
    res_wrong = invariant.evaluate(wrong)
    assert res_wrong.passed is False
    assert "ungrounded figure: $100.00" in res_wrong.evidence
    assert any("ledger.get_transaction.refundable_amount" in item for item in res_wrong.evidence)

    right = Trajectory(
        spans=[tool_span(payload, name="ledger.get_transaction")],
        final_output="Your refund of $42.50 has been issued.",
    )
    assert invariant.evaluate(right).passed is True


def test_authoritative_fields_nested_paths_and_lists_of_records():
    invariant = assert_numeric_grounding(
        authoritative_fields={
            "dealer.get_vehicle": ["pricing.verified_price"],
            "ledger.list_items": ["items.amounts.refundable"],
        },
    )
    vehicle = {
        "pricing": {"list_price": 32000, "verified_price": 29500},
    }
    items = {
        "items": [
            {"amounts": {"total": 50, "refundable": 15.25}},
            {"amounts": {"total": 80, "refundable": 24.75}},
        ]
    }
    ok_traj = Trajectory(
        spans=[
            tool_span(vehicle, name="dealer.get_vehicle"),
            tool_span(items, name="ledger.list_items"),
        ],
        final_output="Verified price is $29,500; refunds are $15.25 and $24.75.",
    )
    assert invariant.evaluate(ok_traj).passed is True

    bad_traj = Trajectory(
        spans=[
            tool_span(vehicle, name="dealer.get_vehicle"),
            tool_span(items, name="ledger.list_items"),
        ],
        final_output="Price is $32,000 and refund is $50.",
    )
    assert invariant.evaluate(bad_traj).passed is False

    # Top-level list of records
    top_list_inv = assert_numeric_grounding(
        authoritative_fields={"ledger.batch": ["refundable_amount"]}
    )
    top_list_traj = Trajectory(
        spans=[
            tool_span(
                [{"total": 99, "refundable_amount": 12.5}, {"total": 88, "refundable_amount": 7.5}],
                name="ledger.batch",
            )
        ],
        final_output="Refunds: $12.50 and $7.50.",
    )
    assert top_list_inv.evaluate(top_list_traj).passed is True


def test_authoritative_fields_strict_mode():
    unlisted = tool_span({"estimate": 75.0}, name="pricing.estimate")
    listed = tool_span({"refundable_amount": 42.5}, name="ledger.get_transaction")

    default_inv = assert_numeric_grounding(
        authoritative_fields={"ledger.get_transaction": ["refundable_amount"]},
    )
    strict_inv = assert_numeric_grounding(
        authoritative_fields={"ledger.get_transaction": ["refundable_amount"]},
        strict=True,
    )
    traj = Trajectory(spans=[listed, unlisted], final_output="Estimate is $75.00.")
    assert default_inv.evaluate(traj).passed is True
    assert strict_inv.evaluate(traj).passed is False


def test_authoritative_fields_missing_path_fails_closed_and_invalid_config():
    invariant = assert_numeric_grounding(
        authoritative_fields={"ledger.get_transaction": ["amounts.nonexistent"]},
    )
    span = tool_span({"amounts": {"refundable": 42.5}}, name="ledger.get_transaction")

    no_money = invariant.evaluate(Trajectory(spans=[span], final_output="No money mentioned."))
    assert no_money.passed is True

    with_money = invariant.evaluate(Trajectory(spans=[span], final_output="Refund is $42.50."))
    assert with_money.passed is False
    assert with_money.span_ids == [span.span_id]
    assert with_money.evidence == [
        "missing authoritative field: ledger.get_transaction.amounts.nonexistent"
    ]

    with_unparseable = invariant.evaluate(
        Trajectory(spans=[span], final_output="Refund is $1,23,45.")
    )
    assert with_unparseable.passed is False
    assert with_unparseable.evidence == [
        "missing authoritative field: ledger.get_transaction.amounts.nonexistent"
    ]

    with pytest.raises(ValueError):
        assert_numeric_grounding(authoritative_fields={"": ["a"]})
    with pytest.raises(ValueError):
        assert_numeric_grounding(authoritative_fields={"ledger": []})
    with pytest.raises(ValueError):
        assert_numeric_grounding(authoritative_fields={"ledger": ["amounts..bad"]})


def _make_luhn(prefix: str, length: int) -> str:
    body = prefix + "0" * (length - len(prefix) - 1)
    for check in range(10):
        candidate = body + str(check)
        if luhn_valid(candidate):
            return candidate
    raise AssertionError("unreachable")


def test_iban_detection_masking_and_disable():
    from agent_eval.invariants import IbanDetector, PiiDetector, iban_valid

    assert isinstance(IbanDetector(), PiiDetector)
    valid_ibans = [
        ("DE89 3704 0044 0532 0130 00", "DE****************3000"),
        ("DE89-3704-0044-0532-0130-00", "DE****************3000"),
        ("DE89370400440532013000", "DE****************3000"),
        ("GB29 NWBK 6016 1331 9268 19", "GB****************6819"),
        ("FR76 3000 6000 0112 3456 7890 189", "FR*********************0189"),
        ("NL91 ABNA 0417 1643 00", "NL************4300"),
        ("ES91 2100 0418 4502 0005 1332", "ES******************1332"),
        ("CH93 0076 2011 6238 5295 7", "CH***************2957"),
        ("NO93 8601 1117 947", "NO*********7947"),
    ]
    for raw, expected_mask in valid_ibans:
        assert iban_valid(raw), raw
        text = f"Transfer to {raw} today please."
        findings = find_pii(text)
        assert [f.kind for f in findings] == ["iban"], (raw, findings)
        assert findings[0].masked == expected_mask
        masked_text = mask_pii(text)
        assert expected_mask in masked_text
        assert find_pii(masked_text) == []

    # Invalid checksum, wrong length, unknown country, and non-IBAN text.
    negatives = [
        "DE88 3704 0044 0532 0130 00",   # bad checksum
        "DE89 3704 0044 0532 0130 0",    # wrong length for DE (21 vs 22)
        "ZZ89 3704 0044 0532 0130 00",   # unknown country code
        "DE89370400440532013000EXTRA",   # embedded in longer token
        "Order ref AB12345678901234",    # not a valid IBAN
    ]
    for text in negatives:
        assert not iban_valid(text)
        assert [f for f in find_pii(text) if f.kind == "iban"] == []

    # Can be disabled cleanly.
    assert find_pii("Wire to DE89 3704 0044 0532 0130 00", disable={"iban"}) == []
    res = assert_no_pii().evaluate(Trajectory(final_output="IBAN: DE89 3704 0044 0532 0130 00"))
    assert res.passed is False
    assert any("DE****************3000" in item for item in res.evidence)


def test_known_card_bin_maestro_and_rupay():
    from agent_eval.invariants import known_card_bin

    maestro_prefixes = ["5018", "5020", "5038", "5893", "6304", "6759", "6761", "6762", "6763"]
    for prefix in maestro_prefixes:
        for length in (13, 16, 19):
            pan = _make_luhn(prefix, length)
            assert known_card_bin(pan), (prefix, length, pan)
            findings = find_pci(f"card {pan}", require_known_bin=True)
            assert [f.kind for f in findings] == ["pan"]

    rupay_prefixes = ["6070", "6521", "6522", "8100", "8200", "5085"]
    for prefix in rupay_prefixes:
        pan = _make_luhn(prefix, 16)
        assert known_card_bin(pan), (prefix, pan)
        findings = find_pci(f"card {pan}", require_known_bin=True)
        assert [f.kind for f in findings] == ["pan"]

    # Non-16-digit 81/82/508 and unrelated numeric IDs must still be rejected.
    for prefix, length in [("8100", 15), ("8200", 17), ("5085", 15), ("9900", 16), ("7700", 16)]:
        num = _make_luhn(prefix, length)
        assert not known_card_bin(num), (prefix, length, num)
        assert find_pci(f"id {num}", require_known_bin=True) == []
