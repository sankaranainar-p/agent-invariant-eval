# Writing a custom detector

Plug organization- or country-specific identifiers into `no_pii` without forking by implementing
the `PiiDetector` protocol (and optionally reusing `compile_context_pattern` and
`has_context_keyword`). Use `disable` to turn off built-in kinds.

```python
import re
from agent_eval import InvariantViolation
from agent_eval.invariants import (
    Finding,
    assert_no_pii,
    compile_context_pattern,
    has_context_keyword,
)

class MemberIdDetector:
    kind = "member_id"
    _pat = re.compile(r"\bMEM-\d{8}\b")
    _ctx = compile_context_pattern(["member", "member id"])

    def find(self, text: str):
        for match in self._pat.finditer(text):
            if has_context_keyword(text, match.start(), self._ctx):
                yield Finding(
                    self.kind,
                    match.start(),
                    match.end(),
                    f"MEM-****{match.group()[-4:]}",
                )

invariant = assert_no_pii(
    extra_detectors=[MemberIdDetector()],
    disable={"aadhaar", "aadhaar_vid"},
)

invariant("Reference MEM-12345678 without keyword")

try:
    invariant("Member ID: MEM-12345678")
    raise AssertionError("expected violation")
except InvariantViolation as exc:
    assert "no_pii" in exc.report.violated_names
```

## Rules for custom detectors

- **Masked evidence only.** Returning the raw matched text in `Finding.masked` fails closed.
- **Exceptions fail closed.** Any exception raised by a custom detector is recorded as a blocking failure.
- **Secret fallthrough.** Disabling `"known_secret"` does not stop a known key from being reported,
  because it is then caught as `"high_entropy_secret"`. To silence both, disable both.

## Custom context keywords

Pass `context_keywords={"ssn": [...], "routing_number": [...], "aadhaar": [...]}` to `find_pii()`,
`mask_pii()` or `assert_no_pii()` to add keywords for other languages or internal field names.
Custom keywords extend the built-in list by default; pass `context_mode="replace"` to replace it.
