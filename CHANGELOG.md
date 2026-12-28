# Changelog

## Unreleased

## 0.7.0 (2026-12-28)

### Added

* `no_pii`: added built-in IBAN detection (`IbanDetector`, `iban_valid`, `"iban"` kind in
  `BUILTIN_PII_KINDS`) with ISO 13616 country-length validation, MOD-97-10 checksum verification,
  and masked output (`DE****************3000`).
* `pci_compliant`: extended `known_card_bin()` with Maestro (`5018`, `5020`, `5038`, `5893`,
  `6304`, `6759`, `6761`-`6763`; 13-19 digits) and RuPay (`60`, `508`, `6521`-`6522`, `81`, `82`;
  16 digits) IIN/BIN ranges, and exported `known_card_bin` from `agent_eval.invariants`.
* `EvalReport`: added `schema_version: str = "1.1"` for versioned audit records and a third
  verdict `"inconclusive"` (`AssertionResult.inconclusive`, `BaseInvariant.inconclusive()`,
  `summary()` prints `INCONCLUSIVE`).
* Evidence completeness (`agent_eval.invariants.evidence`):
  - Added `EvidenceContract`, `EvidenceComplete` (`evidence_complete`), `assert_evidence_complete()`,
    and `default_registry(..., evidence=...)` to fail closed with `verdict="inconclusive"` when
    required agents, tools, tool output fields (`required_tool_fields`), inputs, outputs,
    timestamps (span and trajectory clocks), closed spans, tool outputs (with `void_tools`
    exemptions), per-span token counts, or span accounting are missing.
  - Hardened `Span.seq` and `Trajectory.expected_span_count` (`ge=0`), bounded missing-sequence
    reporting to avoid large allocations, and made `EvidenceContract` mappings immutable.
  - Added `Span.seq`, `Trajectory.expected_span_count`, and OpenTelemetry attributes
    `agent_eval.seq` and `agent_eval.expected_span_count`.
  - Empty trajectories (no input, output, spans or error) now return an inconclusive blocking
    result (`trace_not_empty`) at `Stage.OUTPUT` even without a contract.
  - `FrontierRunner` (`EvalCase.expect`, `CaseResult.verdict`/`expected`) and `TelemetryEmitter`
    now propagate `"inconclusive"` (omitting `gen_ai.evaluation.score.value` on inconclusive
    events while keeping the root span status `ERROR`).
* Pre-execution tool governance (`agent_eval.invariants.governance`):
  - `ToolPolicy` / `assert_tool_policy()`: global and per-agent tool allowlists/denylists,
    per-tool call limits, numeric argument upper bounds (missing bounded paths fail closed by
    default; opt out with `allow_missing_args=True`), and URL hostname allowlists (blocking
    scheme-relative URLs and non-HTTP(S) schemes, with `url_arg_paths` for structured URL
    arguments) enforced before tool execution (including tools invoked with `input=None`).
  - `ToolSequence` / `assert_tool_sequence()`: enforces required prerequisite tools before a
    protected tool can execute.
  - `NoHiddenInstructions` / `assert_no_hidden_instructions()` / `find_hidden_instructions()`:
    deterministic detection of invisible Unicode tag smuggling (`U+E0000`-`U+E007F`, allowing
    well-formed `gbeng`/`gbsct`/`gbwls` subdivision flags), bidirectional embedding/override/isolate
    controls (allowing standalone LRM/RLM/ALM marks), suspicious zero-width runs (allowing ZWJ/ZWNJ
    in emoji sequences and scripts that require them), and optional forbidden patterns.

## 0.6.4 (2026-12-08)

### Fixed

* `NoContextBloat` incremental/full equivalence on equal `start_ns`: both `NoContextBloat.check()`
  and `_TrajectoryIndex` now break `start_ns` ties by insertion order in `trajectory.spans`
  `(start_ns, order_idx)` instead of relying on `token_attribution()` post-order DFS vs `-depth`.
  **Behavior note:** on equal start times, the earlier recorded span is the baseline.

### Testing

* Added a fixed regression test for the nested `start_ns` tie-break repro and a 2,000-case
  randomized differential test in `tests/test_incremental_equivalence.py` asserting identical
  gate-by-gate results (`invariant`, `passed`, `message`, `metrics`) and final outcomes with
  incremental indexing enabled vs disabled across nested agents/LLMs/tools, roll-up/over-roll-up
  tokens, out-of-order and unknown-parent `record_span` calls, and frequent equal timestamps.

## 0.6.3 (2026-12-08)

### Performance

* Incremental roll-up token accounting: `_TrajectoryIndex` now tracks raw, subtree, and attributed
  token shares per span and walks only the ancestor chain (O(depth)) on token updates, plus two
  lazy-deletion heaps for O(1) amortized `NoContextBloat` tracking. Agent roll-up runs
  (`agent > llm(tokens) + tool`, agent rolled-up) stay linear up to 10,000 spans (`0.1007`,
  `0.0984`, `0.1055 ms/span` on GitHub Actions `ubuntu-latest`, `1.05x` ratio), with both tool-span
  and agent roll-up scenarios gated at `<= 3.0x` in CI.
* Extended `tests/test_incremental_equivalence.py` to 50 differential tests covering exact roll-up,
  partial roll-up, over-roll-up (parent smaller than children), re-set tokens, multi-level roll-up,
  and zero-millisecond timestamp ties.

### Fixed

* Masking idempotency and overlap handling (`src/agent_eval/invariants/compliance.py`):
  - `_apply_masks()` now sorts findings by `(start, -end)` and merges overlapping spans in a single
    O(N) pass so an inner finding (such as an SSN inside an email local-part) never suppresses
    masking of the enclosing finding.
  - `_PAN_CANDIDATE` excludes `***` prefixes (`(?<!\*\*\*)`) so the trailing 4 digits of an
    already-masked PAN cannot re-match `find_pci()` with adjacent digits, while preserving Markdown
    `*pan*` / `**pan**` detection.
  - `_EMAIL` excludes `@` immediately before the local-part (`(?<![\w.+@-])`), and `mask_pii()` /
    `mask_pci()` run to fixed point (bounded to 5 passes, zero extra work on clean text) so
    `find_*(mask_*(t)) == []` and `mask_*(mask_*(t)) == mask_*(t)` hold under cascading overlaps.

### Fuzzing and Testing

* Updated `fuzz/fuzz_detectors.py` to assert zero post-mask findings and masking idempotency,
  added committed regression seeds under `fuzz/corpus/` with matching unit tests in
  `tests/test_fuzz_regressions.py`, and configured `.github/workflows/fuzz.yml` to upload crash
  artifacts on failure.

## 0.6.2 (2026-12-08)

Tagged, not published; superseded by 0.6.3.

### Performance

* Linear O(N) span boundary scaling: added an internal incremental `_TrajectoryIndex` on
  `Trajectory` (with automatic fallback to full recomputation on external mutation, out-of-order
  timestamps, DAG errors, or parent/child token roll-up overlap) and O(1) span-boundary fast paths
  in `ValidSpanDAG`, `NoRoutingLoops`, `NoContextBloat`, and `SLABounds` while preserving full
  final-pass checks at `Stage.OUTPUT`. On GitHub Actions `ubuntu-latest`, median overhead at
  10,000 tool spans dropped from `30.52 ms/span` (`305.2 s` total) to `0.2837 ms/span` (`2.84 s`
  total), a `107.6x` speedup (`1.01x` scaling ratio vs 100 spans).
* Added reproducible performance benchmarks (`benchmarks/run_benchmarks.py`), CI `benchmarks` job
  with a `<= 3.0x` linear scaling gate (`--max-scaling-ratio 3.0`), and published results in
  `docs/performance.md`.

### Verification and Quality

* Synthetic detector accuracy evaluation: added `evaluation/corpus.py`,
  `evaluation/run_accuracy.py`, `evaluation/baseline.json`, CI `accuracy` regression gate, and
  `docs/accuracy.md` with primary-source label citations (UIDAI Authentication API 2.5 / Circular
  No. 1 of 2018), same-author disclosure, and a separate `money_json_escaped` known-limit row.
* Real OpenTelemetry Collector integration test: added `tests/otel/collector-config.yaml`,
  `tests/otel/verify_collector.py`, and CI `otel-collector` job verifying OTLP HTTP export against
  digest-pinned `otel/opentelemetry-collector-contrib:0.166.0`.
* Continuous fuzzing: added Atheris detector fuzz target (`fuzz/fuzz_detectors.py`), hash-pinned
  `requirements/fuzz.txt`, and `.github/workflows/fuzz.yml` running 60 seconds on push to `main`
  and weekly schedule.
* Incremental equivalence tests: added `tests/test_incremental_equivalence.py` verifying
  byte-identical reports with and without incremental indexing across all 40 payment dispute
  fixtures, 2,000-span runs with planted violations, and roll-up/DAG edge cases.

### Documentation and Release

* Published MkDocs Material documentation site with auto-generated API reference (`mkdocstrings`)
  at https://sankaranainar-p.github.io/agent-invariant-eval/, built with `mkdocs build --strict` in
  CI and deployed via `.github/workflows/docs.yml`, with `tests/test_docs_examples.py` executing
  every Python code block in `docs/*.md`.
* Release workflow: `.github/workflows/release.yml` now extracts release notes directly from
  `CHANGELOG.md` with an `## Upgrade` section, creates a draft release with all assets, and
  publishes it via `gh release edit --draft=false` for GitHub immutable-release compatibility.

### Behavior changes

* None. Public API and verdicts are unchanged (verified byte-identical by
  `tests/test_incremental_equivalence.py`).

## 0.6.1 (2026-12-07)

### Security

* Signed releases and build provenance: `.github/workflows/release.yml` now builds once, computes
  `SHA256SUMS.txt`, signs `dist/*.whl` and `dist/*.tar.gz` with Sigstore (`*.sigstore.json`),
  generates GitHub SLSA build provenance attestations (`actions/attest-build-provenance`), and
  attaches all signatures and checksums to the GitHub release while keeping PyPI publishing gated
  behind maintainer approval of the `pypi` environment.
* Hash-pinned CI dependencies: added `requirements/ci.in`, `requirements/ci.txt`,
  `requirements/ci-langgraph.in`, and `requirements/ci-langgraph.txt` with SHA-256 hashes for
  Python 3.11 to 3.14; updated `ci.yml` and `release.yml` to install with
  `pip install --require-hashes` followed by `pip install --no-deps -e .`, and configured
  Dependabot to monitor both `/` and `/requirements`.

### Testing

* Added Hypothesis property-based tests (`tests/test_properties.py`) covering Luhn, Verhoeff,
  ABA routing checksums, monetary round-trip parsing, PAN/SSN/Aadhaar masking safety, and
  arbitrary-Unicode detector robustness, with a reproducible `ci` profile (`HYPOTHESIS_PROFILE=ci`).

### Documentation

* Added a "Verifying a release" section to `README.md` with `gh attestation verify` and
  `sigstore verify github` commands.

### Behavior changes

* None. Library behavior is unchanged (verified by running the full test suite across Python 3.11
  to 3.14).

## 0.6.0 (2026-12-07)

### Added

* `numeric_grounding`: added opt-in `authoritative_fields` (dot-separated paths per tool,
  supporting nested objects and lists of records) and `strict=True` (unlisted tools ground
  nothing). Missing configured paths fail closed with the missing field in evidence when the
  final output contains at least one monetary figure (parsed or unparseable); answers with no
  monetary figures pass.
* Policy fingerprinting: `EvalReport.policy` (`PolicySummary`, `InvariantPolicy`) and
  `InvariantRegistry.policy()` record the ordered invariants, sanitized constructor settings
  (summarizing secrets, keyword lists and regex patterns), and a stable SHA-256 `policy_hash`,
  exported on the root OpenTelemetry span as `agent_eval.policy_hash`.

### Fixed

* `numeric_grounding`: field-aware grounding no longer blocks answers that contain no monetary
  figures when a configured authoritative path is absent from a tool payload; `InvariantRegistry`
  caches the computed policy snapshot across calls when no invariants are added.

### Documentation

* Added "When checks run" stage timing table, "Using with an LLM judge" runnable example,
  "Field-aware grounding" section, policy fingerprinting documentation, and OpenSSF Scorecard
  badge to `README.md`.
* Added Contributor Covenant v2.1 `CODE_OF_CONDUCT.md`, `.github/pull_request_template.md`,
  and updated `CONTRIBUTING.md` with Code of Conduct and synthetic test data guidance.

### Security

* Added `.github/dependabot.yml` (weekly grouped minor/patch updates for `github-actions` and
  `pip`), CodeQL Python scanning (`.github/workflows/codeql.yml`), OpenSSF Scorecard
  (`.github/workflows/scorecard.yml`), and `pip-audit` dependency vulnerability checking in CI.
* Updated `SECURITY.md` supported versions table to `0.6.x` supported, `< 0.6.0` not supported.

### Behavior changes

* Defaults are unchanged when `authoritative_fields` is not set (verified directly against
  `assert_numeric_grounding()`: `authoritative_fields` defaults to empty and `strict` defaults to
  `False`, preserving full-payload numeric grounding).
* `EvalReport` gains an optional `policy` field (`PolicySummary | None`); this change is
  additive, so existing JSON consumers may see a new top-level `policy` key.

## 0.5.0 (2026-12-02)

### Added

* `no_pii`: added the `PiiDetector` protocol, `extra_detectors` and `disable` parameters on
  `find_pii()`, `mask_pii()` and `NoPII`, plus exported `Finding`, `BUILTIN_PII_KINDS`,
  `compile_context_pattern()` and `has_context_keyword()` for custom context-gated detectors.
  Custom detectors fail closed on exceptions or unmasked evidence; unknown kinds in `disable`
  raise `ValueError`.

### Changed

* Added Python 3.14 to the CI test matrix and package classifiers.

### Documentation

* Added Zenodo concept DOI badge (`10.5281/zenodo.24645029`) and Citing section to `README.md`,
  and updated `CITATION.cff` to use the concept DOI.

### Behavior changes

* None. Defaults are unchanged; the new parameters are opt-in.

## 0.4.0 (2026-11-29)

### Added

* `no_pii`: added Aadhaar (12-digit, first digit 2-9) and Virtual ID (`aadhaar_vid`, 16-digit)
  detection using the Verhoeff checksum (`verhoeff_valid`), with context gating
  (`require_aadhaar_context=True` by default for `aadhaar`, `aadhar`, `uidai`, `virtual id`,
  `vid`) and opt-in PDF/OCR line-wrap support (`allow_line_breaks=False`).
* `no_pii`: added `context_keywords` and `context_mode` (`"extend"` or `"replace"`) to
  `find_pii()`, `mask_pii()` and `NoPII` for custom SSN, routing number and Aadhaar/VID context
  keywords, matched case-insensitively with Unicode letter boundaries. Defaults are unchanged
  (#8, thanks @Aadithya-kl).
* Added tested LangGraph example (`examples/langgraph_agent/graph.py`), optional `[langgraph]`
  extra (`langgraph>=0.2`), integration tests (`tests/test_langgraph.py`), and a dedicated
  `langgraph` CI job.

### Fixed

* `pci_compliant`: catch card numbers immediately following a non-numeric period (such as
  `Paid.4111...`) while continuing to ignore decimal numbers (`0.4111...`).

### Security

* Pinned all GitHub Actions in `ci.yml` and `release.yml` to commit SHAs.
* Scoped `release.yml` write permissions (`contents: write`, `id-token: write`) to the
  `build-and-publish` job only, with top-level `permissions: {}`.

### Behavior changes

* `no_pii` now reports two new finding kinds: `"aadhaar"` and `"aadhaar_vid"`. With the default
  context gate (`require_aadhaar_context=True`) this only fires when an Aadhaar/VID keyword
  appears within 40 characters before a Verhoeff-valid number, but runs that passed on 0.3.x can
  now be blocked. To opt out of Aadhaar and VID detection while keeping all other `no_pii` checks
  active, pass `assert_no_pii(context_keywords={"aadhaar": []}, context_mode="replace")` (with
  the default `require_aadhaar_context=True`).

## 0.3.2

* Added real Jaeger OpenTelemetry trace screenshot (`docs/assets/jaeger-trace.png`) linked with
  an absolute URL so it renders on both GitHub and PyPI.

## 0.3.1

* Documentation & metadata polish for PyPI: updated README with `pip install agent-invariant-eval`,
  PyPI badge, cleaned tagline formatting, and added ORCID to `CITATION.cff`.

## 0.3.0

### Runtime and telemetry

* **Pre-execution span input gate.** `EvaluationSession._open()` now evaluates `Stage.SPAN`
  invariants on `span.input` before yielding control to the `with` block, blocking tool side
  effects on non-compliant inputs. `_close()` skips re-scanning unchanged pre-checked inputs so
  scanning stays linear.
* **Cycle guards and callback isolation.** `flatten_text()` and `collect_numbers()` guard against
  self-referential containers. `on_report` callback errors are logged without breaking verdicts.
* **Context & OTel fixes.** Cross-context `EvaluationSession.__exit__` no longer clobbers an outer
  session. `TelemetryEmitter` supports `with TelemetryEmitter(...) as emitter:` and exports
  `gen_ai.usage.output_tokens` on tool spans even when `input_tokens == 0`.

### Compliance

* **Known secret prefixes.** `find_pii()` detects AWS (`AKIA`/`ASIA`), GitHub (`gh[pousr]_`,
  `github_pat_`), Stripe (`sk_live_`/`rk_live_`/`sk_test_`/`rk_test_`), Anthropic (`sk-ant-`),
  OpenAI (`sk-proj-`), Google (`AIza`), and Slack (`xox[baprs]-`) credentials regardless of
  length, without duplicating `high_entropy_secret` findings.
* **Allowlists and BIN filtering.** Added `allowed_domains` (matching exact domains and
  subdomains) to `NoPII` and `mask_pii()`, `ignore_keys` to `NoPII` and `PCICompliant`,
  `require_known_bin` to `PCICompliant`, `find_pci()`, and `mask_pci()`, plus CLI flags
  `--allowed-domain` and `--require-known-bin` on `agent-eval scan`.
* **Fixed PAN false positives on decimals.** `_PAN_CANDIDATE` now ignores fractional parts of
  decimal numbers (`0.8475...`), epoch timestamps (`1700000123.456789`), large amounts, and OIDs,
  accepting dot separators only in strict `4.4.4.4` card grouping (`4111.1111.1111.1111`).

### Packaging and CI

* **Python 3.11+ support.** Replaced PEP 695 generics in `find_cycle` with `TypeVar`.
* **Optional extras.** Moved `typer` to `[cli]` and `opentelemetry-exporter-otlp-proto-http` to
  `[otlp]` (with `[all]` and `[dev]`).
* **CI, security & release workflows.** Added GitHub Actions CI (`permissions: contents: read`,
  `ruff`, `mypy --strict`, `pytest --cov` with 90% floor, `run_eval.py`, `python -m build` across
  Python 3.11–3.13), `SECURITY.md`, `CONTRIBUTING.md`, `CITATION.cff`, issue templates, and PyPI
  Trusted Publishing release workflow with tag-vs-version verification.

## 0.2.0

Addresses an external review of 0.1.0. Behaviour changes are marked **changed**.

### Runtime and concurrency

* Open span stack is now context local (`contextvars`). Parallel branches under
  `asyncio.gather`, `TaskGroup` and `to_thread` attach to the correct parent. Recording and
  checks are serialised by a lock, so threads can record safely with an explicit `parent_id`.
* PII and PCI scanning is incremental. A span boundary scans only the span that closed
  (`BaseInvariant.check_span`). The output stage still scans everything once.
* `@evaluate_agent` supports generator and async generator agents with `stream="buffer"`
  (default, fail closed) and `stream="passthrough"`. A plain function that returns a generator
  or coroutine object now fails closed with a `TypeError`.
* `wrapped.with_report(...)` returns `(result, report)` and is race free. `last_report` stays
  as a single threaded convenience.

### Invariants

* **changed** `numeric_grounding`: numbers inside ids, dates and times in tool strings no
  longer ground a figure. New `ground_from_strings` option. More currencies (symbols, ISO
  codes in upper case, Indian digit grouping).
* **changed** `no_pii`: a bare nine digit number is a routing number only with a routing
  keyword and a valid ABA checksum. `require_routing_context=False` restores checksum only.
  Context keywords now match keys such as `routing_number` and `ssn_number`.
* **changed** `no_context_bloat`: baseline floored at `min_baseline_tokens` (500).
* **changed** `no_swallowed_tool_failures`: the default acknowledgement pattern accepts
  inability phrases only. Apologies and bare words such as "error" no longer count. New
  `allow_acknowledgement` option.
* **changed** `no_routing_loops`: counts repeated directed handoffs (`max_edge_repeats`, default
  1). `max_visits_per_agent` is now optional and off by default. Hub and spoke supervisors pass.
* **changed** Token totals deduplicate rolled up parent usage
  (`Trajectory.token_attribution()`). SLA budgets, context bloat and costs use it.

### Telemetry, benchmark, CLI

* OTel trace and span ids now equal the trajectory ids. Every child span carries
  `agent_eval.span_id`, and `agent_eval.violations` when an invariant failed on it.
  **changed** root attribute `gen_ai.conversation.id` replaced by `agent_eval.trace_id`
  (a trace id is not a conversation id).
* `FrontierRunner` accepts async agents, `max_concurrency`, and `await runner.arun(...)`.
* `ModelConfig.pricing` prices each span by its model for mixed model runs.
* `agent-eval benchmark --models` accepts a JSON file or `module:attribute`. Added
  `--max-concurrency`. `examples/payment_dispute_agent/models.json` is now shipped.
* CLI tests added.

### Follow up fixes

* Abandoning a `passthrough` stream early evaluates the partial output instead of recording an
  agent crash.
* Token roll up is detected per side (input and output), which can only over count.
* Stricter digit grouping. Money in an unsupported number format (`€12,50`, `1.234,56 EUR`)
  now fails `numeric_grounding` as an unparseable figure instead of being skipped.

## 0.1.0

Initial release.
