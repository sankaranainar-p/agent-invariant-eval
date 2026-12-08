# Verifying a release

Every release starting with `v0.6.1` attaches Sigstore signature bundles (`*.sigstore.json`),
`SHA256SUMS.txt`, and GitHub SLSA build provenance attestations for the built wheel and source
archive.

## Verify with GitHub CLI (SLSA build provenance)

```bash
gh attestation verify agent_invariant_eval-<version>-py3-none-any.whl \
  --repo sankaranainar-p/agent-invariant-eval
```

## Verify with Sigstore

```bash
pip install sigstore
sigstore verify github \
  --bundle agent_invariant_eval-<version>-py3-none-any.whl.sigstore.json \
  --cert-identity "https://github.com/sankaranainar-p/agent-invariant-eval/.github/workflows/release.yml@refs/tags/v<version>" \
  --repository sankaranainar-p/agent-invariant-eval \
  agent_invariant_eval-<version>-py3-none-any.whl
```

## Verify SHA-256 checksums

```bash
shasum -a 256 -c SHA256SUMS.txt
```
