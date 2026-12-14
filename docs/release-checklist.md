# Release and baseline evidence

Copy this file to `release-evidence.md` outside the checkout for each candidate.
Publish the completed record with the release or benchmark report. This template
contains no results. Use `verified` only after reviewing the linked evidence for
the **same commit, configuration and platform**. Mark a failed check `failed`,
keep missing or skipped checks `unverified`, and link failures too.

| Gate | Status | Evidence URL |
| --- | --- | --- |
| Revision | unverified | — |
| Setup | unverified | — |
| Runtime | unverified | — |
| CI | unverified | — |
| Evaluation | unverified | — |
| Limitations | unverified | — |

Use one permanent HTTPS link per gate. A link can point to an index of artifacts
with checksums. Remove credentials and private paths before publishing logs.

## What to attach

1. **Revision.** Record the candidate tag, full commit SHA, UTC date, reviewer,
   supported platforms and exact claim. Link the source and versioned task contract.
2. **Setup.** From a fresh checkout without a pre-existing virtual environment,
   follow `docs/development.md`. Save the commands, output and exit
   codes. An import check alone cannot establish that the simulation works.
3. **Runtime.** Record the OS and image version, CPU model and core count, RAM,
   actual device, Python and uv versions, lockfile digest and installed packages.
   Include thread limits and any rendering backend used.
4. **CI.** Link a passing CPU checks run for the exact SHA with installation,
   formatting, lint, imports, headless MuJoCo stepping and the full test suite.
   Review skips and reruns. A green run on a different revision does not qualify.
5. **Evaluation.** Attach the fixed-seed evidence below. Leave this gate
   unverified while the required training or evaluation tools are unavailable.
6. **Limitations.** List known failures, unsupported hosts, untested features,
   reproducibility differences and related issues. Include separate verification
   for any claimed renderer, viewer or GPU support.

## Clean CPU check

Run from the repository root on Linux with Python 3.12 and uv 0.13.13.
Capture the terminal log outside the checkout. Stop at the first failure.

```bash
(
  set -eu
  unset DISPLAY
  export CUDA_VISIBLE_DEVICES=''
  git rev-parse HEAD
  tree_status=$(git status --porcelain)
  if [[ -n $tree_status || -e .venv ]]; then
    echo "Fresh checkout required" >&2
    exit 1
  fi
  uv --version
  sha256sum uv.lock
  uv sync --locked --python 3.12 --extra sim --extra train --extra dev
  .venv/bin/python -VV
  uv pip freeze --python .venv/bin/python
  .venv/bin/ruff format --check .
  .venv/bin/ruff check .
  .venv/bin/python -m pytest -q
)
```

## Fixed-seed evidence

- Before running, freeze the training seed list, held-out scenario IDs and reset
  seeds, interaction budget, checkpoint selection rule, success criteria and
  numerical tolerances. Separate training and evaluation scenarios.
- Link the exact commands, resolved configuration, checkpoint hashes and raw
  episode records. Include outcomes, touchdown metrics with units and failures.
  Report all attempted runs, including timeouts, crashes and missing results.
- Show successes and episode counts per training seed, then summarize across
  independent training seeds. State the uncertainty method and sample size.
  Repeat a fixed checkpoint and seed on a clean host and report any differences
  against the declared tolerances.

## Decision

Claim support only when all six gates are verified. Record any blockers,
link follow-up issues and mark the candidate unverified until resolved. Preserve
the evidence for each SHA when the candidate changes.

The following optional check flags missing entries in the copied table. Use
plain URLs and preserve the table format. Run it beside `release-evidence.md`.
Reviewers still need to open each link and verify its contents.

```bash
(
  for gate in Revision Setup Runtime CI Evaluation Limitations; do
    row=$(grep -F "| $gate |" release-evidence.md) || row=
    pattern="^[|] $gate [|] verified [|] https://[^[:space:]|]+ [|]$"
    if ! [[ $row =~ $pattern ]]; then
      echo "$gate needs exactly one verified evidence link" >&2
      exit 1
    fi
  done
)
```
