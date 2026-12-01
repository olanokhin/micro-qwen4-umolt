# ADR-NNN. Short name of the decision

- **Status:** accepted | rejected | superseded by ADR-NNN | proposed (waiting for ...)
- **Date:** YYYY-MM-DD
- **Decided by:** the author | the selection threshold | the author, on Claude's proposal
- **Links:** builds on ADR-NNN, ADR-NNN; supersedes ADR-NNN; superseded by ADR-NNN
- **Branches:** A1 (control); A2; **A3 (chosen)**; A4
- **Plan section:** `docs/plan.md`, V5 (if any)

`scripts/adr_tree.py` reads the "Links" and "Branches" lines to build the decision tree, so keep them in this form.
"Links" holds only ADR-NNN numbers; leave out the empty parts. "Branches" lists the options separated by semicolons,
the chosen one (or ones) in bold with "(chosen)"; if everything was rejected, the control branch is the chosen one.

## Context

What was known before the fork and why the question came up. The constraints (board, memory, training speed).

## Hypothesis

One or two sentences: what we expected and why (a paper, earlier experience, an estimate).

## Options

| Option | What changes |
|---|---|
| A1 (control) | ... |
| A2 | ... |

## How we tested

The base (layout, optimizer, tokens, seeds), the selection threshold, the grid script, where the runs are.

## Results

| Option | bpb | vs control | tok/s on the board | Run |
|---|---|---|---|---|
| A1 | 0.0000 | | | `runs/...` |

What the curve shows beyond the final number (plateau, LR decay), if it affected the decision.

## Decision

What we chose and the one main reason. If the author decided, the author's argument in short.

## Consequences

What this changes next: which grids run on this base, what is closed and not rechecked, what risk remains.

## Data and commits

- Scripts: `scripts/...`
- Runs and logs: `runs/...`, `experiments/...`
- Commits: `abc1234` grid code; `def5678` result; `0123abc` decision
