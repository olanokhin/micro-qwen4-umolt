# ADR-038. Commits point to ADRs, ADRs list no commit hashes

- **Status:** accepted
- **Date:** 2026-12-12
- **Decided by:** the author
- **Links:** builds on ADR-001
- **Branches:** links both ways, the ADR lists the hashes (control, ADR-001); **only the commit carries `ADR: NNN` (chosen)**

## Context

ADR-001 linked the decisions and the code both ways: a commit carried the line `ADR: NNN`, and the ADR listed the
short hashes of its commits. The repository goes public with its history rewritten (the working plan and the local
paths are removed), which changes every hash. The hashes in the ADRs would have to be replaced again, and the commit
that replaces them gets a new hash of its own: the list is never complete.

## Decision

Only the commit points to the decision. A commit that records a decision or a result carries the line `ADR: NNN` in
its message; all commits of one decision: `git log --grep='ADR: .*NNN'`. The ADRs keep the scripts, the runs and the
logs in their "Data" section and no commit hashes; the hashes listed before this ADR were removed.

## Consequences

- Rewriting the history (as on 2026-12-01 and for the public repository) no longer touches the ADRs: `git filter-repo`
  keeps the commit messages.
- The ADRs no longer show which commit recorded a number; `git log --grep` gives it.

## Data

- Scripts: `scripts/adr_tree.py`
