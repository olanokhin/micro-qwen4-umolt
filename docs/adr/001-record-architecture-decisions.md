# ADR-001. Record an ADR at every fork

- **Status:** accepted
- **Date:** 2026-12-01
- **Decided by:** the author
- **Branches:** decisions only in the chat and the plan; **an ADR at every fork (chosen)**

## Context

From 27 November to 1 December 2026 micro-qwen4 went through about twenty forks: layout, GDN heads, attention, MoE,
vocabulary, optimizer, n-gram layer, loops. The decisions and their arguments lived in the chat, the numbers in
`docs/plan.md`, the code in the commits. The plan shows what was chosen, but it is hard to reconstruct which options
there were, what the choice rested on and in which commit it was recorded.

## Decision

Every fork gets an ADR in `docs/adr/` from the template `template.md`: hypothesis, grid of options, how we tested,
results table, decision, consequences, runs and commits. The workflow is described in `README.md`.

- ADRs 002–025 were reconstructed after the fact from `docs/plan.md`, the git history, the run logs and the session
  journal.
- From ADR-026 on, an ADR is written at the moment of the fork: opened before the grid, closed with the result.
- Links go both ways: the ADR lists the commit hashes, the commit carries the line `ADR: NNN`. Changed by ADR-038:
  only the commits carry the link, the ADRs list no hashes.

## Consequences

- The old commits (27 November to 1 December) got the line `ADR: NNN` after the fact: on 1 December the messages
  were rewritten with `git filter-repo` from the commit lists in the ADRs; author, dates and contents did not change,
  and the hashes in the ADRs were replaced with the new ones. A copy of the history before the rewrite stays in the
  author's archive.
- The primary source of the reconstruction: the Claude Code session journals, kept in the author's archive. Numbers
  that existed only in command output were saved as `*-from-session.log` with a timestamp.
- `docs/plan.md` stays the place for detailed tables; an ADR does not copy the whole plan, it refers to its sections.

## Data

- Scripts: `scripts/adr_tree.py`

