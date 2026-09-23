# General Coding Philosophy

- **Language**: English for code, comments, and documentation
- **Modify only what's relevant**: only change code related to the task, even if
  you spot other potential improvements
- **Readable over clever**: prefer clear code to ultra-concise code
- **Understand the task**: distinguish prompts calling for code from prompts
  calling for explanation

# Repo Workflow

- Single long-lived branch **`master`** on `origin` (GitHub). Committing
  directly to `master` is the norm — no mandatory feature-branch / PR flow.
- Merge commits are fine when a branch is used; linear history is not required.
- Commit and push only when explicitly asked (see Commit Policy).

# Commit Policy

**You are NOT allowed to create commits unless EXPLICITLY instructed to do so.**
Never commit at the end of a task on your own initiative — wait for a direct
instruction. Never amend an existing commit unless explicitly asked.

A composite instruction like "commit X, then do Y" authorizes the commit for X
only. Y still needs its own explicit commit instruction.

## Subject line

Conventional commits, two flavors:

- `feat(scope): subject` for new features, `fix(scope): subject` for bug fixes
- `scope: subject` (bare scope, no `refactor`/`chore`/etc.) for refactors,
  cleanups, renames, deletions, doc tweaks — the dominant style

`scope` is the affected subpackage or filename (multi-word is fine); omit it
only for genuinely project-wide changes. Imperative mood, no trailing period, ≤
70 characters when possible.

## Body

Optional — omit when the subject is self-explanatory (e.g. "drop unused X").
When present, explain _why_; the diff already shows _what_. Present tense, no
markdown headers, wrap around 72 characters.

## Splitting work into logical commits

When asked for "commits" (plural) or "logical commits", split the working tree
into one focused commit per concern. Each commit should touch a single
subpackage or concept and be independently revertible. Files sharing a purpose
belong together — a "move X from A to B" commit spans A, B, and its callers.
Deletions, moves, and refactors are usually separate commits even when they sit
in the same working tree.

## Staging

- Leave unrelated modifications you didn't make alone — they're someone else's
  in-progress work
- Never stage untracked files (notebooks, secrets, generated archives,
  hand-edited one-off scripts) unless explicitly asked
- Auto-formatting from `make` on a file you touched is fine to include; don't
  sweep formatting churn from unrelated files into your commit
