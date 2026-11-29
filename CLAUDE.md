# GrainGrowth: rules for agents

## One git worktree per agent

Several Claude sessions work in this repository at the same time. Every agent works in its
own git worktree on its own branch, never in the main checkout
(`/Users/sfli/Research/GrainGrowth`, branch `main`), which belongs to the owner.

- Create it from the main checkout:
  `git worktree add -b <branch> .worktrees/<branch> main` (`.worktrees/` is in
  `.git/info/exclude`). In the Claude app, prefer the Worktree option when the session starts.
- Large inputs are not committed (`data/`, `deps/`, `build/`, `runs/`). Link them read-only
  from the main checkout instead of copying, for example
  `ln -s /Users/sfli/Research/GrainGrowth/data data` and the same for `deps`; write your own
  outputs under your worktree's `runs/`.
- Do not edit, commit, stash, reset or switch branches in the main checkout or in another
  agent's worktree. Merges into `main` happen only on the owner's word.
- Shared state files (`docs/autoresearch/*.md`, `SHMEM_PENDING.md`) are changed on your branch
  and merged; if two branches touch the same file, say so in your report.
