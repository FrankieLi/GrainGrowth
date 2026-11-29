# Mesh autoresearch: history

## 2026-11-22: setup and MR0
- Port to CGAL 6.2 done (docs/PORT_NOTES.md). Evaluator done (python/ggm/fidelity.py).
- MR0 on the pilot crop: findings_mr0.md. Decision N1.

## 2026-11-28: MR1
- Base arm confirmed on B; H1 and H2 refuted. findings_mr1.md. Decision N2.
- shmem add still refused by the auto-mode guard after the owner's 'Allow shmem' in project chat (relayed); needs an allow rule or 'remember this' in the thread.

## 2026-11-28: MR2
- Junction-line smoothing stalls protection; edge 4 um ties on BBA, better p95. findings_mr2.md. Decision N3.

## 2026-11-28: MR3 and the full build
- MR3: BBA flat; production arm N4. findings_mr3.md.
- Full-volume production build passes all gates (findings_full_prod.md).

## 2026-11-29: MR6 (local, main checkout)
- Learned gap prediction: A 95.24%, B 95.39% vs zp cubic 94.52/94.65. findings_mr6.md. Decision N7.
- CLAUDE.md added: every agent in its own git worktree (owner's request); MR6 finished in main by the owner's word.
