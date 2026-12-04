# T3b findings: frozen pipeline scored on the Anneal0-seeded states

Branch `feature/boundary-motion-t3b`. **Status: not passed as written.**
- (b1) runnable: met. The memory refactor is bit-identical to e2a86c9 on T2 placement 12 and
  H1 placement 13. The seed-61 smoke test completed under the 900 s mesher timeout with a peak
  of 1.6 GB per process. At full volume every M1c placement ran, with peaks of 2.5 to 3.3 GB.
- (b2) A fails. Class M is -11.0 / -11.5 / -11.3% against truth-fit (twin / low angle /
  general; band 10%). The twin ratio (+0.3%, band 20%) and the low-angle ratio (-0.2%,
  band 10%) pass.
- (b3) B fails on one item: low-angle absolute is -11.5%. Twin -9.5%, general -8.3%, twin
  ratio -1.3% and low-angle ratio -3.5% are inside their bands.
- (b4) C null passes. Ratios classed by A's labels are -2.3% (twin) and -2.8% (low angle)
  against C's own truth-fit ratios (band 10%).
- (b5) D6, informational: the median (k_est - k_true) / assigned is +1.1 / +1.6 / +1.8%
  (A / B / C), within 10%.
- The grades come from a post hoc wrapper, because the frozen grader stops on its own truth
  reproduction check (see Grading below). The wrapper changes no truth, estimate or band.

Decisions D-20261130-N147 to N151. First measurement 2026-12-03 15:34:30 -0800 at 28d13bd.
Wall time about 2 h 08 min (14:58 to 17:06), at most 6 cores.

## Setup

- States: the T3a Anneal0-seeded states A, B and C, at 2 um fine and 4 um measured.
  - A and B are two realizations of the T2 class model.
  - C is a geometric null: A's orientations with no class dependence, classed with A's labels.
- Truth: the simulation's own truth-fit slope m_fit for each class. It is a weighted least
  squares fit of v on kappa through the origin, with area weights, valid fraction >= 0.2 and
  area >= 64 um^2.
  - Main window: states 1-5 (intervals 2-5), graded.
  - Start window: states 0-1, reported only.
- Estimate: the unchanged M1c headline (`rc_hom_broad`, mesh piece-ray displacement, area
  weights) on the window's rows. It is pooled over placements 1 (0,0,0), 2 (1,1,1) and
  3 (1,0,1), which are fine-voxel parities of the 4 um grid.
- D6: the frozen MacPherson-Srolovitz grain rates. Grains touching label 0 are wall grains.
- Phase 1 commits, all made before any measurement:
  - d7c5262: D1 gradients on padded grain boxes.
  - 811a44b: mesh Gaussian smoothing face by face. The global smoothing operator took 3 GB on
    a smoke state; doing it face by face cut the smoke peak from 4.7 to 1.7 GB.
  - fc30271: wrapper, placements and mesher timeout.
  - 28d13bd: grader, frozen config and smoke summary.
- M1c: A, B and C each used placements 1-3, with no failures. Each placement took 13 to
  16 min. Mesher calls took 78 s at state 0 and 28 s at state 5.
- D6:
  - On A, placements 1-3 hit the 900 s mesher timeout at state 0 (seeds 8100-8300). Spares 4
    and 5 were used; their state-0 calls took 232 s.
  - B and C used placements 1-3, with state-0 calls of 84-110 s.
  - While A's D6 ran, the machine also carried the truth check and the B analysis. That may
    explain the slow state-0 calls; load-slowing past 900 s is not excluded. The cause is
    undetermined. The killed meshers peaked at 1.6-1.8 GB, below completed calls (2.3 GB).

## Main window (graded; `results/t3b_grades.csv`)

| | twin | low angle | general | twin ratio | LA ratio |
|---|---|---|---|---|---|
| A estimate | 0.4218 | 0.5913 | 0.9160 | 0.4605 | 0.6456 |
| A truth-fit | 0.4741 | 0.6684 | 1.0327 | 0.4591 | 0.6472 |
| A error | **-11.0%** | **-11.5%** | **-11.3%** | +0.3% | -0.2% |
| A 95% interval | -13.1, -8.9 | -13.8, -8.7 | -12.5, -10.3 | -2.4, +3.1 | -2.9, +3.1 |
| B estimate | 0.4255 | 0.5852 | 0.9987 | 0.4260 | 0.5860 |
| B truth-fit | 0.4700 | 0.6609 | 1.0888 | 0.4316 | 0.6070 |
| B error | -9.5% | **-11.5%** | -8.3% | -1.3% | -3.5% |
| C estimate | 1.0185 | 1.0315 | 1.0343 | 0.9847 | 0.9973 |
| C truth-fit | 1.1114 | 1.1320 | 1.1030 | 1.0076 | 1.0262 |
| C error | -8.4% | -8.9% | -6.2% | -2.3% | -2.8% |
| band | 10% | 10% | 10% | 20% (C 10%) | 10% |

Values are um^2/min. Bold items fail. C's absolute values are reported, not graded.

Sample sizes:
- Truth fits: 10,486 faces (A), 10,328 (B) and 10,235 (C).
- Estimates: 9,924, 9,496 and 9,070 rows per placement.

What the table shows:
- The class ratios hold in all three states. The common slope does not: every class in A and B
  is 8 to 12% slow, and C is 6 to 9% slow.
- The truth-fit itself is 3 to 11% above the assigned mobilities (A +5.4 / +11.4 / +3.3%,
  B +4.4 / +10.2 / +8.9%). Against assigned, the estimate is -6.3 / -1.4 / -8.4% (A) and
  -5.4 / -2.5 / -0.1% (B).
- Matched-row truth is the truth at the estimator's own rows. It is 4 to 6% below the
  read-back fit. Against it the headline is -7.4 / -6.0 / -7.0% (A) and -5.3 / -6.0 / -4.8%
  (B).
- Decomposition (from the independent review, post hoc):
  - Row selection is about 0 +- 2%: the read-back definition refitted on the estimator's own
    rows lands within +0.5 / -2.3 / -1.1% (A), -0.6 / +1.4 / +1.3% (B), +1.1 / +1.1 / +0.5% (C)
    of the full read-back fit.
  - 4-6% is the truth definition: interval displacement over dt (matched rows) against the 50-min
    rate-window velocity (read-back). On the same faces the instantaneous slope at the end of an
    interval is about 8-10% above the slope at its start.
  - 3-7% is the curvature model: the headline arm on truth curvature reads +3.0 / +0.8 / -0.3%
    (A), +1.5 / +0.8 / -0.5% (B), -0.5 / -1.3 / -0.5% (C) against matched rows, so displacement
    is within +-3% and the shortfall is `rc_hom_broad` on the calibrated rim curvature. On T2 the
    same model error was class-dependent (about -9 / +1 / +8%); here it is nearly uniform.
- Reference change: M1c and H1 were judged against matched-row truth (the N139 bands come from
  that reference). Against the read-back fit, M1c read -22 / -12 / -9% on T2 and -13 / -15 / -20%
  on H1. The T3b PLAN (N146) carried the N139 bands onto the read-back fit, which sits 4-6% above
  matched truth here. Against matched rows, A and B are -4.8 to -7.4%, inside +-10%.
- The bias is not fully common: A/C general is -5.4% (A general -11.3% against C -6.2%), so it
  varies by about +-3% across realizations.
- M1c's own clause (g) (truth displacement, same model) gives -10.5 / -6.8 / -6.8% (A) and
  -5.8 / -6.6 / -4.8% (B).
- A/C class ratios, reported only: estimate over truth is -2.9% (twin), -2.9% (low angle) and
  -5.4% (general).

## Start window (states 0-1, reported)

| | twin | low angle | general | twin ratio | LA ratio |
|---|---|---|---|---|---|
| A error | -6.6% | -6.6% | -10.7% | +4.6% | +4.5% |
| B error | -5.0% | -2.2% | -5.7% | +0.8% | +3.7% |
| C error | -8.5% | -8.9% | -4.3% | -4.4% | -4.8% |

## D6 (informational; `results/t3b_<tag>_d6_summary.json`)

| | grains (D ok) | median / assigned | RMS / assigned | rel median | within 15% |
|---|---|---|---|---|---|
| A main | 148 | +1.1% | 5.4% | +1.5% | 95.5% |
| B main | 159 | +1.6% | 6.4% | +1.7% | 97.3% |
| C main | 154 | +1.8% | 5.5% | +1.7% | 98.9% |

## Cheap truth check (`results/t3b_truthcheck.json`)

- Method: the T3a refinement sub-box was rerun at 1 um.
  - The rerun reproduces T3a exactly (grains 174 / 105 / 83, faces 849 / 480 / 375).
  - Each state was coarsened 2x2x2 to 2 um and re-measured with the T2 snapshot measurement.
  - Run time 21.6 min on 2 workers, peak 3.9 GB.
- 2 um against 1 um on the same trajectory:
  - curvature: relative RMS 16 / 14 / 11%, bias -4.5 / -2.2 / -2.3% (states 0 / 1 / 2);
  - area: relative RMS 0.7-0.8%;
  - displacement (swept volume): relative RMS 3.2 / 2.4%, bias +1.4 / +0.75%.
- Class slope of the 1 um truth velocity on 2 um curvature against 1 um curvature, on faces
  valid on both grids (263 of 737 at state 0, 226 of 448 at state 1):
  - twin 1.017 / 1.002 / 0.992;
  - low angle 0.98 / 0.95 / 1.00 (10-12 faces);
  - general 0.993 / 1.007 / 1.002.
- Conclusion: on that subset, measuring curvature on the 2 um grid barely moves m_fit; the -2 to
  -4.5% curvature bias may partly cancel against noise attenuation. States 0-2 are
  start-affected. Velocity was not re-measured, so the rate-window definition (the actual 4-6%
  contributor) is untested, and "T3a's velocity gap is mostly trajectory divergence" is an
  inference.
- Method check: the 1 um re-measurement against the state's own truth gives curvature 6-8%
  RMS and displacement 10-15% RMS. The displacement figure compares swept volume with the
  simulator's own displacement, so it checks the method, not the truth.

## Grading

- The frozen `grade_t3b.py` requires the main-window truth fit of A and B to reproduce
  `t3a_<tag>_mobility.csv` to 1e-6 relative with equal face counts. As written it exits:
  - A has one more general face (8,617 against 8,616), m_fit 1.0e-5 relative. Four faces of
    states 1-2 have a stored valid fraction of exactly 0.2, the threshold, because
    `np.round(valid_frac, 4)` in `t2/run.py` rounds the stored value; the net difference is one
    face.
  - B differs by 4.5e-6, which is the CSV's 6-digit rounding.
- `grade_t3b_posthoc.py` was written after the first measurement. It runs the frozen grader
  with only that check relaxed (2e-5 relative, 1 face).
  - The actual deviations are recorded under `truth_csv_check`.
  - The summary is labelled `post_hoc`.
- No grader or config edit was made after 15:34:30.
- No displacement estimators are ranked by a velocity-curvature statistic here.

## Limits

- Each state has three placements, all parities of one 4 um grid. Their spread is therefore a
  lower bound on the reconstruction spread.
- The truth is the 2 um simulation's own fit, which is already 3-11% above assigned. The truth
  check finds little curvature-measurement bias at 2 um, but only on a sub-box and over two
  intervals.
- The common slow bias is decomposed only post hoc (review): row selection about 0 +- 2%,
  truth definition 4-6%, curvature model 3-7%. No interval or test backs the split yet.
- D6 on A rests on spares 4 and 5. The cause of the three state-0 mesher hangs is not known.
- Low-angle classes have 456-741 truth faces in A and B, but only 10-12 per state in the truth
  check.
- Two duplicate background launches occurred: a second truth check, and a second D6 launcher
  that ran the D6 measurement. Neither changed a reported number. The duplicate truth check
  was killed, and the chain's own D6 step was stopped before it started.

## Reproduce

Not committed: `runs/t3b/d6_truth_runner.py` precomputed `d6_truth.pkl` with the frozen
`truth_task` (15:38), which `cmd_d6` reuses; `runs/t3b/chain.sh` and `chain2.sh` sequenced the
steps below.

```
uv run --group dev python -W ignore scripts/boundary_motion/t3b/bitid_t3b.py
uv run --group dev python -W ignore scripts/boundary_motion/t3b/smoke_run_t3b.py
for t in A B C; do
  uv run --group dev python -W ignore scripts/boundary_motion/t3b/measure_t3b.py --tag $t --arm m1c
  for w in main start; do
    uv run --group dev python -W ignore scripts/boundary_motion/t3b/analyse_t3b.py m1c --tag $t --window $w
  done
done
for t in A B C; do uv run --group dev python -W ignore scripts/boundary_motion/t3b/measure_t3b.py --tag $t --arm d6; done
for t in A B C; do uv run --group dev python -W ignore scripts/boundary_motion/t3b/analyse_t3b.py d6 --tag $t; done
uv run --group dev python -W ignore scripts/boundary_motion/t3b/truth_check_t3b.py --workers 2
uv run --group dev python -W ignore scripts/boundary_motion/t3b/grade_t3b.py          # exits (check)
uv run --group dev python -W ignore scripts/boundary_motion/t3b/grade_t3b_posthoc.py
```

Run directories: `runs/t3b/{A,B,C,smoke,smoke_timing,truthcheck,logs}`.

## Corrections from the independent review

- The "half row selection, half estimator" reading was wrong: row selection is about 0 +- 2%,
  the truth definition 4-6%, the curvature model 3-7%.
- The T2/H1 "within 2-8%" was against matched-row truth; T3b's bands moved to the read-back
  fit. Against matched rows A and B are -4.8 to -7.4%.
- Truth check: face subset stated; velocity not re-measured.
- Mesher hangs: cause undetermined; load-slowing not excluded.
- Threshold faces: four faces at stored valid fraction 0.2 (rounding), net one face.
- Reproduce: the uncommitted D6 truth precompute and chain scripts named.
