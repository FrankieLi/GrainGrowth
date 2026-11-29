# Mesh autoresearch: decisions

| id | date | decision | where |
|---|---|---|---|
| D-20261122-N0 | 2026-11-22 | Fidelity metric = held-out boundary-band accuracy with gates G1 to G4; test beds A (tune) and B (confirm). Proposed; needs the owner's approval of PLAN.md | PLAN.md |
| D-20261122-N1 | 2026-11-22 | MR1 base arm: default + `--facet-topology 2` + `--facet-distance 0.001`; repeat MR0 on bed A first. Yours to overrule | findings_mr0.md |
| D-20261128-N2 | 2026-11-28 | Base arm (topology 2, facet distance 1 um) confirmed on bed B (92.39% vs 92.18%); it is the MR2 reference; MR1 combined arm dropped (H1, H2 both lost). Yours to overrule | findings_mr1.md |
| D-20261128-N3 | 2026-11-28 | Reference arm stays base; full builds add --edge-size 0.004 (p95 3.5->3.3 um, BBA tie); polyline smoothing moved to MR4 (protection stalls). Yours to overrule | findings_mr2.md |
| D-20261128-N4 | 2026-11-28 | Production arm: topology 2, facet distance 1 um, facet size 4 um, edge size 4 um, perturb 60 s, exude 60 s. BBA flat across MR3 (92.06-92.32%); knobs used up. Yours to overrule | findings_mr3.md |
| D-20261128-N5 | 2026-11-28 | Adopt MR4 'zp cubic' (python/ggm/zpredict.py: predicted layer in each gap from blurred, clipped signed distances, four-layer cubic in z; then base arm) as the reference for held-out builds: bed A 94.52% (verified by re-evaluation) vs 92.21%, bed B 94.65% vs 92.39%, gates pass. Checked: reads only the seen layers. Full builds: test zp as 4 um -> 2 um upsampling with the production arm. Yours to overrule | findings_mr4.md |
| D-20261128-N6 | 2026-11-28 | Full builds keep the plain production arm: zp 2 um upsampling loses 2 grains (G1 fails), Jaccard 0.975 vs 0.990, 41 split grains. zp stays the reference for held-out (8 um gap) builds only. Yours to overrule | findings_full_prod.md |
| D-20261129-N7 | 2026-11-29 | Adopt MR6 'zl quad' (scripts/autoresearch/mr6/zlearn.py: learned quadratic softmax score over 5 candidate grains from 3 field scales + confidence, trained only outside the A/B x-y crop) as the reference for held-out builds: bed A 95.24% vs zp cubic 94.52%, bed B 95.39% vs 94.65%, gates pass, split grains 10->6 on A. Full builds stay plain (N6). Yours to overrule | findings_mr6.md |
