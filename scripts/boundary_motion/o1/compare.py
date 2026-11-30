"""O1: triangle-level segmentation with old and fixed group, then compare label volumes.

Runs ggm.segment_tri.segment_triangles (as scripts/autoresearch/mr5/v1_compare.py does, but
writing under runs/o1, never data/) with the old and the fixed misorientation, then compares:
voxel level old/new vs data/anneal0_4um.npz, triangle level old/new vs
data/anneal0_4um_trilevel.npz. Writes runs/o1/compare.json.

  uv run python scripts/boundary_motion/o1/compare.py runs/o1/orient_old.py runs/o1
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix

import ggm.segment_tri as st
from ggm.fidelity import boundary_band
from ggm.orient import misorientation_deg as mis_new
from ggm.voxelize import Volume

ap = argparse.ArgumentParser()
ap.add_argument("old_orient")
ap.add_argument("outdir")
a = ap.parse_args()
out = Path(a.outdir)
spec = importlib.util.spec_from_file_location("orient_old", a.old_orient)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def compare(A, B, spacing):
    """A = reference labels, B = new labels (0 = outside)."""
    m = (A > 0) & (B > 0)
    C = coo_matrix((np.ones(m.sum()), (B[m], A[m]))).tocsr()
    best_for_B = np.asarray(C.argmax(1)).ravel()
    best_for_A = np.asarray(C.T.tocsr().argmax(1)).ravel()
    ia, ib = np.unique(A[A > 0]), np.unique(B[B > 0])
    mutual = sum(1 for b in ib if best_for_A[best_for_B[b]] == b)
    agree = (best_for_B[B] == A) & m
    band = boundary_band(A, spacing, 0.004) & m
    # split: a reference grain whose voxels go to >1 new grain with >= 8 voxels; merged: reverse
    Cb = C.T.tocsr()
    split = int(sum(1 for g in ia if (Cb[g].data >= 8).sum() > 1))
    merged = int(sum(1 for g in ib if (C[g].data >= 8).sum() > 1))
    return dict(grains_ref=int(len(ia)), grains_new=int(len(ib)), mutual_best_matches=int(mutual),
                voxels_same_grain=float(agree.sum() / m.sum()),
                changed_voxels=int(m.sum() - agree.sum()),
                band_voxels_changed=int(band.sum() - (agree & band).sum()),
                band_voxels=int(band.sum()), grains_split=split, grains_merged=merged,
                in_sample_voxels_only_one=int(((A > 0) ^ (B > 0)).sum()),
                labels_identical=bool(np.array_equal(A, B)))


ref = Volume.load("data/anneal0_4um.npz")
tri_ref = np.load("data/anneal0_4um_trilevel.npz")["labels"]
res = {}
for name in ("old", "new"):
    v = np.load(out / f"anneal0_4um_{name}.npz")["labels"]
    res[f"voxel_{name}_vs_data"] = compare(ref.labels, v, ref.spacing)
for name, fn in (("old", old.misorientation_deg), ("new", mis_new)):
    st.misorientation_deg = fn
    tri, ncomp, ngr = st.segment_triangles("/Users/sfli/Research/CMU/Ni/Anneal0.mic", like=ref)
    np.savez_compressed(out / f"anneal0_4um_trilevel_{name}.npz", labels=tri)
    res[f"trilevel_{name}_vs_data"] = compare(tri_ref, tri, ref.spacing)
print(json.dumps(res, indent=1))
(out / "compare.json").write_text(json.dumps(res, indent=1))
