"""V1: triangle-level vs voxel-level grain definition on Anneal0. Prints one JSON line."""
import json
import time

import numpy as np
from scipy.sparse import coo_matrix

from ggm.fidelity import boundary_band
from ggm.segment_tri import segment_triangles
from ggm.voxelize import Volume

t = time.time()
ref = Volume.load("data/anneal0_4um.npz")
tri, ncomp, ngr = segment_triangles("/Users/sfli/Research/CMU/Ni/Anneal0.mic", like=ref)
np.savez_compressed("data/anneal0_4um_trilevel.npz", labels=tri)
A, B = ref.labels, tri
m = (A > 0) & (B > 0)
# overlap matrix and best match of each tri grain to a voxel grain
C = coo_matrix((np.ones(m.sum()), (B[m], A[m]))).tocsr()
best_for_B = np.asarray(C.argmax(1)).ravel()
mapped = best_for_B[B]
agree = (mapped == A) & m
band = boundary_band(A, ref.spacing, 0.004) & m
# one-to-one check: how many voxel grains receive >1 tri grain as best match, and vice versa
CT = C.T.tocsr()
best_for_A = np.asarray(CT.argmax(1)).ravel()
ia = np.unique(A[A > 0])
ib = np.unique(B[B > 0])
mutual = sum(1 for b in ib if best_for_A[best_for_B[b]] == b)
res = dict(grains_voxel_level=int(len(ia)), grains_triangle_level=int(len(ib)),
           mutual_best_matches=int(mutual),
           voxels_same_grain=float(agree.sum() / m.sum()),
           band_voxels_same_grain=float((agree & band).sum() / band.sum()),
           in_sample_voxels_only_one=int(((A > 0) ^ (B > 0)).sum()),
           seconds=time.time() - t)
print(json.dumps(res))
