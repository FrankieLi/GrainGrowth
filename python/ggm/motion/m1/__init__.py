"""M1: mobility and character recovery from voxel snapshots (plan step M1).

- `measure`: the S1 default arms on a sequence of groundtruth states (virtual experiment,
  D1 l1local, mesh lap ray with a ray-length cap, D3 off r 2 h, mesh taubin interior
  curvature), per face and per patch, with classes from the grain orientations.
- `fit`: the mixture model (class modes plus a broad background component) with
  errors-in-variables for curvature noise, fitted by maximum likelihood; grain bootstrap.
- `law`: per-face laws fitted to estimated displacements and their held-out prediction.
"""
