"""Boundary motion: groundtruth records, property models, virtual experiment, evaluator.

Step I0 of the boundary-motion plan (docs/boundary_motion/PLAN.md). Units in files are the
repository's: lengths in mm, coordinates ordered (z, y, x). The evaluator reports um.

Sign conventions (see docs/boundary_motion/groundtruth_format.md):
- a face is the grain pair (i, j) with i < j; its normal points from grain i into grain j;
- normal velocity and displacement are positive when the boundary moves along that normal,
  that is when grain i grows into grain j;
- curvature kappa is the sum of principal curvatures (k1 + k2), positive when the centre of
  curvature lies on grain j's side, so curvature flow reads v = M * gamma * kappa.
"""
from .groundtruth import GroundTruthState, FaceTable, load_state, save_state
from .properties import PropertyModel, disorientation
from .vexp import VirtualExperiment, MeasuredVolume
from .evaluate import evaluate, EstimatorOutput

__all__ = [
    "GroundTruthState", "FaceTable", "load_state", "save_state",
    "PropertyModel", "disorientation",
    "VirtualExperiment", "MeasuredVolume",
    "evaluate", "EstimatorOutput",
]
