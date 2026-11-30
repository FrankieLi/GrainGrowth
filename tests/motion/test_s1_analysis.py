"""S1 analysis helpers: tie rule and paired bootstrap."""
import importlib.util
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "analyse_s1", REPO / "scripts/boundary_motion/s1/analyse_s1.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)


def test_verdict_tie_rule():
    # interval holding zero is a tie
    assert A.verdict(0.01, -0.001, 0.02, 0.1, "um") == "tie"
    # clear gap above 1% of the better and the floor
    assert A.verdict(0.01, 0.005, 0.02, 0.1, "um") == "worse"
    assert A.verdict(-0.01, -0.02, -0.005, 0.1, "um") == "better"
    # interval excludes zero but the gap is under 1% of the better: tie
    assert A.verdict(0.0005, 0.0001, 0.0009, 0.1, "um") == "tie"


def test_boot_multi_paired_and_seeded():
    rng = np.random.default_rng(0)
    e = rng.normal(size=200)
    E = np.stack([e, 2 * e])
    w = np.ones(200)
    groups = [np.arange(0, 100), np.arange(100, 200)]
    est, reps = A.boot_multi(E, w, groups, np.random.default_rng(1))
    assert np.allclose(est[1], 2 * est[0])
    assert np.allclose(reps[:, 1], 2 * reps[:, 0])     # same resample for both arms
    _, reps2 = A.boot_multi(E, w, groups, np.random.default_rng(1))
    assert np.array_equal(reps, reps2)
