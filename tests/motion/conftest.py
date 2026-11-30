import numpy as np
import pytest

from ggm.motion.analytic import sphere_state

UM = 1e-3


@pytest.fixture
def sphere_pair():
    """Sphere of radius 40 um shrinking to 36 um over one interval, centre off-grid."""
    c = np.array([56.3, 55.7, 56.1]) * UM
    dom = {"lo": [0, 0, 0], "hi": [112 * UM] * 3}
    a = sphere_state("s0", c, 40 * UM, 0.0, velocity=-4 * UM, domain=dom, mesh_level=4)
    b = sphere_state("s1", c, 36 * UM, 1.0, velocity=-4 * UM, prev_radius=40 * UM,
                     prev_state="s0", dt=1.0, domain=dom, mesh_level=4)
    return a, b
