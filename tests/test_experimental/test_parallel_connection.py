import numpy as np
from numpy.testing import assert_allclose

from elastica import CosseratRod
from elastica.experimental.connection_contact_joint.parallel_connection import (
    SurfaceJointSideBySide,
    get_connection_vector_straight_straight_rod,
)


def test_surface_joint_with_element_stiffness_and_scalar_damping():
    first, second = [
        CosseratRod.straight_rod(
            2,
            np.array([0.0, y, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            1.0,
            0.1,
            1.0,
            youngs_modulus=1e4,
        )
        for y in (0.0, 0.2)
    ]
    geometry = get_connection_vector_straight_straight_rod(
        first, second, (0, 2), (0, 2)
    )
    joint = SurfaceJointSideBySide(np.array([2.0, 5.0]), 0.4, 0.0, *geometry)
    second.position_collection[1] += 0.1
    second.velocity_collection[0] += 0.5
    indices = np.arange(2)
    joint.apply_forces(first, indices, second, indices, time=0.0)

    # Each element splits its damping (x) and spring (y) forces between its nodes.
    expected = np.array([[0.1, 0.2, 0.1], [0.1, 0.35, 0.25], [0.0, 0.0, 0.0]])
    assert_allclose(first.external_forces, expected)
    assert_allclose(second.external_forces, -expected)
