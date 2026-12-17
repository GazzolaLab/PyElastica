import numpy as np
import pytest
from numpy.testing import assert_allclose

import elastica as ea


class Simulation(ea.BaseSystemCollection, ea.Constraints, ea.Forcing):
    pass


@pytest.mark.parametrize(
    "stepper",
    [
        ea.PositionVerlet,
        pytest.param(
            ea.PEFRL,
            marks=pytest.mark.xfail(
                reason="PEFRL accumulates external loads across stages",
                raises=AssertionError,
                strict=True,
            ),
        ),
    ],
)
def test_mixed_blocks_under_unit_force(stepper):
    x, y, z = np.eye(3)
    rod = ea.CosseratRod.straight_rod(
        4, np.zeros(3), z, y, 1.0, 0.1, 1.0, youngs_modulus=1e4
    )
    bodies = (
        ea.Sphere(np.zeros(3), 1.0, 1.0),
        ea.Cylinder(np.zeros(3), z, y, 1.0, 0.1, 2.0),
    )
    sim = Simulation()
    sim.append(rod)
    sim.add_forcing_to(rod).using(ea.UniformForces, force=1.0, direction=x)
    for body in bodies:
        sim.append(body)
        sim.add_forcing_to(body).using(ea.UniformForces, force=1.0, direction=x)
    sim.finalize()

    time = 0.0
    integrator = stepper()
    for _ in range(10):
        time = integrator.step(sim, time, 1e-4)
    for system in (rod, *bodies):
        mass = np.sum(system.mass)
        assert_allclose(system.velocity_collection[0], time / mass, atol=1e-12)
        assert_allclose(system.position_collection[0], 0.5 * time**2 / mass, atol=1e-12)


def test_stepper_calls_internal_mechanics_on_each_block(mocker):
    sim = Simulation()
    sim.append(ea.Sphere(np.zeros(3), 0.1, 1.0))
    rod = ea.CosseratRod.straight_rod(
        4, np.zeros(3), np.eye(3)[0], np.eye(3)[1], 1.0, 0.1, 1.0, youngs_modulus=1e4
    )
    sim.append(rod)
    sim.finalize()

    hooks = [
        mocker.spy(block, "compute_internal_forces_and_torques")
        for block in sim.final_systems()
    ]
    rod.position_collection[0, -1] += 0.01
    ea.PositionVerlet().step(sim, 0.0, 1e-5)

    assert len(hooks) == 2
    for hook in hooks:
        hook.assert_called_once_with(5e-6)
    assert np.any(rod.internal_forces)
