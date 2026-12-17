"""Observable mechanics that must survive changes to block storage and dispatch."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import elastica as ea


class Simulation(ea.BaseSystemCollection, ea.Forcing):
    pass


def make_rod(n):
    return ea.CosseratRod.straight_rod(
        n, np.zeros(3), np.eye(3)[2], np.eye(3)[1], 1.0, 0.1, 1.0, youngs_modulus=1e4
    )


def test_stretched_rod_recoils_without_moving_neighbor():
    rod, neighbor = make_rod(4), make_rod(7)
    sim = Simulation()
    sim.append(rod)
    sim.append(neighbor)
    sim.finalize()

    rod.position_collection[2] *= 1.1
    dt = 1e-5
    ea.PositionVerlet().step(sim, 0.0, dt)
    tension = 1e4 * np.pi * 0.1**2 * 0.1 / 1.1
    momentum = rod.mass * rod.velocity_collection[2]
    assert_allclose(momentum, dt * tension * np.array([1, 0, 0, 0, -1]), atol=1e-13)
    assert_allclose(neighbor.velocity_collection, 0.0, atol=1e-12)


@pytest.mark.parametrize("stepper", [ea.PositionVerlet, ea.PEFRL])
def test_bent_rod_trajectory_is_independent_of_batch(stepper):
    def evolve(batched):
        sim = Simulation()
        rod = make_rod(5)
        if batched:
            sim.append(make_rod(3))
            sim.append(ea.Sphere(np.zeros(3), 0.1, 1.0))
        sim.append(rod)
        sim.finalize()
        rod.position_collection[0, -1] += 0.01
        time = 0.0
        integrator = stepper()
        for _ in range(5):
            time = integrator.step(sim, time, 1e-4)
        assert np.linalg.norm(rod.omega_collection) > 0
        return rod

    alone, grouped = evolve(False), evolve(True)
    for field in (
        "position_collection",
        "director_collection",
        "velocity_collection",
        "omega_collection",
    ):
        assert_allclose(
            getattr(grouped, field), getattr(alone, field), rtol=1e-11, atol=1e-12
        )


def test_rigid_body_torque_changes_only_the_loaded_body_spin():
    body = ea.Sphere(np.zeros(3), 0.5, 1.0)
    neighbor = ea.Sphere(np.ones(3), 0.2, 1.0)
    sim = Simulation()
    sim.append(body)
    sim.append(neighbor)
    sim.add_forcing_to(body).using(
        ea.UniformTorques, torque=2.0, direction=np.eye(3)[2]
    )
    sim.finalize()

    dt = 1e-3
    ea.PositionVerlet().step(sim, 0.0, dt)
    inertia = 0.4 * body.mass.item() * body.radius**2
    assert_allclose(body.omega_collection[:, 0], [0, 0, 2 * dt / inertia])
    assert_allclose(body.velocity_collection, 0.0)
    assert_allclose(neighbor.omega_collection, 0.0)
    assert_allclose(body.external_torques, 0.0)
