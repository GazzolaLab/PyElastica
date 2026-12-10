import numpy as np
import pytest
from numpy.testing import assert_allclose

import elastica as ea


class Simulation(ea.BaseSystemCollection, ea.Forcing):
    pass


class ConstantLoad(ea.NoForces):
    def apply_forces(self, system, time=0.0):
        system.external_forces[0] += system.mass

    def apply_torques(self, system, time=0.0):
        system.external_torques[0] += 1.0


class SpringForce(ea.NoForces):
    def apply_forces(self, system, time=0.0):
        system.external_forces[0] -= system.mass * system.position_collection[0]


def sphere():
    return ea.Sphere(center=np.zeros(3), base_radius=1.0, density=1.0)


@pytest.mark.parametrize("stepper", [ea.PositionVerlet, ea.PEFRL])
@pytest.mark.parametrize("body_type", ["sphere", "rod"])
def test_constant_gravity(stepper, body_type):
    body = (
        sphere()
        if body_type == "sphere"
        else ea.CosseratRod.straight_rod(
            4,
            np.zeros(3),
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, 1.0, 0.0]),
            1.0,
            0.1,
            1.0,
            youngs_modulus=1e4,
            shear_modulus=1e4,
        )
    )
    sim = Simulation()
    sim.append(body)
    sim.add_forcing_to(body).using(
        ea.GravityForces, acc_gravity=np.array([1.0, 0.0, 0.0])
    )
    sim.finalize()
    time = 0.0
    stepper_instance = stepper()
    for _ in range(10):
        time = stepper_instance.step(sim, time, 0.1)
    assert_allclose(body.velocity_collection[0], 1.0, atol=1e-11)
    assert_allclose(body.position_collection[0], 0.5, atol=1e-11)


def test_constant_torque():
    body = sphere()
    sim = Simulation()
    sim.append(body)
    sim.add_forcing_to(body).using(ConstantLoad)
    sim.finalize()
    stepper = ea.PEFRL()
    time = 0.0
    for _ in range(10):
        time = stepper.step(sim, time, 0.1)
    assert_allclose(
        body.omega_collection[0, 0],
        body.inv_mass_second_moment_of_inertia[0, 0, 0],
        atol=1e-12,
    )


def test_spring_force_fourth_order():
    errors = []
    for n in (4, 8, 16):
        body = sphere()
        body.position_collection[0, 0] = 1.0
        sim = Simulation()
        sim.append(body)
        sim.add_forcing_to(body).using(SpringForce)
        sim.finalize()
        stepper = ea.PEFRL()
        time = 0.0
        for _ in range(n):
            time = stepper.step(sim, time, 1.0 / n)
        errors.append(abs(body.position_collection[0, 0] - np.cos(1.0)))
    assert errors[0] / errors[1] > 14
    assert errors[1] / errors[2] > 14
