from typing import get_type_hints

import numpy as np
import pytest

import elastica as ea


@pytest.mark.parametrize(
    "method, target",
    [
        (ea.UniformForces.apply_forces, ea.RodBase | ea.RigidBodyBase),
        (ea.EndpointForces.apply_forces, ea.RodBase),
        (ea.HelicalBucklingBC.constrain_rates, ea.RodBase),
        (ea.GravityForces.apply_forces, ea.RodBase | ea.RigidBodyBase),
        (ea.ExportCallBack.make_callback, ea.RodBase | ea.RigidBodyBase),
        (ea.MyCallBack.make_callback, ea.RodBase | ea.RigidBodyBase),
        (ea.LaplaceDissipationFilter.dampen_rates, ea.RodBase),
        (ea.AnalyticalLinearDamper.dampen_rates, ea.RodBase),
        (ea.RigidBodyLinearDamper.dampen_rates, ea.RigidBodyBase),
    ],
)
def test_operator_system_annotation(method, target):
    assert get_type_hints(method)["system"] == target


def test_contact_annotation_preserves_argument_order():
    hints = get_type_hints(ea.RodSphereContact.apply_contact)
    assert (hints["system_one"], hints["system_two"]) == (ea.RodBase, ea.Sphere)


def test_rigid_body_damping_scales_both_rates_on_the_registered_body():
    class Simulation(ea.BaseSystemCollection, ea.Damping):
        pass

    sim = Simulation()
    sphere = ea.Sphere(np.zeros(3), 0.1, 1.0)
    cylinder = ea.Cylinder(np.zeros(3), np.eye(3)[2], np.eye(3)[1], 1.0, 0.1, 1.0)
    sim.append(sphere)
    sim.append(cylinder)
    sim.dampen(sphere).using(
        ea.RigidBodyLinearDamper, time_step=0.1, uniform_damping_constant=2.0
    )
    sim.finalize()

    for body in (sphere, cylinder):
        body.velocity_collection[:] = 2.0
        body.omega_collection[:] = -3.0
    sim.constrain_rates(0.1)
    sim.constrain_rates(0.2)
    np.testing.assert_allclose(sphere.velocity_collection, 2.0 * np.exp(-0.4))
    np.testing.assert_allclose(sphere.omega_collection, -3.0 * np.exp(-0.4))
    np.testing.assert_allclose(cylinder.velocity_collection, 2.0)
    np.testing.assert_allclose(cylinder.omega_collection, -3.0)


@pytest.mark.parametrize(
    "joint",
    [ea.FreeJoint(1, 0), ea.FixedJoint(1, 0, 1), ea.HingeJoint(1, 0, 1, np.eye(3)[0])],
)
def test_joints_accept_rod_and_rigid_body(joint):
    rod = ea.CosseratRod.straight_rod(
        4, np.zeros(3), np.eye(3)[2], np.eye(3)[1], 1.0, 0.1, 1.0, youngs_modulus=1e4
    )
    sphere = ea.Sphere(np.ones(3), 0.1, 1.0)
    joint.apply_forces(rod, -1, sphere, 0)
    joint.apply_torques(rod, -1, sphere, 0)
    np.testing.assert_allclose(rod.external_forces[:, -1], [1, 1, 0])
    np.testing.assert_allclose(sphere.external_forces[:, 0], [-1, -1, 0])


def test_gravity_accumulates_before_and_after_rigid_body_packing():
    class Simulation(ea.BaseSystemCollection, ea.Forcing):
        pass

    sim = Simulation()
    acceleration = np.array([1.0, -2.0, 3.0])
    bodies = (
        ea.Sphere(np.zeros(3), 0.1, 1.0),
        ea.Cylinder(np.zeros(3), np.eye(3)[2], np.eye(3)[1], 1.0, 0.1, 2.0),
    )
    for body in bodies:
        ea.GravityForces(acceleration).apply_forces(body)
        np.testing.assert_allclose(body.external_forces[:, 0], acceleration * body.mass)
        sim.append(body)
        sim.add_forcing_to(body).using(ea.GravityForces, acc_gravity=acceleration)
    sim.finalize()
    sim.synchronize(0.0)
    for body in bodies:
        np.testing.assert_allclose(
            body.external_forces[:, 0], 2 * acceleration * body.mass
        )
