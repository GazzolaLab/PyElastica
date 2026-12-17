import numpy as np
import pytest

import elastica as ea
from elastica.systems.dispatch import _bind_operator
from elastica.typing import RodType, RigidBodyType


class System:
    pass


class Specialized(System):
    pass


class Derived(Specialized):
    pass


class Probe:
    @ea.operator
    def apply(self, system, time):
        pytest.fail("The declaration must never run")

    @apply.for_system(Specialized)
    def apply(self, system, time):
        self.call = ("specialized", system, time)

    @apply.for_system(System)
    def apply(self, system, time):
        self.call = ("base", system, time)

    @ea.operator
    def restricted(self, system: Specialized, time=0): ...

    @restricted.for_system(Specialized)
    def restricted(self, system: Specialized, time=0):
        self.call = ("restricted", system, time)

    def plain(self, *, system, time):
        self.call = ("plain", system, time)


@pytest.mark.parametrize(
    "system_type, expected",
    [(System, "base"), (Specialized, "specialized"), (Derived, "specialized")],
)
def test_dispatch_uses_most_specific_registration(system_type, expected):
    probe = Probe()
    system = system_type()
    probe.apply(system, 3)
    assert probe.call == (expected, system, 3)


def test_direct_call_rejects_unregistered_type():
    with pytest.raises(TypeError, match=r"Probe\.apply does not support object"):
        Probe().apply(object(), 0)


def test_single_registration_accepts_subclass_and_preserves_default():
    probe = Probe()
    system = Derived()
    probe.restricted(system=system)
    assert probe.call == ("restricted", system, 0)


def test_single_registration_preserves_annotation_for_api_docs():
    assert Probe.restricted.__annotations__["system"] is Specialized


def test_binding_rejects_unsupported_system_before_invocation():
    with pytest.raises(TypeError, match=r"Probe\.restricted does not support System"):
        _bind_operator(Probe().restricted, system=System())


def test_binding_plain_method_passes_system_by_keyword():
    probe = Probe()
    system = System()
    bound = _bind_operator(probe.plain, system=system)
    bound(time=4)
    assert probe.call == ("plain", system, 4)


def test_bound_method_keeps_instance_and_system_without_redispatch(mocker):
    probe = Probe()
    system = Derived()
    bound = _bind_operator(probe.apply, system=system)
    resolve = mocker.spy(Probe.apply, "resolve")
    bound(time=1)
    bound(time=2)
    resolve.assert_not_called()
    assert probe.call == ("specialized", system, 2)


class Load(ea.NoForces):
    @ea.operator
    def apply_torques(self, system, time): ...

    @apply_torques.for_system(RodType)
    def apply_torques(self, system, time):
        system.external_torques[0] += time

    @apply_torques.for_system(RigidBodyType)
    def apply_torques(self, system, time):
        system.external_torques[1] += time


def test_operator_resolves_once_per_system(mocker):
    class Simulation(ea.BaseSystemCollection, ea.Constraints, ea.Forcing):
        pass

    sim = Simulation()
    rod = ea.CosseratRod.straight_rod(
        4, np.zeros(3), np.eye(3)[0], np.eye(3)[1], 1.0, 0.1, 1.0, youngs_modulus=1e4
    )
    body = ea.Sphere(np.zeros(3), 0.1, 1.0)
    resolve = mocker.spy(Load.apply_torques, "resolve")
    for system in (rod, body):
        sim.append(system)
        sim.add_forcing_to(system).using(Load)
    sim.finalize()
    assert resolve.call_count == 2
    sim.synchronize(1.0)
    sim.synchronize(2.0)
    assert resolve.call_count == 2
    np.testing.assert_array_equal(rod.external_torques[0], 3.0)
    np.testing.assert_array_equal(body.external_torques[:, 0], [0, 3, 0])


def test_direct_operator_call():
    body = ea.Sphere(np.zeros(3), 0.1, 1.0)
    Load().apply_torques(system=body, time=2.0)
    np.testing.assert_array_equal(body.external_torques[:, 0], [0, 2, 0])


def test_connection_dispatch_uses_ordered_targets_and_preserves_indices():
    class Joint:
        @ea.operator
        def apply(self, system_one, index_one, system_two, index_two, time): ...

        @apply.for_system(System, Specialized)
        def apply(self, system_one, index_one, system_two, index_two, time):
            self.call = (system_one, index_one, system_two, index_two, time)

    joint = Joint()
    first, second = System(), Derived()
    joint.apply(first, -1, second, 0, 2)
    assert joint.call == (first, -1, second, 0, 2)
    with pytest.raises(TypeError, match="does not support Derived, System"):
        _bind_operator(joint.apply, system_one=second, system_two=first)


@pytest.mark.parametrize("container", [list, tuple, lambda pair: dict(zip("ab", pair))])
def test_callback_dispatch_preserves_collection(container):
    class Callback:
        @ea.operator
        def make_callback(self, system, time, current_step): ...

        @make_callback.for_system(System, Specialized)
        def make_callback(self, system, time, current_step):
            self.received = system

    targets = container([System(), Derived()])
    callback = Callback()
    bound = _bind_operator(callback.make_callback, system=targets)
    bound(time=0, current_step=1)
    assert callback.received is targets


def test_ambiguous_pair_fails_at_binding():
    class Pair:
        @ea.operator
        def apply(self, system_one, system_two): ...

        @apply.for_system(System, Specialized)
        def apply(self, system_one, system_two): ...

        @apply.for_system(Specialized, System)
        def apply(self, system_one, system_two): ...

    with pytest.raises(TypeError, match="ambiguous"):
        _bind_operator(Pair().apply, system_one=Derived(), system_two=Derived())


def test_extensions_resolve_during_finalization(monkeypatch, mocker):
    class Simulation(
        ea.BaseSystemCollection,
        ea.Constraints,
        ea.Damping,
        ea.Connections,
        ea.Contact,
        ea.CallBacks,
    ):
        pass

    sim = Simulation()
    rod = ea.CosseratRod.straight_rod(
        4, np.zeros(3), np.eye(3)[0], np.eye(3)[1], 1.0, 0.1, 1.0, youngs_modulus=1e4
    )
    sphere = ea.Sphere(np.zeros(3), 0.1, 1.0)
    sim.append(rod)
    sim.append(sphere)
    pair = (RodType, RigidBodyType)
    spies = []
    for cls, name, types in [
        (ea.FreeBC, "constrain_values", (RodType,)),
        (ea.FreeBC, "constrain_rates", (RodType,)),
        (ea.AnalyticalLinearDamper, "dampen_rates", (RodType,)),
        (ea.FreeJoint, "apply_forces", pair),
        (ea.FreeJoint, "apply_torques", pair),
        (ea.RodSphereContact, "apply_contact", pair),
        (ea.CallBackBaseClass, "make_callback", pair),
    ]:
        method = getattr(cls, name)
        dispatch = ea.operator(method)
        dispatch.for_system(*types)(method)
        monkeypatch.setattr(cls, name, dispatch)
        spies.append(mocker.spy(dispatch, "resolve"))
    sim.constrain(rod).using(ea.FreeBC)
    sim.dampen(rod).using(
        ea.AnalyticalLinearDamper, time_step=0.01, uniform_damping_constant=1.0
    )
    sim.connect(rod, sphere, -1, 0).using(ea.FreeJoint, 1.0, 0.0)
    sim.detect_contact_between(rod, sphere).using(ea.RodSphereContact, k=1.0, nu=0.0)
    sim.collect_diagnostics([rod, sphere]).using(ea.CallBackBaseClass)
    sim.finalize()
    for spy in spies:
        spy.assert_called_once()
