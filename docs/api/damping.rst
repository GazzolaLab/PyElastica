Damping
=======

.. automodule::  elastica.dissipation

Description
-----------

Damping is used to numerically stabilize the simulations.

.. rubric:: Available Damping

.. autosummary::
   :nosignatures:

   DamperBase
   AnalyticalLinearDamper
   RigidBodyLinearDamper
   LaplaceDissipationFilter

Compatibility
~~~~~~~~~~~~~

=============================== ==== ===========
Damping/Numerical Dissipation   Rod  Rigid Body
=============================== ==== ===========
AnalyticalLinearDamper          ✅       ❌
RigidBodyLinearDamper           ❌       ✅
LaplaceDissipationFilter        ✅       ❌
=============================== ==== ===========

For uniform rigid-body damping, use
``sim.dampen(body).using(RigidBodyLinearDamper, time_step=dt, uniform_damping_constant=nu)``.

Built-in Dampers
----------------

.. autoclass:: DamperBase
   :inherited-members:
   :undoc-members:
   :exclude-members:
   :show-inheritance:

.. autoclass:: AnalyticalLinearDamper
   :special-members: __init__

.. autoclass:: RigidBodyLinearDamper
   :special-members: __init__

.. autoclass:: LaplaceDissipationFilter
   :special-members: __init__
