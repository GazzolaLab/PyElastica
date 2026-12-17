__doc__ = """Base class for elastica system"""

from typing import Protocol, Type, runtime_checkable

from abc import abstractmethod

import numpy as np
from numpy.typing import NDArray


@runtime_checkable
class StaticSystemProtocol(Protocol):
    """
    Protocol for all static elastica system. Minimal requirement interface
    to be included in the simulator.
    """

    REQUISITE_MODULES: list[Type]


@runtime_checkable
class SystemProtocol(StaticSystemProtocol, Protocol):
    """
    Protocol for all dynamic elastica system.
    """

    @abstractmethod
    def compute_internal_forces_and_torques(self, time: np.float64) -> None: ...

    @abstractmethod
    def update_accelerations(self, time: np.float64, dt: np.float64) -> None: ...

    @abstractmethod
    def zeroed_out_external_forces_and_torques(self, time: np.float64) -> None: ...


class SymplecticSystemProtocol(SystemProtocol, Protocol):
    """
    Protocol defining the required interface for symplectic time integration.
    Any class used with the symplectic timesteppers in :mod:`elastica.timestepper`
    (e.g., :class:`PositionVerlet`, :class:`PEFRL`) must satisfy this protocol.

    The symplectic stepper accesses:
        - ``update_kinematics`` and ``update_dynamics``: called by the timestepper

    See Also
    --------
    elastica.timestepper.symplectic_steppers : Symplectic stepper implementations
    elastica.memory_block.MemoryBlockCosseratRod : Integrates a batch of rods
    elastica.memory_block.MemoryBlockRigidBody : Integrates a batch of rigid bodies

    """

    def update_kinematics(self, time: np.float64, prefac: np.float64) -> None:
        """Update positions and orientations before applying value constraints."""
        ...

    def update_dynamics(self, time: np.float64, prefac: np.float64) -> None:
        """Update dynamic state. Typically called after ``update_accelerations``."""
        ...
