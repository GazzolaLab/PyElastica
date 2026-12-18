__doc__ = """ Time steppers module import test"""

import numpy as np
import pytest

from elastica import BaseSystemCollection, PositionVerlet


def test_deprecated_do_step_warns_and_advances_time():
    stepper = PositionVerlet()
    systems = BaseSystemCollection()
    systems.finalize()
    time, dt = np.float64(1.0), np.float64(0.125)

    with pytest.warns(UserWarning, match="deprecated"):
        next_time = stepper.do_step(
            stepper, stepper.steps_and_prefactors, systems, time, dt
        )

    assert next_time == time + dt


if __name__ == "__main__":
    from pytest import main

    main([__file__])
