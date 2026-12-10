"""Run shortened PEFRL example comparisons without editing the examples."""

import json
import sys
from pathlib import Path
import numpy as np
import elastica as ea

root = Path(__file__).resolve().parents[1]
case = sys.argv[1]
if case == "flagella":
    path = root / "ContinuumFlagellaCase/continuum_flagella.py"
    sys.path.insert(0, str(path.parent))
    s = (
        path.read_text()
        .replace("timestepper = ea.PositionVerlet()", "timestepper = ea.PEFRL()")
        .replace("final_time = (10.0 + 0.01) * period", "final_time = 0.02 * period")
        .replace("dt = 1e-4 * period", "dt = 1e-6 * period")
    )
    s = s.replace(
        "    if PLOT_FIGURE:\n        filename_plot",
        "    return shearable_rod\n\n    if PLOT_FIGURE:\n        filename_plot",
        1,
    )
    ns = {"__name__": "comparison"}
    exec(compile(s, str(path), "exec"), ns)
    rod = ns["run_flagella"](np.array([17.4, 48.5, 5.4, 14.7, 0.38]))
else:
    paths = {
        "axial": "AxialStretchingCase/run_axial_stretching.py",
        "butterfly": "ButterflyCase/run_butterfly.py",
        "timoshenko": "TimoshenkoBeamCase/run_timoshenko.py",
    }
    path = root / paths[case]
    sys.path.insert(0, str(path.parent))
    s = path.read_text().replace("ea.PositionVerlet()", "ea.PEFRL()")
    if case == "axial":
        s = s.replace("final_time = 200.0", "final_time = 2.0")
    if case == "butterfly":
        s = s.replace("final_time = 40.0", "final_time = 4.0")
    if case == "timoshenko":
        s = s.replace(
            "simulation_time = 500  # 5000.0  # (sec)", "simulation_time = 2.0"
        ).replace("n_elem = 100", "n_elem = 10")
    s = (
        s.split("    time = timestepper.step(")[0]
        + "    time = timestepper.step("
        + s.split("    time = timestepper.step(", 1)[1].split("\n", 1)[0]
        + "\n"
    )
    ns = {"__name__": "comparison"}
    exec(compile(s, str(path), "exec"), ns)
    rod = ns[
        {
            "axial": "stretchable_rod",
            "butterfly": "butterfly_rod",
            "timoshenko": "shearable_rod",
        }[case]
    ]
print(
    "RESULT",
    json.dumps(
        {
            "case": case,
            "tip": rod.position_collection[:, -1].tolist(),
            "velocity_norm": float(np.linalg.norm(rod.velocity_collection)),
            "energy": float(
                rod.compute_translational_energy()
                + rod.compute_rotational_energy()
                + rod.compute_shear_energy()
                + rod.compute_bending_energy()
            ),
        }
    ),
)
