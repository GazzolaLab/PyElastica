# PEFRL comparison for issue 559

These are short diagnostic runs of the existing examples, using PEFRL before
and after clearing external forces and torques between stages. They are not
full-duration validation or convergence studies. The script runs each example's
setup and integration code with these changes:

| Case | Changes from example | Measured quantity |
| --- | --- | --- |
| Continuum flagella | Duration 0.02, timestep 1e-6 | Tip x position |
| Timoshenko | Duration 2, 10 elements | Shearable rod tip x position |
| Axial stretching | Duration 2 | Tip x position |
| Butterfly | Duration 4 | Tip x position |

The flagella case represents the continuum flagella example; the repository has
no example named microflagella. At the original 1e-4 timestep the old PEFRL run
became unstable and failed; the smaller timestep was used for both runs.

| Case | Before tip x | After tip x | Before velocity norm | After velocity norm |
| --- | ---: | ---: | ---: | ---: |
| Continuum flagella | -0.0000373218 | -0.0000332229 | 0.0168544 | 0.0156653 |
| Timoshenko | -0.0659600 | -0.0265091 | 0.104091 | 0.0414304 |
| Axial stretching | 1.2006293 | 1.0885405 | 0.892300 | 0.0891880 |
| Butterfly | 0.19706146 | 0.19706146 | 0.385532 | 0.385532 |

Run from the repository root with `python examples/PEFRLComparison/run_comparison.py
flagella` (or `timoshenko`, `axial`, `butterfly`). To reproduce the before run,
copy this script into the same location in a checkout of the parent commit and
run it there. Results include final tip position, norm of all nodal velocities,
and total mechanical energy. The examples' damping configuration is unchanged:
PEFRL invokes rate constraints and damping four times per step, which can affect
comparisons with other integrators and is not addressed by this force fix.
