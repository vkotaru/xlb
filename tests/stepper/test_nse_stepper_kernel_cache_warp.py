"""The fused Warp stepper kernel must not be served from the kernel cache across configurations.

Two processes share one Warp kernel cache. Each runs the stepper in a closed box whose faces are
equilibrium boundary conditions with a prescribed velocity, and reports the velocity at the centre.
The second process prescribes a different velocity; it must not load the binary compiled for the
first one.
"""

import os
import subprocess
import sys
import textwrap

import pytest
import warp as wp

SCRIPT = textwrap.dedent(
    """
    import sys
    import numpy as np
    import warp as wp
    import xlb
    from xlb.compute_backend import ComputeBackend
    from xlb.grid import grid_factory
    from xlb.operator.boundary_condition import EquilibriumBC
    from xlb.operator.stepper import IncompressibleNavierStokesStepper
    from xlb.operator.macroscopic import Macroscopic

    ux = float(sys.argv[1])
    pp = xlb.PrecisionPolicy.FP32FP32
    vs = xlb.velocity_set.D3Q19(precision_policy=pp, compute_backend=ComputeBackend.WARP)
    xlb.init(velocity_set=vs, default_backend=ComputeBackend.WARP, default_precision_policy=pp)
    n = 12
    grid = grid_factory((n, n, n))
    box = grid.bounding_box_indices()
    faces = [box["left"][i] + box["right"][i] + box["front"][i] + box["back"][i] + box["top"][i] + box["bottom"][i] for i in range(3)]
    faces = np.unique(np.array(faces), axis=-1).tolist()
    stepper = IncompressibleNavierStokesStepper(grid, [EquilibriumBC(rho=1.0, u=(ux, 0.0, 0.0), indices=faces)])
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
    for step in range(100):
        f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, 1.0, step)
        f_0, f_1 = f_1, f_0
    rho = grid.create_field(cardinality=1)
    u = grid.create_field(cardinality=3)
    Macroscopic()(f_0, rho, u)
    print("UX", float(u.numpy()[0, n // 2, n // 2, n // 2]))
    """
)


def _run(ux, cache_dir, script_path):
    env = dict(os.environ, WARP_CACHE_PATH=str(cache_dir))
    out = subprocess.run([sys.executable, str(script_path), str(ux)], env=env, capture_output=True, text=True, check=True)
    line = [l for l in out.stdout.splitlines() if l.startswith("UX")][-1]
    return float(line.split()[1])


@pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a CUDA device")
def test_kernel_cache_distinguishes_boundary_conditions(tmp_path):
    script = tmp_path / "run_stepper.py"
    script.write_text(SCRIPT)
    cache = tmp_path / "warp_cache"
    cache.mkdir()
    assert _run(0.05, cache, script) == pytest.approx(0.05, abs=1e-4)
    assert _run(0.0, cache, script) == pytest.approx(0.0, abs=1e-6)


if __name__ == "__main__":
    pytest.main()
