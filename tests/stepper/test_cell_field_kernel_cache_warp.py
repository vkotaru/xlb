"""The extended stepper kernel (per-cell fields) must not be served from the kernel cache across
configurations: two processes share one Warp kernel cache and differ only in the sponge's
far-field velocity, which is a compile-time constant of the kernel."""

import os
import subprocess
import sys
import textwrap

import pytest
import warp as wp

SCRIPT = textwrap.dedent(
    """
    import sys
    import xlb
    from xlb.compute_backend import ComputeBackend
    from xlb.grid import grid_factory
    from xlb.operator.macroscopic import Macroscopic
    from xlb.operator.sponge import SpongeLayer
    from xlb.operator.stepper import IncompressibleNavierStokesStepper

    ux = float(sys.argv[1])
    pp = xlb.PrecisionPolicy.FP32FP32
    vs = xlb.velocity_set.D3Q19(precision_policy=pp, compute_backend=ComputeBackend.WARP)
    xlb.init(velocity_set=vs, default_backend=ComputeBackend.WARP, default_precision_policy=pp)
    n = 8
    grid = grid_factory((n, n, n))
    stepper = IncompressibleNavierStokesStepper(
        grid, [], collision_type="RegularizedBGK", body_force_field=True, forcing_scheme="guo", sponge=SpongeLayer(u_far=(ux, 0.0, 0.0))
    )
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
    stepper.sponge_strength.fill_(1.0)
    for step in range(3):
        f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, 1.0, step)
        f_0, f_1 = f_1, f_0
    rho = grid.create_field(cardinality=1)
    u = grid.create_field(cardinality=3)
    Macroscopic()(f_0, rho, u)
    print("UX", float(u.numpy()[0, 4, 4, 4]))
    """
)


def _run(ux, cache_dir, script_path):
    env = dict(os.environ, WARP_CACHE_PATH=str(cache_dir))
    out = subprocess.run([sys.executable, str(script_path), str(ux)], env=env, capture_output=True, text=True, check=True)
    line = [l for l in out.stdout.splitlines() if l.startswith("UX")][-1]
    return float(line.split()[1])


@pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a CUDA device")
def test_kernel_cache_distinguishes_sponge_state(tmp_path):
    script = tmp_path / "run_stepper.py"
    script.write_text(SCRIPT)
    cache = tmp_path / "warp_cache"
    cache.mkdir()
    assert _run(0.05, cache, script) == pytest.approx(0.05, abs=1e-5)
    assert _run(0.02, cache, script) == pytest.approx(0.02, abs=1e-5)


if __name__ == "__main__":
    pytest.main()
