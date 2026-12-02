"""Sponge layer in the NSE stepper (Warp backend)."""

import pytest
import numpy as np
import xlb
from xlb.compute_backend import ComputeBackend
from xlb.grid import grid_factory
from xlb.helper import initialize_eq
from xlb.operator.macroscopic import Macroscopic
from xlb.operator.sponge import SpongeLayer
from xlb.operator.stepper import IncompressibleNavierStokesStepper


def init_xlb_env(velocity_set):
    vel_set = velocity_set(precision_policy=xlb.PrecisionPolicy.FP64FP64, compute_backend=ComputeBackend.WARP)
    xlb.init(default_precision_policy=xlb.PrecisionPolicy.FP64FP64, default_backend=ComputeBackend.WARP, velocity_set=vel_set)


@pytest.mark.parametrize("collision_type", ["BGK", "RegularizedBGK"])
def test_uniform_sponge_relaxes_to_far_field(collision_type):
    """In a periodic box at rest density, a uniform sponge of strength s takes a uniform velocity
    to the far-field velocity by a factor (1 - s^2) per step."""
    init_xlb_env(xlb.velocity_set.D3Q19)
    n, s, steps = 6, 0.2, 30
    u0, u_far = np.array([0.05, 0.0, -0.02]), np.array([0.01, 0.02, 0.0])
    grid = grid_factory((n, n, n))
    stepper = IncompressibleNavierStokesStepper(grid, [], collision_type=collision_type, sponge=SpongeLayer(rho_far=1.0, u_far=u_far))
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
    rho = grid.create_field(cardinality=1, fill_value=1.0)
    u = grid.create_field(cardinality=3)
    u.assign(np.broadcast_to(u0[:, None, None, None], (3, n, n, n)).copy())
    f_0 = initialize_eq(f_0, grid, stepper.velocity_set, stepper.precision_policy, stepper.compute_backend, rho=rho, u=u)
    stepper.sponge_strength.fill_(s)
    for step in range(steps):
        f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, 1.0, step)
        f_0, f_1 = f_1, f_0
    rho, u = Macroscopic()(f_0, rho, u)
    expected = u_far + (u0 - u_far) * (1.0 - s * s) ** steps
    assert np.allclose(u.numpy()[:, 2, 3, 1], expected, rtol=1e-10, atol=1e-12)
    assert np.allclose(rho.numpy(), 1.0, atol=1e-12)


def test_zero_strength_sponge_is_inert():
    init_xlb_env(xlb.velocity_set.D3Q19)
    n = 8
    grid = grid_factory((n, n, n))
    plain = IncompressibleNavierStokesStepper(grid, [], collision_type="RegularizedBGK", body_force_field=True, forcing_scheme="guo")
    with_sponge = IncompressibleNavierStokesStepper(
        grid, [], collision_type="RegularizedBGK", body_force_field=True, forcing_scheme="guo", sponge=SpongeLayer()
    )
    force = np.zeros((3, n, n, n))
    force[1, 2:5, 3:6, :] = 1e-4
    results = []
    for stepper in (plain, with_sponge):
        stepper.body_force.assign(force)
        f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
        for step in range(20):
            f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, 1.5, step)
            f_0, f_1 = f_1, f_0
        results.append(f_0.numpy())
    assert np.array_equal(results[0], results[1])


if __name__ == "__main__":
    pytest.main()
