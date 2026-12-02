"""Per-cell body-force field of the NSE stepper (Warp backend)."""

import pytest
import numpy as np
import warp as wp
import xlb
from xlb.compute_backend import ComputeBackend
from xlb.grid import grid_factory
from xlb.operator.macroscopic import Macroscopic
from xlb.operator.stepper import IncompressibleNavierStokesStepper


def init_xlb_env(velocity_set, precision_policy=xlb.PrecisionPolicy.FP32FP32):
    vel_set = velocity_set(precision_policy=precision_policy, compute_backend=ComputeBackend.WARP)
    xlb.init(
        default_precision_policy=precision_policy,
        default_backend=ComputeBackend.WARP,
        velocity_set=vel_set,
    )


def run(stepper, f_0, f_1, bc_mask, missing_mask, omega, steps):
    for step in range(steps):
        f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, omega, step)
        f_0, f_1 = f_1, f_0
    return f_0, f_1


def moments(grid, f, dim):
    rho = grid.create_field(cardinality=1)
    u = grid.create_field(cardinality=dim)
    rho, u = Macroscopic()(f, rho, u)
    return rho.numpy()[0], u.numpy()


@pytest.mark.parametrize("forcing_scheme", ["guo", "exact_difference"])
@pytest.mark.parametrize("velocity_set", [xlb.velocity_set.D3Q19, xlb.velocity_set.D3Q27])
def test_momentum_budget_periodic(forcing_scheme, velocity_set):
    """In a periodic box every step adds exactly sum(F) to the total momentum."""
    init_xlb_env(velocity_set, xlb.PrecisionPolicy.FP64FP64)
    n, steps = 12, 40
    grid = grid_factory((n, n, n))
    stepper = IncompressibleNavierStokesStepper(grid, [], collision_type="BGK", body_force_field=True, forcing_scheme=forcing_scheme)
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
    force = np.zeros((3, n, n, n), dtype=np.float64)
    force[0, : n // 2] = 1.0e-5
    force[2, :, :, :3] = -2.0e-5
    stepper.body_force.assign(force)

    f_0, f_1 = run(stepper, f_0, f_1, bc_mask, missing_mask, 1.3, steps)
    rho, u = moments(grid, f_0, 3)
    momentum = (rho[None] * u).sum(axis=(1, 2, 3))
    assert np.allclose(momentum, steps * force.sum(axis=(1, 2, 3)), rtol=1e-9, atol=0.0)
    assert rho.sum() == pytest.approx(n**3, rel=1e-12)


@pytest.mark.parametrize("forcing_scheme", ["guo", "exact_difference"])
@pytest.mark.parametrize(
    "velocity_set,grid_shape",
    [(xlb.velocity_set.D2Q9, (4, 32)), (xlb.velocity_set.D3Q19, (4, 32, 4))],
)
def test_kolmogorov_flow(forcing_scheme, velocity_set, grid_shape):
    """A sinusoidal force F_x = F0 sin(k y) in a periodic box drives u_x = F0 sin(k y) / (nu k^2)."""
    init_xlb_env(velocity_set)
    dim = len(grid_shape)
    omega = 1.0
    nu = (1.0 / omega - 0.5) / 3.0
    f0 = 1.0e-6
    ny = grid_shape[1]
    k = 2.0 * np.pi / ny
    grid = grid_factory(grid_shape)
    stepper = IncompressibleNavierStokesStepper(grid, [], collision_type="BGK", body_force_field=True, forcing_scheme=forcing_scheme)
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
    field_shape = (dim,) + (tuple(grid_shape) if dim == 3 else tuple(grid_shape) + (1,))
    profile = f0 * np.sin(k * np.arange(ny))
    force = np.zeros(field_shape, dtype=np.float32)
    force[0] = profile.reshape((1, ny) + (1,) * (len(field_shape) - 3))
    stepper.body_force.assign(force)

    f_0, f_1 = run(stepper, f_0, f_1, bc_mask, missing_mask, omega, 4000)
    rho, u = moments(grid, f_0, dim)
    ux = u[0, 1, :, 0] + 0.5 * profile / rho[1, :, 0]
    expected = profile / (nu * k * k)
    assert np.allclose(ux, expected, rtol=0.0, atol=0.005 * np.abs(expected).max())


def test_body_force_options_are_validated():
    init_xlb_env(xlb.velocity_set.D3Q27)
    grid = grid_factory((4, 4, 4))
    with pytest.raises(ValueError):
        IncompressibleNavierStokesStepper(grid, [], body_force_field=True, force_vector=np.array([1e-5, 0.0, 0.0]))
    with pytest.raises(ValueError):
        IncompressibleNavierStokesStepper(grid, [], collision_type="KBC", body_force_field=True, forcing_scheme="guo")
    with pytest.raises(ValueError):
        IncompressibleNavierStokesStepper(grid, [], body_force_field=True, forcing_scheme="shan_chen")


def test_stepper_without_cell_fields_is_unchanged():
    """Without per-cell fields the stepper launches the original kernel."""
    init_xlb_env(xlb.velocity_set.D3Q19)
    grid = grid_factory((4, 4, 4))
    stepper = IncompressibleNavierStokesStepper(grid, [])
    assert not stepper.uses_cell_fields
    assert not hasattr(stepper, "body_force")


if __name__ == "__main__":
    pytest.main()
