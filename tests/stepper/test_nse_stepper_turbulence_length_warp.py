"""RegularizedBGK with a per-cell turbulence length scale in the NSE stepper (Warp backend)."""

import pytest
import numpy as np
import xlb
from xlb.compute_backend import ComputeBackend
from xlb.grid import grid_factory
from xlb.operator.collision import RegularizedBGK
from xlb.operator.macroscopic import Macroscopic
from xlb.operator.stepper import IncompressibleNavierStokesStepper


def init_xlb_env(velocity_set):
    vel_set = velocity_set(precision_policy=xlb.PrecisionPolicy.FP32FP32, compute_backend=ComputeBackend.WARP)
    xlb.init(default_precision_policy=xlb.PrecisionPolicy.FP32FP32, default_backend=ComputeBackend.WARP, velocity_set=vel_set)


def kolmogorov(stepper, grid, ny, f0, omega, steps, length_sq=None):
    """Drive F_x = f0 sin(2 pi y / ny) in a periodic 4 x ny x 4 box; return u_x(y) with the half-force shift."""
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
    profile = f0 * np.sin(2.0 * np.pi * np.arange(ny) / ny)
    force = np.zeros((3,) + tuple(grid.shape), dtype=np.float32)
    force[0] = profile[None, :, None]
    stepper.body_force.assign(force)
    if length_sq is not None:
        stepper.turbulence_length_sq.assign(np.broadcast_to(length_sq[None, None, :, None], (1,) + tuple(grid.shape)).astype(np.float32))
    for step in range(steps):
        f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, omega, step)
        f_0, f_1 = f_1, f_0
    rho = grid.create_field(cardinality=1)
    u = grid.create_field(cardinality=3)
    rho, u = Macroscopic()(f_0, rho, u)
    return u.numpy()[0, 1, :, 1] + 0.5 * profile / rho.numpy()[0, 1, :, 1], profile


@pytest.mark.parametrize("forcing_scheme", ["guo", "exact_difference"])
def test_regularized_bgk_kolmogorov_laminar(forcing_scheme):
    """Without a length scale RegularizedBGK reproduces the laminar Kolmogorov profile."""
    init_xlb_env(xlb.velocity_set.D3Q19)
    ny, omega, f0 = 32, 1.0, 1.0e-6
    nu = (1.0 / omega - 0.5) / 3.0
    grid = grid_factory((4, ny, 4))
    stepper = IncompressibleNavierStokesStepper(grid, [], collision_type="RegularizedBGK", body_force_field=True, forcing_scheme=forcing_scheme)
    ux, profile = kolmogorov(stepper, grid, ny, f0, omega, 4000)
    k = 2.0 * np.pi / ny
    expected = profile / (nu * k * k)
    assert np.allclose(ux, expected, rtol=0.0, atol=0.005 * np.abs(expected).max())


def eddy_viscosity_kolmogorov(f0, ny, nu0, length_sq):
    """Steady Kolmogorov flow of a fluid with viscosity nu0 + l^2 |du/dy|.

    Integrating the momentum balance once, (nu0 + l^2 |u'|) u' = G(y) + C with
    G(y) = (f0 / k) cos(k y), and the constant C makes u periodic. The stress sits on the
    half-integer points between nodes; u has zero mean.
    """
    k = 2.0 * np.pi / ny
    y_half = np.arange(ny) + 0.5
    ell_sq = 0.5 * (length_sq + np.roll(length_sq, -1))

    def slope(c):
        g = f0 / k * np.cos(k * y_half) + c
        return np.sign(g) * (-nu0 + np.sqrt(nu0**2 + 4.0 * ell_sq * np.abs(g))) / (2.0 * ell_sq)

    lo, hi = -f0 / k, f0 / k
    for _ in range(200):
        c = 0.5 * (lo + hi)
        if slope(c).sum() > 0.0:
            hi = c
        else:
            lo = c
    u = np.concatenate([[0.0], np.cumsum(slope(c))[:-1]])
    return u - u.mean()


@pytest.mark.parametrize("forcing_scheme", ["guo", "exact_difference"])
def test_turbulence_length_field_eddy_viscosity(forcing_scheme):
    """A per-cell length scale gives the eddy viscosity l^2 |S|: steady Kolmogorov flow with a
    length scale varying across the box matches the 1D solution."""
    init_xlb_env(xlb.velocity_set.D3Q19)
    ny, omega, f0 = 32, 1.8, 1.0e-5
    nu0 = (1.0 / omega - 0.5) / 3.0
    length_sq = 10.0 + 6.0 * np.cos(2.0 * np.pi * np.arange(ny) / ny + 0.7)
    grid = grid_factory((4, ny, 4))
    stepper = IncompressibleNavierStokesStepper(
        grid,
        [],
        collision_type="RegularizedBGK",
        body_force_field=True,
        forcing_scheme=forcing_scheme,
        turbulence_length_field=True,
    )
    ux, _ = kolmogorov(stepper, grid, ny, f0, omega, 15000, length_sq=length_sq)
    expected = eddy_viscosity_kolmogorov(f0, ny, nu0, length_sq)
    laminar_peak = f0 / (nu0 * (2.0 * np.pi / ny) ** 2)
    assert np.abs(expected).max() < 0.8 * laminar_peak  # the eddy viscosity matters here
    assert np.allclose(ux - ux.mean(), expected, rtol=0.0, atol=0.02 * np.abs(expected).max())


def test_smagorinsky_floor():
    """RegularizedBGK(smagorinsky_coef=C) uses max(l^2, C^2)."""
    init_xlb_env(xlb.velocity_set.D3Q19)
    ny, omega, f0 = 32, 1.8, 1.0e-5
    nu0 = (1.0 / omega - 0.5) / 3.0
    grid = grid_factory((4, ny, 4))
    collision = RegularizedBGK(smagorinsky_coef=1.5)
    stepper = IncompressibleNavierStokesStepper(grid, [], collision_type=collision, body_force_field=True, forcing_scheme="guo")
    ux, _ = kolmogorov(stepper, grid, ny, f0, omega, 15000)
    expected = eddy_viscosity_kolmogorov(f0, ny, nu0, np.full(ny, 1.5**2))
    assert np.allclose(ux - ux.mean(), expected, rtol=0.0, atol=0.02 * np.abs(expected).max())


def test_turbulence_length_options_are_validated():
    init_xlb_env(xlb.velocity_set.D3Q19)
    grid = grid_factory((4, 4, 4))
    with pytest.raises(ValueError):
        IncompressibleNavierStokesStepper(grid, [], collision_type="BGK", turbulence_length_field=True)
    with pytest.raises(ValueError):
        IncompressibleNavierStokesStepper(grid, [], collision_type="RegularizedBGK", force_vector=np.array([1e-5, 0.0, 0.0]))
    with pytest.raises(ValueError):
        IncompressibleNavierStokesStepper(grid, [], collision_type="NotACollision")
    stepper = IncompressibleNavierStokesStepper(grid, [], collision_type="RegularizedBGK")
    assert stepper.uses_cell_fields


if __name__ == "__main__":
    pytest.main()
