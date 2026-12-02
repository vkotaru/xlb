"""Immersed boundary stepper (Warp backend)."""

import pytest
import numpy as np
import warp as wp
import xlb
from xlb.compute_backend import ComputeBackend
from xlb.grid import grid_factory
from xlb.helper import initialize_eq
from xlb.operator.macroscopic import Macroscopic
from xlb.operator.sponge import SpongeLayer
from xlb.operator.stepper import IBMStepper


def init_xlb_env(precision_policy=xlb.PrecisionPolicy.FP64FP64):
    vel_set = xlb.velocity_set.D3Q19(precision_policy=precision_policy, compute_backend=ComputeBackend.WARP)
    xlb.init(default_precision_policy=precision_policy, default_backend=ComputeBackend.WARP, velocity_set=vel_set)


def plate_markers(center, side, spacing):
    """A square sheet of markers normal to x, with the area each one represents."""
    n = int(np.ceil(side / spacing))
    a = (np.arange(n) + 0.5) * side / n - side / 2
    A, B = np.meshgrid(a, a, indexing="ij")
    points = np.stack([np.full(A.size, center[0]), A.ravel() + center[1], B.ravel() + center[2]], axis=1)
    return points.astype(np.float32), np.full(len(points), (side / n) ** 2, dtype=np.float32)


def total_momentum(grid, f):
    rho = grid.create_field(cardinality=1)
    u = grid.create_field(cardinality=3)
    rho, u = Macroscopic()(f, rho, u)
    return (rho.numpy() * u.numpy()).sum(axis=(1, 2, 3))


def uniform_flow(stepper, grid, f_0, u0):
    n = grid.shape
    rho = grid.create_field(cardinality=1, fill_value=1.0)
    u = grid.create_field(cardinality=3)
    u.assign(np.broadcast_to(np.asarray(u0, dtype=np.float64)[:, None, None, None], (3,) + tuple(n)).copy())
    return initialize_eq(f_0, grid, stepper.velocity_set, stepper.precision_policy, stepper.compute_backend, rho=rho, u=u)


@pytest.mark.parametrize("ibm_kernel", ["trilinear", "peskin4"])
@pytest.mark.parametrize("collision_type,forcing_scheme", [("BGK", "guo"), ("RegularizedBGK", "guo"), ("BGK", "exact_difference")])
def test_marker_forces_are_the_momentum_removed_from_the_fluid(ibm_kernel, collision_type, forcing_scheme):
    """In a periodic box the fluid momentum changes each step by exactly sum_k F_k A_k, the
    force the markers exert on it; the force on the body is minus that."""
    init_xlb_env()
    n = 24
    grid = grid_factory((n, n, n))
    stepper = IBMStepper(
        grid,
        [],
        collision_type=collision_type,
        forcing_scheme=forcing_scheme,
        ibm_scheme="direct_forcing",
        ibm_kernel=ibm_kernel,
        ibm_max_iterations=3,
    )
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
    f_0 = uniform_flow(stepper, grid, f_0, (0.03, 0.01, 0.0))
    points, areas_np = plate_markers((n / 2 + 0.3, n / 2 - 0.2, n / 2 + 0.1), 8.0, 0.7)
    vertices = wp.array(points, dtype=wp.vec3)
    areas = wp.array(areas_np, dtype=float)
    velocities = wp.zeros(len(points), dtype=wp.vec3)

    previous = total_momentum(grid, f_0)
    for step in range(5):
        f_0, f_1, forces = stepper(f_0, f_1, vertices, areas, velocities, bc_mask, missing_mask, 1.6, step)
        f_0, f_1 = f_1, f_0
        current = total_momentum(grid, f_0)
        injected = (forces.numpy() * areas_np[:, None]).sum(axis=0)
        assert np.allclose(current - previous, injected, rtol=1e-5, atol=1e-9)
        force, moment = stepper.body_wrench(vertices, areas, reference_point=(0.0, 0.0, 0.0))
        assert np.allclose(force, -injected, rtol=1e-5, atol=1e-9)
        expected_moment = -np.cross(points.astype(np.float64), forces.numpy() * areas_np[:, None]).sum(axis=0)
        assert np.allclose(moment, expected_moment, rtol=1e-4, atol=1e-9)
        previous = current
    # The plate faces the flow: drag along +x on the body
    assert force[0] > 0.0


def test_markers_approach_their_velocity():
    """The forcing sweeps drive the fluid velocity interpolated at the markers toward theirs.

    The residual before the last sweep is half the last force increment over rho; its RMS over
    the markers of a plate facing a uniform flow decays with the number of sweeps."""
    init_xlb_env()
    n, u0 = 24, 0.03
    points, areas_np = plate_markers((n / 2, n / 2, n / 2), 8.0, 0.7)
    residuals = []
    for sweeps in (2, 16):
        grid = grid_factory((n, n, n))
        stepper = IBMStepper(grid, [], ibm_scheme="direct_forcing", ibm_kernel="trilinear", ibm_max_iterations=sweeps)
        f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
        f_0 = uniform_flow(stepper, grid, f_0, (u0, 0.0, 0.0))
        vertices = wp.array(points, dtype=wp.vec3)
        areas = wp.array(areas_np, dtype=float)
        velocities = wp.zeros(len(points), dtype=wp.vec3)
        stepper(f_0, f_1, vertices, areas, velocities, bc_mask, missing_mask, 1.6, 0)
        mismatch = np.linalg.norm(stepper._s_lagr_dforces.numpy(), axis=1) / 2.0 / u0
        residuals.append(np.sqrt(np.mean(mismatch**2)))
    assert residuals[1] < 0.25 * residuals[0]
    assert residuals[1] < 0.02


def test_wrench_average_and_buffers_are_reused():
    init_xlb_env(xlb.PrecisionPolicy.FP32FP32)
    n = 20
    grid = grid_factory((n, n, n))
    stepper = IBMStepper(grid, [], ibm_scheme="direct_forcing", ibm_max_iterations=2)
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
    f_0 = uniform_flow(stepper, grid, f_0, (0.02, 0.0, 0.0))
    points, areas_np = plate_markers((n / 2, n / 2, n / 2), 6.0, 0.7)
    vertices = wp.array(points, dtype=wp.vec3)
    areas = wp.array(areas_np, dtype=float)
    velocities = wp.zeros(len(points), dtype=wp.vec3)
    stepper.reset_wrench_average(reference_point=(n / 2, n / 2, n / 2))
    forces_seen, total = [], np.zeros(3)
    for step in range(4):
        f_0, f_1, forces = stepper(f_0, f_1, vertices, areas, velocities, bc_mask, missing_mask, 1.2, step)
        f_0, f_1 = f_1, f_0
        forces_seen.append(forces)
        total += stepper.body_wrench(vertices, areas)[0]
    mean_force, _ = stepper.mean_wrench()
    assert np.allclose(mean_force, total / 4, rtol=1e-4)
    assert all(f is forces_seen[0] for f in forces_seen)
    assert stepper.mean_wrench()[0].tolist() == [0.0, 0.0, 0.0]


def test_direct_forcing_composes_with_cell_fields():
    """Body force, sponge and IBM force all act through the one fluid kernel: the momentum budget
    in a periodic box includes both forces."""
    init_xlb_env()
    n = 20
    grid = grid_factory((n, n, n))
    stepper = IBMStepper(
        grid,
        [],
        collision_type="RegularizedBGK",
        ibm_scheme="direct_forcing",
        body_force_field=True,
        turbulence_length_field=True,
        sponge=SpongeLayer(),
    )
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
    body_force = np.zeros((3, n, n, n))
    body_force[2, :, :, : n // 2] = 2e-5
    stepper.body_force.assign(body_force)
    stepper.turbulence_length_sq.fill_(0.5)
    points, areas_np = plate_markers((n / 2, n / 2, n / 2), 6.0, 0.7)
    vertices = wp.array(points, dtype=wp.vec3)
    areas = wp.array(areas_np, dtype=float)
    velocities = wp.array(np.tile([0.01, 0.0, 0.0], (len(points), 1)).astype(np.float32), dtype=wp.vec3)
    previous = total_momentum(grid, f_0)
    for step in range(3):
        f_0, f_1, forces = stepper(f_0, f_1, vertices, areas, velocities, bc_mask, missing_mask, 1.5, step)
        f_0, f_1 = f_1, f_0
        current = total_momentum(grid, f_0)
        injected = (forces.numpy() * areas_np[:, None]).sum(axis=0) + body_force.sum(axis=(1, 2, 3))
        assert np.allclose(current - previous, injected, rtol=1e-5, atol=1e-9)
        previous = current


def test_box_from_static_markers_or_given_bounds_gives_the_same_result():
    init_xlb_env()
    n = 20
    points, areas_np = plate_markers((n / 2, n / 2, n / 2), 6.0, 0.7)
    results = []
    for static, bounds in ((False, None), (True, None), (False, (points.min(axis=0) - 0.5, points.max(axis=0) + 0.5))):
        grid = grid_factory((n, n, n))
        stepper = IBMStepper(grid, [], ibm_scheme="direct_forcing", ibm_static_markers=static)
        stepper.marker_bounds = bounds
        f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
        f_0 = uniform_flow(stepper, grid, f_0, (0.02, 0.0, 0.01))
        vertices = wp.array(points, dtype=wp.vec3)
        areas = wp.array(areas_np, dtype=float)
        velocities = wp.zeros(len(points), dtype=wp.vec3)
        for step in range(3):
            f_0, f_1, forces = stepper(f_0, f_1, vertices, areas, velocities, bc_mask, missing_mask, 1.2, step)
            f_0, f_1 = f_1, f_0
        results.append(f_0.numpy())
    assert np.array_equal(results[0], results[1])
    assert np.array_equal(results[0], results[2])


def test_velocity_target_scheme_still_runs():
    init_xlb_env(xlb.PrecisionPolicy.FP32FP32)
    n = 16
    grid = grid_factory((n, n, n))
    stepper = IBMStepper(grid, [], ibm_max_iterations=2)
    assert stepper.ibm_scheme == "velocity_target"
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
    points, areas_np = plate_markers((n / 2, n / 2, n / 2), 4.0, 0.7)
    vertices = wp.array(points, dtype=wp.vec3)
    areas = wp.array(areas_np, dtype=float)
    velocities = wp.zeros(len(points), dtype=wp.vec3)
    f_0, f_1, forces = stepper(f_0, f_1, vertices, areas, velocities, bc_mask, missing_mask, 1.0, 0)
    assert forces.shape[0] == len(points)
    with pytest.raises(RuntimeError):
        stepper.body_wrench(vertices, areas)


def test_ibm_options_are_validated():
    init_xlb_env(xlb.PrecisionPolicy.FP32FP32)
    grid = grid_factory((8, 8, 8))
    with pytest.raises(ValueError):
        IBMStepper(grid, [], ibm_scheme="penalty")
    with pytest.raises(ValueError):
        IBMStepper(grid, [], ibm_scheme="direct_forcing", ibm_kernel="gaussian")


if __name__ == "__main__":
    pytest.main()
