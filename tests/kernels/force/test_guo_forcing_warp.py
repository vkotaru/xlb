import pytest
import numpy as np
import warp as wp
import xlb
from xlb.compute_backend import ComputeBackend
from xlb.operator.force import GuoForcing
from xlb.grid import grid_factory
from xlb import DefaultConfig


def init_xlb_env(velocity_set):
    vel_set = velocity_set(precision_policy=xlb.PrecisionPolicy.FP32FP32, compute_backend=ComputeBackend.WARP)
    xlb.init(
        default_precision_policy=xlb.PrecisionPolicy.FP32FP32,
        default_backend=ComputeBackend.WARP,
        velocity_set=vel_set,
    )


def guo_source_reference(c, w, u, force, omega):
    """Guo et al. (2002) source term, written out per population."""
    cu = np.einsum("dq,d...->q...", c, u)
    cf = np.einsum("dq,d...->q...", c, force)
    uf = np.sum(u * force, axis=0)
    w = w.reshape((-1,) + (1,) * (u.ndim - 1))
    return (1.0 - 0.5 * omega) * w * (3.0 * (cf - uf) + 9.0 * cu * cf)


@pytest.mark.parametrize(
    "dim,velocity_set,grid_shape,omega",
    [
        (2, xlb.velocity_set.D2Q9, (16, 16), 1.0),
        (3, xlb.velocity_set.D3Q19, (8, 8, 8), 1.6),
        (3, xlb.velocity_set.D3Q27, (8, 8, 8), 0.7),
    ],
)
def test_guo_forcing_warp(dim, velocity_set, grid_shape, omega):
    init_xlb_env(velocity_set)
    grid = grid_factory(grid_shape)
    vs = DefaultConfig.velocity_set
    rng = np.random.default_rng(0)
    shape = tuple(grid.shape) if dim == 3 else tuple(grid.shape) + (1,)
    u_np = rng.uniform(-0.1, 0.1, (dim,) + shape).astype(np.float32)
    f_np = rng.uniform(-1e-3, 1e-3, (dim,) + shape).astype(np.float32)

    u = grid.create_field(cardinality=dim)
    force = grid.create_field(cardinality=dim)
    source = grid.create_field(cardinality=vs.q)
    u.assign(u_np)
    force.assign(f_np)
    source = GuoForcing()(u, force, source, omega)

    expected = guo_source_reference(vs._c.astype(np.float64), vs._w, u_np.astype(np.float64), f_np.astype(np.float64), omega)
    assert np.allclose(source.numpy(), expected, atol=1e-7)
    # The source adds momentum (1 - omega / 2) F and no mass
    c = vs._c.astype(np.float64)
    assert np.allclose(source.numpy().sum(axis=0), 0.0, atol=1e-7)
    assert np.allclose(np.einsum("dq,q...->d...", c, source.numpy()), (1.0 - 0.5 * omega) * f_np, atol=1e-7)


if __name__ == "__main__":
    pytest.main()
