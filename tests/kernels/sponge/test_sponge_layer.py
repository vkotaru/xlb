import pytest
import numpy as np
import jax.numpy as jnp
import xlb
from xlb.compute_backend import ComputeBackend
from xlb.operator.sponge import SpongeLayer
from xlb.grid import grid_factory
from xlb import DefaultConfig


def init_xlb_env(velocity_set, backend):
    vel_set = velocity_set(precision_policy=xlb.PrecisionPolicy.FP64FP64, compute_backend=backend)
    xlb.init(default_precision_policy=xlb.PrecisionPolicy.FP64FP64, default_backend=backend, velocity_set=vel_set)


def equilibrium(vs, rho, u):
    c = vs._c.astype(np.float64)
    w = vs._w.reshape((-1,) + (1,) * (u.ndim - 1))
    cu = np.einsum("dq,d...->q...", c, u)
    return rho * w * (1.0 + 3.0 * cu + 4.5 * cu**2 - 1.5 * np.sum(u**2, axis=0))


@pytest.mark.parametrize("backend", [ComputeBackend.JAX, ComputeBackend.WARP])
@pytest.mark.parametrize("velocity_set,grid_shape", [(xlb.velocity_set.D2Q9, (5, 4)), (xlb.velocity_set.D3Q19, (3, 4, 5))])
def test_sponge_layer_against_reference(backend, velocity_set, grid_shape):
    init_xlb_env(velocity_set, backend)
    vs = DefaultConfig.velocity_set
    d = vs.d
    shape = tuple(grid_shape) if d == 3 or backend == ComputeBackend.JAX else tuple(grid_shape) + (1,)
    rng = np.random.default_rng(0)
    rho = 1.0 + rng.uniform(-0.05, 0.05, (1,) + shape)
    u = rng.uniform(-0.05, 0.05, (d,) + shape)
    f = equilibrium(vs, rho, u) * (1.0 + 0.01 * rng.uniform(-1.0, 1.0, (vs.q,) + shape))
    strength = rng.uniform(0.0, 1.0, (1,) + shape)
    strength.flat[0] = 0.0
    strength.flat[1] = 1.0
    rho_far, u_far = 1.02, np.array([0.03, -0.01, 0.02][:d])

    sponge = SpongeLayer(rho_far=rho_far, u_far=u_far)
    if backend == ComputeBackend.JAX:
        fout = np.asarray(sponge(*(jnp.asarray(a) for a in (f, rho, u, strength))))
    else:
        grid = grid_factory(grid_shape)
        fields = []
        for a in (f, rho, u, strength):
            field = grid.create_field(cardinality=a.shape[0])
            field.assign(a)
            fields.append(field)
        fout = sponge(*fields, grid.create_field(cardinality=vs.q)).numpy()

    s = strength
    rho_s = rho_far + (1.0 - s) * (rho - rho_far)
    u_s = (1.0 - s) * u + s * u_far.reshape((-1,) + (1,) * len(shape))
    expected = (1.0 - s) * f + s * equilibrium(vs, rho_s, u_s)
    assert np.allclose(fout, expected, rtol=1e-12, atol=1e-14)
    # s = 0 leaves the cell alone; s = 1 sets it to the far-field equilibrium
    idx0 = np.unravel_index(0, shape)
    idx1 = np.unravel_index(1, shape)
    assert np.allclose(fout[(slice(None),) + idx0], f[(slice(None),) + idx0])
    far = equilibrium(vs, np.full((1, 1), rho_far), u_far.reshape(-1, 1))[:, 0]
    assert np.allclose(fout[(slice(None),) + idx1], far)


def test_strength_profile():
    s = SpongeLayer.strength_profile((20, 10, 8), (True, False, True, True, False, False), thickness=4, max_strength=0.2)
    assert s.shape == (20, 10, 8) and s.dtype == np.float32
    assert s[0, 5, 4] == pytest.approx(0.2)
    assert s[1, 5, 4] == pytest.approx(0.2 * 0.75**2)
    assert s[4, 5, 4] == 0.0
    assert s[19, 5, 4] == 0.0  # x+ is closed
    assert s[10, 9, 4] == pytest.approx(0.2)  # y+ is open
    assert s[10, 5, 0] == 0.0  # z- is closed
    with pytest.raises(ValueError):
        SpongeLayer.strength_profile((20, 10, 8), (True, False), thickness=4, max_strength=0.2)


if __name__ == "__main__":
    pytest.main()
