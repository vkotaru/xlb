import pytest
import numpy as np
import jax.numpy as jnp
import xlb
from xlb.compute_backend import ComputeBackend
from xlb.operator.collision import RegularizedBGK
from xlb.operator.equilibrium import QuadraticEquilibrium
from xlb.grid import grid_factory
from xlb import DefaultConfig


def init_xlb_env(velocity_set, backend):
    vel_set = velocity_set(precision_policy=xlb.PrecisionPolicy.FP64FP64, compute_backend=backend)
    xlb.init(default_precision_policy=xlb.PrecisionPolicy.FP64FP64, default_backend=backend, velocity_set=vel_set)


def random_state(vs, shape, seed=0):
    """Populations near equilibrium plus a force, as float64 numpy arrays."""
    rng = np.random.default_rng(seed)
    d, q = vs.d, vs.q
    rho = 1.0 + rng.uniform(-0.05, 0.05, (1,) + shape)
    u = rng.uniform(-0.05, 0.05, (d,) + shape)
    force = rng.uniform(-1e-3, 1e-3, (d,) + shape)
    c, w = vs._c.astype(np.float64), vs._w.reshape((-1,) + (1,) * len(shape))
    cu = np.einsum("dq,d...->q...", c, u)
    feq = rho * w * (1.0 + 3.0 * cu + 4.5 * cu**2 - 1.5 * np.sum(u**2, axis=0))
    f = feq + 1e-3 * w * rng.uniform(-1.0, 1.0, (q,) + shape)
    length_sq = rng.uniform(0.0, 4.0, (1,) + shape)
    return f, feq, rho, u, force, length_sq


def reference(vs, f, feq, rho, u, force, length_sq, omega, cs):
    """Regularised BGK with eddy viscosity and Guo forcing, one population at a time."""
    c = vs._c.astype(np.float64)
    w = vs._w
    d, q = vs.d, vs.q
    out = np.empty_like(f)
    for idx in np.ndindex(f.shape[1:]):
        fn = f[(slice(None),) + idx] - feq[(slice(None),) + idx]
        pi = np.einsum("aq,bq,q->ab", c, c, fn)
        r, uu, ff = rho[(0,) + idx], u[(slice(None),) + idx], force[(slice(None),) + idx]
        ell_sq = max(length_sq[(0,) + idx], cs * cs)
        tau0 = 1.0 / omega
        tau = 0.5 * (tau0 + np.sqrt(tau0**2 + 18.0 * np.sqrt(2.0) * ell_sq * np.sqrt(np.sum(pi * pi)) / r))
        for i in range(q):
            ci = c[:, i]
            qi = np.outer(ci, ci) - np.eye(d) / 3.0
            fneq = w[i] * 4.5 * np.sum(qi * pi) - 1.5 * w[i] * ci @ ff
            src = (1.0 - 0.5 / tau) * w[i] * (3.0 * (ci - uu) @ ff + 9.0 * (ci @ uu) * (ci @ ff))
            out[(i,) + idx] = feq[(i,) + idx] + (1.0 - 1.0 / tau) * fneq + src
    return out


CASES = [
    (xlb.velocity_set.D2Q9, (6, 5)),
    (xlb.velocity_set.D3Q19, (4, 3, 5)),
    (xlb.velocity_set.D3Q27, (3, 4, 3)),
]


@pytest.mark.parametrize("velocity_set,grid_shape", CASES)
@pytest.mark.parametrize("backend", [ComputeBackend.JAX, ComputeBackend.WARP])
@pytest.mark.parametrize("omega,cs", [(1.9, 0.0), (1.2, 0.16)])
def test_regularized_bgk_against_reference(velocity_set, grid_shape, backend, omega, cs):
    init_xlb_env(velocity_set, backend)
    vs = DefaultConfig.velocity_set
    grid = grid_factory(grid_shape)
    field_shape = tuple(grid_shape) if len(grid_shape) == 3 or backend == ComputeBackend.JAX else tuple(grid_shape) + (1,)
    f, feq, rho, u, force, length_sq = random_state(vs, field_shape)
    collision = RegularizedBGK(smagorinsky_coef=cs)
    if backend == ComputeBackend.JAX:
        fout = np.asarray(collision(*(jnp.asarray(a) for a in (f, feq, rho, u, force, length_sq)), omega))
    else:
        fields = []
        for a in (f, feq, rho, u, force, length_sq):
            field = grid.create_field(cardinality=a.shape[0])
            field.assign(a)
            fields.append(field)
        fout_field = grid.create_field(cardinality=vs.q)
        fout = collision(*fields, fout_field, omega).numpy()
    expected = reference(vs, f, feq, rho, u, force, length_sq, omega, cs)
    assert np.allclose(fout, expected, rtol=1e-10, atol=1e-13)

    # Mass is conserved and the momentum gains F: sum_i c_i f_i = rho u + F / 2
    c = vs._c.astype(np.float64)
    assert np.allclose(fout.sum(axis=0), rho[0], rtol=1e-12)
    assert np.allclose(np.einsum("dq,q...->d...", c, fout), rho * u + 0.5 * force, atol=1e-12)


@pytest.mark.parametrize("velocity_set,grid_shape", CASES)
def test_regularized_bgk_reduces_to_bgk_on_hermite_stress(velocity_set, grid_shape):
    """With no force, no length scale, and a non-equilibrium part that is purely second order,
    regularised BGK and BGK agree."""
    init_xlb_env(velocity_set, ComputeBackend.JAX)
    vs = DefaultConfig.velocity_set
    f, feq, rho, u, _, _ = random_state(vs, tuple(grid_shape), seed=1)
    rng = np.random.default_rng(2)
    pi = rng.uniform(-1e-3, 1e-3, (vs.d * (vs.d + 1) // 2,) + tuple(grid_shape))
    w = vs._w.reshape((-1,) + (1,) * len(grid_shape))
    f = feq + 4.5 * w * np.tensordot(vs._qi, pi, axes=(1, 0))
    zeros_force = np.zeros_like(u)
    zeros_length = np.zeros_like(rho)
    omega = 1.7
    fout = np.asarray(RegularizedBGK()(*(jnp.asarray(a) for a in (f, feq, rho, u, zeros_force, zeros_length)), omega))
    assert np.allclose(fout, f - omega * (f - feq), atol=1e-14)


if __name__ == "__main__":
    pytest.main()
