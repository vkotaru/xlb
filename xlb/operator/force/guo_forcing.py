"""
Guo forcing source term for a spatially varying body force.
"""

from functools import partial
from typing import Any

import jax.numpy as jnp
import warp as wp
from jax import jit

from xlb.compute_backend import ComputeBackend
from xlb.operator.operator import Operator


class GuoForcing(Operator):
    r"""Source term of the Guo, Zheng and Shi (2002) forcing scheme for BGK-type collisions.

    For a body-force density :math:`\mathbf{F}` (force per unit volume, lattice units) the
    post-collision populations receive

    .. math::

        S_i = \left(1 - \frac{\omega}{2}\right) w_i
              \left[\frac{(\mathbf{c}_i - \mathbf{u}) \cdot \mathbf{F}}{c_s^2}
              + \frac{(\mathbf{c}_i \cdot \mathbf{u})(\mathbf{c}_i \cdot \mathbf{F})}{c_s^4}\right],

    where :math:`\mathbf{u} = (\sum_i \mathbf{c}_i f_i + \mathbf{F}/2)/\rho` is the physical velocity,
    which is also the velocity the equilibrium is evaluated at. ``omega`` is the relaxation rate
    of the second moments (``1 / tau``).

    Inputs are the velocity ``u`` and force ``force`` (``d`` components each) and ``omega``; the
    output is the ``q``-component source term.

    References
    ----------
    Guo, Z., Zheng, C., & Shi, B. (2002). Discrete lattice effects on the forcing term in the
    lattice Boltzmann method. Physical Review E, 65(4), 046308.
    """

    @Operator.register_backend(ComputeBackend.JAX)
    @partial(jit, static_argnums=(0,))
    def jax_implementation(self, u, force, omega):
        c = self.velocity_set.c_float
        w = self.velocity_set.w.reshape((-1,) + (1,) * (len(u.shape) - 1))
        cu = jnp.tensordot(c, u, axes=(0, 0))
        cf = jnp.tensordot(c, force, axes=(0, 0))
        uf = jnp.sum(u * force, axis=0, keepdims=True)
        return (1.0 - 0.5 * omega) * w * (3.0 * (cf - uf) + 9.0 * cu * cf)

    def _construct_warp(self):
        _q = self.velocity_set.q
        _d = self.velocity_set.d
        _c = self.velocity_set.c_float
        _w = self.velocity_set.w
        _f_vec = wp.types.vector(length=_q, dtype=self.compute_dtype)
        _u_vec = wp.types.vector(length=_d, dtype=self.compute_dtype)

        @wp.func
        def functional(u: Any, force: Any, omega: Any):
            source = _f_vec()
            uf = wp.dot(u, force)
            prefactor = self.compute_dtype(1.0) - self.compute_dtype(0.5) * self.compute_dtype(omega)
            for l in range(_q):
                cu = self.compute_dtype(0.0)
                cf = self.compute_dtype(0.0)
                for d in range(_d):
                    cu += _c[d, l] * u[d]
                    cf += _c[d, l] * force[d]
                source[l] = prefactor * _w[l] * (self.compute_dtype(3.0) * (cf - uf) + self.compute_dtype(9.0) * cu * cf)
            return source

        @wp.kernel
        def kernel(
            u: wp.array4d(dtype=Any),
            force: wp.array4d(dtype=Any),
            source: wp.array4d(dtype=Any),
            omega: Any,
        ):
            i, j, k = wp.tid()
            _u = _u_vec()
            _force = _u_vec()
            for d in range(_d):
                _u[d] = self.compute_dtype(u[d, i, j, k])
                _force[d] = self.compute_dtype(force[d, i, j, k])
            _source = functional(_u, _force, omega)
            for l in range(_q):
                source[l, i, j, k] = self.store_dtype(_source[l])

        return functional, kernel

    @Operator.register_backend(ComputeBackend.WARP)
    def warp_implementation(self, u, force, source, omega):
        wp.launch(self.warp_kernel, inputs=[u, force, source, omega], dim=u.shape[1:])
        return source
