"""
Regularised BGK collision with an eddy viscosity from a per-cell turbulence length scale.
"""

from functools import partial
from typing import Any

import jax.numpy as jnp
import warp as wp
from jax import jit

from xlb.compute_backend import ComputeBackend
from xlb.operator.collision.collision import Collision
from xlb.operator import Operator


class RegularizedBGK(Collision):
    r"""Regularised BGK collision with a length-scale eddy viscosity and Guo forcing.

    The non-equilibrium populations are replaced by their projection onto the second-order
    Hermite polynomial (Latt & Chopard 2006),

    .. math::

        f_i^{\mathrm{neq}} = \frac{w_i}{2 c_s^4} \mathbf{Q}_i : \boldsymbol{\Pi}^{\mathrm{neq}}
                           - \frac{w_i}{2 c_s^2} \mathbf{c}_i \cdot \mathbf{F},
        \qquad
        \boldsymbol{\Pi}^{\mathrm{neq}} = \sum_i \mathbf{c}_i \mathbf{c}_i (f_i - f_i^{\mathrm{eq}}),
        \qquad \mathbf{Q}_i = \mathbf{c}_i \mathbf{c}_i - c_s^2 \mathbf{I}.

    The second term is the first-order non-equilibrium moment that the Guo scheme implies:
    with the equilibrium evaluated at :math:`\mathbf{u} = (\mathbf{m} + \mathbf{F}/2)/\rho`,
    :math:`\sum_i \mathbf{c}_i (f_i - f_i^{\mathrm{eq}}) = -\mathbf{F}/2`. A regularisation that
    keeps only the second-order part discards it and loses a fraction ``(1 - 1/tau) / 2`` of the
    force every step, which approaches one half as ``tau -> 1/2``.

    The relaxation time comes from an eddy viscosity :math:`\nu_t = \ell^2 |\bar{S}|` with the
    strain rate taken from the non-equilibrium stress (Hou et al. 1996; Malaspinas & Sagaut 2012):

    .. math::

        \tau = \tfrac12 \left(\tau_0 + \sqrt{\tau_0^2 + 18\sqrt{2}\,\ell^2
               |\boldsymbol{\Pi}^{\mathrm{neq}}| / \rho}\right),
        \qquad \ell^2 = \max(\ell^2_{\mathrm{cell}}, C_s^2),

    where :math:`\tau_0 = 1/\omega` carries the molecular viscosity,
    :math:`|\boldsymbol{\Pi}| = \sqrt{\boldsymbol{\Pi}:\boldsymbol{\Pi}}`, :math:`\ell^2_{\mathrm{cell}}`
    is a per-cell squared length scale in lattice units (a mixing length, or any user
    prescription) and :math:`C_s` (``smagorinsky_coef``) sets a Smagorinsky floor with filter
    width one cell. With :math:`\ell = 0` the collision is plain regularised BGK.

    The collision returns

    .. math::

        f_i^{\mathrm{out}} = f_i^{\mathrm{eq}} + \left(1 - \frac{1}{\tau}\right) f_i^{\mathrm{neq}}
        + \left(1 - \frac{1}{2\tau}\right) w_i
        \left[\frac{(\mathbf{c}_i - \mathbf{u}) \cdot \mathbf{F}}{c_s^2}
        + \frac{(\mathbf{c}_i \cdot \mathbf{u})(\mathbf{c}_i \cdot \mathbf{F})}{c_s^4}\right].

    Inputs: populations ``f``, equilibrium ``feq`` at ``(rho, u)``, density ``rho``, velocity ``u``
    (the physical one, including ``F / (2 rho)``), force density ``force``, squared length scale
    ``length_sq`` and ``omega``. With ``force = 0`` the forcing terms vanish.

    Parameters
    ----------
    smagorinsky_coef : float
        Smagorinsky constant of the floor on the length scale (default 0, no floor).

    References
    ----------
    Latt, J., & Chopard, B. (2006). Lattice Boltzmann method with regularized pre-collision
    distribution functions. Mathematics and Computers in Simulation, 72(2-6), 165-168.
    Hou, S., Sterling, J., Chen, S., & Doolen, G. D. (1996). A lattice Boltzmann subgrid model for
    high Reynolds number flows. Fields Institute Communications, 6, 151-166.
    Malaspinas, O., & Sagaut, P. (2012). Consistent subgrid scale modelling for lattice Boltzmann
    methods. Journal of Fluid Mechanics, 700, 514-542.
    Guo, Z., Zheng, C., & Shi, B. (2002). Discrete lattice effects on the forcing term in the
    lattice Boltzmann method. Physical Review E, 65(4), 046308.
    """

    #: The functional takes ``(f, feq, rho, u, force, length_sq, omega)``.
    supports_cell_fields = True

    def __init__(self, velocity_set=None, precision_policy=None, compute_backend=None, smagorinsky_coef: float = 0.0):
        self.smagorinsky_coef = float(smagorinsky_coef)
        super().__init__(velocity_set, precision_policy, compute_backend)

    @Operator.register_backend(ComputeBackend.JAX)
    @partial(jit, static_argnums=(0,))
    def jax_implementation(self, f, feq, rho, u, force, length_sq, omega):
        vs = self.velocity_set
        bshape = (-1,) + (1,) * (len(u.shape) - 1)
        w = vs.w.reshape(bshape)
        c = vs.c_float
        pi_neq = jnp.tensordot(vs.cc, f - feq, axes=(0, 0))
        if vs.d == 3:
            diag, offdiag = (0, 3, 5), (1, 2, 4)
        else:
            diag, offdiag = (0, 2), (1,)
        pi_norm = jnp.sqrt(jnp.sum(pi_neq[diag, ...] ** 2, axis=0) + 2.0 * jnp.sum(pi_neq[offdiag, ...] ** 2, axis=0))
        ell_sq = jnp.maximum(length_sq, self.smagorinsky_coef**2)
        tau0 = 1.0 / omega
        tau = 0.5 * (tau0 + jnp.sqrt(tau0 * tau0 + 18.0 * jnp.sqrt(2.0) * ell_sq * pi_norm / rho))
        cf = jnp.tensordot(c, force, axes=(0, 0))
        cu = jnp.tensordot(c, u, axes=(0, 0))
        uf = jnp.sum(u * force, axis=0, keepdims=True)
        fneq = 4.5 * w * jnp.tensordot(vs.qi, pi_neq, axes=(1, 0)) - 1.5 * w * cf
        source = (1.0 - 0.5 / tau) * w * (3.0 * (cf - uf) + 9.0 * cu * cf)
        return feq + (1.0 - 1.0 / tau) * fneq + source

    def _construct_warp(self):
        _d = self.velocity_set.d
        _q = self.velocity_set.q
        _c = self.velocity_set.c_float
        _w = self.velocity_set.w
        _cc = self.velocity_set.cc
        _qi = self.velocity_set.qi
        _pi_dim = _d * (_d + 1) // 2
        _f_vec = wp.types.vector(length=_q, dtype=self.compute_dtype)
        _u_vec = wp.types.vector(length=_d, dtype=self.compute_dtype)
        _pi_vec = wp.types.vector(length=_pi_dim, dtype=self.compute_dtype)
        _floor_sq = self.compute_dtype(self.smagorinsky_coef * self.smagorinsky_coef)
        _eddy_coef = self.compute_dtype(18.0 * 2.0**0.5)

        @wp.func
        def functional(f: Any, feq: Any, rho: Any, u: Any, force: Any, length_sq: Any, omega: Any):
            fneq = f - feq
            pi_neq = _pi_vec()
            for a in range(_pi_dim):
                pi_neq[a] = self.compute_dtype(0.0)
                for l in range(_q):
                    pi_neq[a] += _cc[l, a] * fneq[l]

            # |Pi|^2 = Pi:Pi, with the off-diagonal entries counted twice
            pi_sq = self.compute_dtype(0.0)
            if wp.static(_d == 3):
                pi_sq = pi_neq[0] * pi_neq[0] + pi_neq[3] * pi_neq[3] + pi_neq[5] * pi_neq[5]
                pi_sq += self.compute_dtype(2.0) * (pi_neq[1] * pi_neq[1] + pi_neq[2] * pi_neq[2] + pi_neq[4] * pi_neq[4])
            else:
                pi_sq = pi_neq[0] * pi_neq[0] + pi_neq[2] * pi_neq[2] + self.compute_dtype(2.0) * pi_neq[1] * pi_neq[1]

            ell_sq = wp.max(self.compute_dtype(length_sq), _floor_sq)
            tau0 = self.compute_dtype(1.0) / self.compute_dtype(omega)
            tau = self.compute_dtype(0.5) * (tau0 + wp.sqrt(tau0 * tau0 + _eddy_coef * ell_sq * wp.sqrt(pi_sq) / rho))

            relax = self.compute_dtype(1.0) - self.compute_dtype(1.0) / tau
            source_coef = self.compute_dtype(1.0) - self.compute_dtype(0.5) / tau
            uf = wp.dot(u, force)
            fout = _f_vec()
            for l in range(_q):
                q_pi = self.compute_dtype(0.0)
                for a in range(_pi_dim):
                    q_pi += _qi[l, a] * pi_neq[a]
                cu = self.compute_dtype(0.0)
                cf = self.compute_dtype(0.0)
                for d in range(_d):
                    cu += _c[d, l] * u[d]
                    cf += _c[d, l] * force[d]
                fneq_reg = _w[l] * (self.compute_dtype(4.5) * q_pi - self.compute_dtype(1.5) * cf)
                source = source_coef * _w[l] * (self.compute_dtype(3.0) * (cf - uf) + self.compute_dtype(9.0) * cu * cf)
                fout[l] = feq[l] + relax * fneq_reg + source
            return fout

        @wp.kernel
        def kernel(
            f: wp.array4d(dtype=Any),
            feq: wp.array4d(dtype=Any),
            rho: wp.array4d(dtype=Any),
            u: wp.array4d(dtype=Any),
            force: wp.array4d(dtype=Any),
            length_sq: wp.array4d(dtype=Any),
            fout: wp.array4d(dtype=Any),
            omega: Any,
        ):
            i, j, k = wp.tid()
            _f = _f_vec()
            _feq = _f_vec()
            for l in range(_q):
                _f[l] = self.compute_dtype(f[l, i, j, k])
                _feq[l] = self.compute_dtype(feq[l, i, j, k])
            _u = _u_vec()
            _force = _u_vec()
            for d in range(_d):
                _u[d] = self.compute_dtype(u[d, i, j, k])
                _force[d] = self.compute_dtype(force[d, i, j, k])
            _fout = functional(_f, _feq, self.compute_dtype(rho[0, i, j, k]), _u, _force, self.compute_dtype(length_sq[0, i, j, k]), omega)
            for l in range(_q):
                fout[l, i, j, k] = self.store_dtype(_fout[l])

        return functional, kernel

    @Operator.register_backend(ComputeBackend.WARP)
    def warp_implementation(self, f, feq, rho, u, force, length_sq, fout, omega):
        wp.launch(self.warp_kernel, inputs=[f, feq, rho, u, force, length_sq, fout, omega], dim=f.shape[1:])
        return fout
