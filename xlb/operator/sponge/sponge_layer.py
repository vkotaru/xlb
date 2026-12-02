"""
Sponge (absorbing) layer that relaxes the flow toward a far-field state.
"""

from functools import partial
from typing import Any

import numpy as np
import jax.numpy as jnp
import warp as wp
from jax import jit

from xlb.compute_backend import ComputeBackend
from xlb.operator.operator import Operator
from xlb.operator.equilibrium import QuadraticEquilibrium


class SpongeLayer(Operator):
    r"""Relax the post-collision populations toward the equilibrium of a far-field state.

    With a per-cell strength :math:`s \in [0, 1]`, the populations become

    .. math::

        f_i \leftarrow (1 - s) f_i + s f_i^{\mathrm{eq}}(\rho_s, \mathbf{u}_s), \qquad
        \rho_s = \rho_\infty + (1 - s)(\rho - \rho_\infty), \qquad
        \mathbf{u}_s = (1 - s)\mathbf{u} + s \mathbf{u}_\infty,

    so density and velocity perturbations from the far field ``(rho_far, u_far)`` decay by a factor
    ``1 - s^2`` per step where the populations are already at equilibrium. Applied in a layer
    along open boundaries, with ``s`` ramped up from zero toward the boundary, this damps outgoing
    vortices and pressure waves before they reach the boundary and reflect.

    Inputs: populations ``f``, density ``rho``, velocity ``u`` and strength ``s``. The far-field
    state is fixed at construction.

    Parameters
    ----------
    rho_far : float
        Far-field density (lattice units).
    u_far : sequence of float
        Far-field velocity (lattice units), ``d`` components; zero by default.
    """

    def __init__(self, rho_far=1.0, u_far=None, velocity_set=None, precision_policy=None, compute_backend=None):
        self.equilibrium = QuadraticEquilibrium(velocity_set, precision_policy, compute_backend)
        d = self.equilibrium.velocity_set.d
        self.rho_far = float(rho_far)
        self.u_far = tuple(float(v) for v in (u_far if u_far is not None else (0.0,) * d))
        if len(self.u_far) != d:
            raise ValueError(f"u_far needs {d} components, got {len(self.u_far)}")
        super().__init__(velocity_set, precision_policy, compute_backend)

    @staticmethod
    def strength_profile(shape, open_faces, thickness, max_strength, exponent=2):
        """Strength field ramping from zero to ``max_strength`` toward the open faces.

        ``s = max_strength * (1 - dist / thickness) ** exponent`` within ``thickness`` cells of the
        nearest open face (``dist = 0`` on the boundary layer of cells), zero elsewhere.

        Parameters
        ----------
        shape : tuple of int
            Grid shape (2 or 3 entries).
        open_faces : sequence of bool
            One flag per face, in the order ``(x-, x+, y-, y+[, z-, z+])``.
        thickness : float
            Layer thickness in cells.
        max_strength : float
            Strength at the boundary, in ``[0, 1]``.
        exponent : float
            Shape of the ramp.

        Returns
        -------
        numpy.ndarray
            Array of ``shape`` (float32).
        """
        shape = tuple(int(n) for n in shape)
        if len(open_faces) != 2 * len(shape):
            raise ValueError(f"open_faces needs {2 * len(shape)} entries for a grid of shape {shape}")
        coords = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
        dist = np.full(shape, np.inf)
        for axis, n in enumerate(shape):
            if open_faces[2 * axis]:
                dist = np.minimum(dist, coords[axis])
            if open_faces[2 * axis + 1]:
                dist = np.minimum(dist, n - 1 - coords[axis])
        ramp = np.clip(1.0 - dist / float(thickness), 0.0, 1.0)
        return (max_strength * ramp**exponent).astype(np.float32)

    @Operator.register_backend(ComputeBackend.JAX)
    @partial(jit, static_argnums=(0,))
    def jax_implementation(self, f, rho, u, strength):
        u_far = jnp.asarray(self.u_far, dtype=u.dtype).reshape((-1,) + (1,) * (len(u.shape) - 1))
        rho_s = self.rho_far + (1.0 - strength) * (rho - self.rho_far)
        u_s = (1.0 - strength) * u + strength * u_far
        return (1.0 - strength) * f + strength * self.equilibrium(rho_s, u_s)

    def _construct_warp(self):
        _d = self.velocity_set.d
        _q = self.velocity_set.q
        _f_vec = wp.types.vector(length=_q, dtype=self.compute_dtype)
        _u_vec = wp.types.vector(length=_d, dtype=self.compute_dtype)
        _rho_far = self.compute_dtype(self.rho_far)
        _u_far = _u_vec(*self.u_far)

        @wp.func
        def functional(f: Any, rho: Any, u: Any, strength: Any):
            s = self.compute_dtype(strength)
            keep = self.compute_dtype(1.0) - s
            rho_s = _rho_far + keep * (rho - _rho_far)
            u_s = keep * u + s * _u_far
            feq = self.equilibrium.warp_functional(rho_s, u_s)
            return keep * f + s * feq

        @wp.kernel
        def kernel(
            f: wp.array4d(dtype=Any),
            rho: wp.array4d(dtype=Any),
            u: wp.array4d(dtype=Any),
            strength: wp.array4d(dtype=Any),
            fout: wp.array4d(dtype=Any),
        ):
            i, j, k = wp.tid()
            _f = _f_vec()
            for l in range(_q):
                _f[l] = self.compute_dtype(f[l, i, j, k])
            _u = _u_vec()
            for d in range(_d):
                _u[d] = self.compute_dtype(u[d, i, j, k])
            _fout = functional(_f, self.compute_dtype(rho[0, i, j, k]), _u, strength[0, i, j, k])
            for l in range(_q):
                fout[l, i, j, k] = self.store_dtype(_fout[l])

        return functional, kernel

    @Operator.register_backend(ComputeBackend.WARP)
    def warp_implementation(self, f, rho, u, strength, fout):
        wp.launch(self.warp_kernel, inputs=[f, rho, u, strength, fout], dim=f.shape[1:])
        return fout
