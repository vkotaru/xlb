from functools import partial
from jax import jit
import numpy as np
import warp as wp
from typing import Any
from contextlib import nullcontext

from xlb.cell_type import BC_SOLID
from xlb.compute_backend import ComputeBackend
from xlb.operator import Operator
from xlb.operator.boundary_condition.boundary_condition_registry import boundary_condition_registry
from xlb.operator.stepper.nse_stepper import IncompressibleNavierStokesStepper
from warp import ScopedTimer


class IBMStepper(IncompressibleNavierStokesStepper):
    """
    Incompressible Navier-Stokes stepper with immersed boundary coupling.

    Called as ``stepper(f_0, f_1, vertices, areas, velocities, bc_mask, missing_mask, omega,
    timestep)`` and returns ``(f_0, f_1, lagrangian_values)``. ``vertices`` are the marker positions,
    ``areas`` the surface area each marker represents and ``velocities`` the velocity the fluid
    should have at each marker, all in lattice units. Two coupling schemes are available
    (``ibm_scheme``); the fluid update is the parent stepper's, so the per-cell options
    (``body_force_field``, ``turbulence_length_field``, ``sponge``, ``forcing_scheme``, a
    ``RegularizedBGK`` collision) pass through ``stepper_kwargs`` and apply with either scheme.

    ``"direct_forcing"``
        Multi-direct forcing (Wang, Fan & Luo 2008; Kang & Hassan 2011) on the forcing scheme of
        the fluid kernel. Node ``(i, j, k)`` sits at position ``(i, j, k)``. Each step:

        1. The post-streaming density and velocity ``u = (m + F_body / 2) / rho`` are computed in
           the box covering the markers' stencils (the only nodes the coupling touches).
        2. For ``ibm_max_iterations`` sweeps, the velocity at each marker is interpolated,
           including half of the IBM force spread so far, ``u_k = sum_x delta(x - X_k)
           (u(x) + F_ibm(x) / (2 rho(x)))``, and the marker force density is incremented by
           ``dF_k = ibm_relaxation * 2 rho_k (U_k - u_k)``; the factor two undoes the half-force
           velocity shift, so one sweep with relaxation one sets ``u_k = U_k`` for an isolated
           marker. The increments are spread back, ``F_ibm(x) += sum_k dF_k A_k delta(x - X_k)``.
        3. The fused fluid kernel adds ``F_ibm`` to the body force and collides.

        ``delta`` is the trilinear hat (``ibm_kernel="trilinear"``, two nodes per direction) or
        Peskin's four-point kernel (``"peskin4"``). Both are partitions of unity, so the force
        spread to the grid equals the sum of the marker forces.

        **Force convention.** ``lagrangian_values[k] = F_k`` is the force per unit area that marker
        ``k`` exerts on the fluid (lattice units, ``rho0 = dx = dt = 1``). The force and moment the
        fluid exerts on the body are ``-sum_k F_k A_k`` and ``-sum_k (X_k - x_ref) x F_k A_k``
        (:meth:`body_wrench`, or averaged over steps on the device with
        :meth:`reset_wrench_average` / :meth:`mean_wrench`). For a body that accelerates, this is the
        force on the body plus that on the fluid it encloses, which moves with it; subtract
        ``rho V a`` (and the corresponding moment) for the body alone. ``ibm_tolerance`` is not used.

    ``"velocity_target"`` (default)
        The scheme of the original implementation, kept for compatibility. Node ``(i, j, k)``
        sits at ``(i + 0.5, j + 0.5, k + 0.5)``. The post-collision populations are corrected toward
        an Eulerian target velocity accumulated from the markers with Peskin's kernel:

                    eul_forces[i] <- sum_k w_ik A_k U*_k
                    eul_weights[i] <- sum_k w_ik
                    target_u[i] = eul_forces[i] / eul_weights[i]  (if the weight sum is > 0)
                    correction_force[i] = target_u[i] - u[i]

        The correction is under-relaxed by ``ibm_relaxation`` and the loop stops early when the
        change in the marker values falls below ``ibm_tolerance``. The interpolated fluid
        velocity is taken from ``f_1`` before any correction is applied, so it is the same in every
        sweep, and each sweep adds ``U_k - u_k`` to the marker value: the returned values are
        accumulated velocity residuals, not forces, and ``-sum_k value_k A_k`` is not the force on
        the body. The momentum the correction adds to the fluid each step, ``sum_x rho du``, is.

    Parameters
    ----------
    ibm_max_iterations : int
        Number of forcing sweeps per step.
    ibm_tolerance : float
        Early-stopping tolerance of the velocity-target scheme.
    ibm_relaxation : float
        Under-relaxation of the correction (velocity target) or of the force increments (direct
        forcing).
    ibm_scheme : str
        ``"velocity_target"`` or ``"direct_forcing"``.
    ibm_kernel : str
        Interpolation and spreading kernel of the direct-forcing scheme: ``"trilinear"`` or
        ``"peskin4"``.
    ibm_static_markers : bool
        Direct forcing: the markers do not move between calls, so the box around them is found
        once (and again only if a different marker array is passed) instead of every step,
        which saves a device-to-host synchronisation per step.
    stepper_kwargs
        Passed to :class:`IncompressibleNavierStokesStepper`. With direct forcing,
        ``forcing_scheme`` defaults to ``"guo"`` for BGK and RegularizedBGK and to
        ``"exact_difference"`` otherwise.

    References
    ----------
    Wang, Z., Fan, J., & Luo, K. (2008). Combined multi-direct forcing and immersed boundary method
    for simulating flows with moving particles. International Journal of Multiphase Flow, 34(3),
    283-302.
    Kang, S. K., & Hassan, Y. A. (2011). A comparative study of direct-forcing immersed boundary-
    lattice Boltzmann methods for stationary complex boundaries. International Journal for
    Numerical Methods in Fluids, 66(9), 1132-1158.
    Peskin, C. S. (2002). The immersed boundary method. Acta Numerica, 11, 479-517.
    """

    def __init__(
        self,
        grid,
        boundary_conditions=[],
        collision_type="BGK",
        use_scoped_timer=False,
        ibm_max_iterations=4,
        ibm_tolerance=1e-5,
        ibm_relaxation=1.0,
        ibm_scheme="velocity_target",
        ibm_kernel="trilinear",
        ibm_static_markers=False,
        **stepper_kwargs,
    ):
        if ibm_scheme not in ("velocity_target", "direct_forcing"):
            raise ValueError(f"Unknown IBM scheme {ibm_scheme!r}; use 'velocity_target' or 'direct_forcing'.")
        if ibm_kernel not in ("trilinear", "peskin4"):
            raise ValueError(f"Unknown IBM kernel {ibm_kernel!r}; use 'trilinear' or 'peskin4'.")
        self.ibm_scheme = ibm_scheme
        self.ibm_kernel = ibm_kernel
        self.ibm_static_markers = ibm_static_markers
        # The direct-forcing scheme adds its force to the fluid kernel's body force over a box
        # around the markers; set before the parent constructor builds the kernel.
        self.use_local_force = ibm_scheme == "direct_forcing"
        if self.use_local_force:
            guo_capable = (
                collision_type in ("BGK", "RegularizedBGK")
                if isinstance(collision_type, str)
                else (getattr(collision_type, "supports_cell_fields", False) or type(collision_type).__name__ == "BGK")
            )
            stepper_kwargs.setdefault("forcing_scheme", "guo" if guo_capable else "exact_difference")
        super().__init__(grid, boundary_conditions, collision_type, **stepper_kwargs)
        self.timer_context = (
            ScopedTimer("IBM_Stepper", use_nvtx=True, synchronize=True, cuda_filter=wp.TIMING_ALL) if use_scoped_timer else nullcontext()
        )

        self.ibm_max_iterations = ibm_max_iterations
        self.ibm_tolerance = ibm_tolerance
        self.ibm_relaxation = ibm_relaxation

        self.grid_dim = grid.shape
        self._num_markers = -1
        self.s_lagr_forces_initialized = False
        self._wrench_sum = wp.zeros(2, dtype=wp.vec3d)
        self._wrench_count = 0
        self.wrench_reference_point = wp.vec3(0.0, 0.0, 0.0)
        self.accumulate_wrench = False

        if self.ibm_scheme == "velocity_target":
            self._init_velocity_target()
            self._construct_ibm_warp()
        else:
            self._box_capacity = (0, 0, 0)
            self._box_key = None
            #: Optional ``(lo, hi)`` lattice coordinates enclosing all marker positions. When set,
            #: the box around the markers comes from these bounds rather than from a reduction
            #: over the markers read back to the host, so a moving body whose extent the caller
            #: knows (a rigid body, from its pose) costs no device synchronisation per step.
            #: Markers outside the bounds lose the part of their stencil outside the box.
            self.marker_bounds = None
            self._bounds = wp.zeros(2, dtype=wp.vec3)
            self._construct_direct_forcing_warp()
        self._construct_wrench_warp()

    def _init_velocity_target(self):
        dim_x, dim_y, dim_z = self.grid_dim

        # Initialize Eulerian points array
        self.f_eulerian_points = wp.zeros(shape=(dim_x * dim_y * dim_z), dtype=wp.vec3)
        self.f_eulerian_forces = wp.zeros(shape=(dim_x * dim_y * dim_z), dtype=wp.vec3)
        self.f_eulerian_velocities = wp.zeros(shape=(dim_x * dim_y * dim_z), dtype=wp.vec3)
        self.f_eulerian_weights = wp.zeros(shape=(dim_x * dim_y * dim_z), dtype=self.compute_dtype)

        @wp.func
        def hash_to_grid_idx(hash_idx: int, dim_x: int, dim_y: int) -> wp.vec3i:
            """Convert hash grid index to 3D grid coordinates"""
            k = hash_idx // (dim_x * dim_y)
            j = (hash_idx % (dim_x * dim_y)) // dim_x
            i = hash_idx % dim_x
            return wp.vec3i(i, j, k)

        @wp.kernel
        def init_eulerian_points(points: wp.array(dtype=wp.vec3), dim_x: int, dim_y: int, dim_z: int):
            idx = wp.tid()
            grid_pos = hash_to_grid_idx(idx, dim_x, dim_y)
            points[idx] = wp.vec3(float(grid_pos[0]) + 0.5, float(grid_pos[1]) + 0.5, float(grid_pos[2]) + 0.5)

        # Launch kernel to initialize points
        wp.launch(kernel=init_eulerian_points, dim=dim_x * dim_y * dim_z, inputs=[self.f_eulerian_points, dim_x, dim_y, dim_z])

        # The Eulerian points never move, so the hash grid over them is built once.
        self.hash_grid = wp.HashGrid(dim_x=dim_x, dim_y=dim_y, dim_z=dim_z)
        self.hash_grid.build(self.f_eulerian_points, 2.0)  # 2.0 is the radius

        # Convergence flag: pinned host memory aliased on the device, allocated once
        self._convergence_flag_host_wp = wp.zeros(1, dtype=wp.int32, device="cpu", pinned=True)
        device = wp.get_device()
        if device.is_cuda:
            # Warp recommends zero-copy by aliasing pinned host memory instead of issuing explicit copies
            self._convergence_flag = wp.array(
                ptr=self._convergence_flag_host_wp.ptr,
                dtype=wp.int32,
                shape=self._convergence_flag_host_wp.shape,
                strides=self._convergence_flag_host_wp.strides,
                device=device,
            )
        else:
            self._convergence_flag = self._convergence_flag_host_wp
        self._convergence_flag_host = self._convergence_flag_host_wp.numpy()

    def _ensure_marker_buffers(self, num_markers):
        """Allocate the per-marker buffers when the number of markers changes."""
        if num_markers == self._num_markers:
            return
        self._num_markers = num_markers
        self.s_lagr_forces = wp.zeros(shape=num_markers, dtype=wp.vec3)
        self._s_lagr_forces_prev = wp.zeros(shape=num_markers, dtype=wp.vec3)
        self._s_lagr_dforces = wp.zeros(shape=num_markers, dtype=wp.vec3)

    @Operator.register_backend(ComputeBackend.JAX)
    @partial(jit, static_argnums=(0))
    def jax_implementation(self, f_0, f_1, bc_mask, missing_mask, timestep):
        raise NotImplementedError("IBM stepper is not implemented in JAX backend. Please use WARP backend.")

    def _construct_ibm_warp(self):
        # Set local constants
        _f_vec = wp.types.vector(length=self.velocity_set.q, dtype=self.compute_dtype)
        _opp_indices = self.velocity_set.opp_indices
        _weights = self.velocity_set.w
        _c = self.velocity_set.c
        _dim_x = self.grid_dim[0]
        _dim_y = self.grid_dim[1]

        # Read the list of bc_to_id created upon instantiation
        bc_to_id = boundary_condition_registry.bc_to_id

        # Gather IDs of ExtrapolationOutflowBC boundary conditions
        extrapolation_outflow_bc_ids = []
        for bc_name, bc_id in bc_to_id.items():
            if bc_name.startswith("ExtrapolationOutflowBC"):
                extrapolation_outflow_bc_ids.append(bc_id)
        # Group active boundary conditions
        active_bcs = set(boundary_condition_registry.id_to_bc[bc.id] for bc in self.boundary_conditions)

        @wp.func
        def hash_to_grid_idx(hash_idx: int, dim_x: int, dim_y: int) -> wp.vec3i:
            """Convert hash grid index to 3D grid coordinates"""
            k = hash_idx // (dim_x * dim_y)
            j = (hash_idx % (dim_x * dim_y)) // dim_x
            i = hash_idx % dim_x
            return wp.vec3i(i, j, k)

        @wp.func
        def grid_to_hash_idx(i: int, j: int, k: int, dim_x: int, dim_y: int) -> int:
            """Convert 3D grid coordinates to hash grid index"""
            return k * (dim_x * dim_y) + j * dim_x + i

        # Smoothing function as proposed by Peskin
        @wp.func
        def peskin_weight(r: float):
            abs_r = wp.abs(r)
            if abs_r <= 1.0:
                return self.compute_dtype(0.125) * (
                    self.compute_dtype(3.0)
                    - 2.0 * abs_r
                    + wp.sqrt(self.compute_dtype(1.0) + self.compute_dtype(4.0) * abs_r - self.compute_dtype(4.0) * abs_r * abs_r)
                )
            elif abs_r <= 2.0:
                return self.compute_dtype(0.125) * (
                    self.compute_dtype(5.0)
                    - 2.0 * abs_r
                    - wp.sqrt(self.compute_dtype(-7.0) + self.compute_dtype(12.0) * abs_r - self.compute_dtype(4.0) * abs_r * abs_r)
                )
            else:
                return self.compute_dtype(0.0)

        @wp.func
        def weight(x: wp.vec3, Xk: wp.vec3):
            r = x - Xk
            return peskin_weight(r[0]) * peskin_weight(r[1]) * peskin_weight(r[2])

        # Kernel to initialize the force on Lagrangian points (Step 1)
        @wp.kernel
        def initialize_lagr_force(
            solid_lagr_velocities: wp.array(dtype=wp.vec3),
            fluid_lagr_velocities: wp.array(dtype=wp.vec3),
            lag_forces: wp.array(dtype=wp.vec3),
        ):
            tid = wp.tid()
            vk = solid_lagr_velocities[tid]
            u_Xk = fluid_lagr_velocities[tid]

            # Initialize force
            lag_forces[tid] = vk - u_Xk

        # Kernel to interpolate force from Lagrangian to Eulerian grid (Step 2)
        @wp.kernel
        def interpolate_force_to_eulerian_atomic(
            lag_positions: wp.array(dtype=wp.vec3),
            lag_forces: wp.array(dtype=wp.vec3),
            lag_areas: wp.array(dtype=Any),
            eul_positions: wp.array(dtype=wp.vec3),
            eul_forces: wp.array(dtype=wp.vec3),
            eul_weights: wp.array(dtype=Any),  # Accumulator for weights
            grid: wp.uint64,
        ):
            tid = wp.tid()
            Xk = lag_positions[tid]
            Fk = lag_forces[tid]
            Ak = lag_areas[tid]

            # Query neighboring Eulerian points
            query = wp.hash_grid_query(grid, Xk, 2.0)
            index = int(0)

            while wp.hash_grid_query_next(query, index):
                x_pos = eul_positions[index]
                w = weight(x_pos, Xk)
                # First accumulate the weight
                wp.atomic_add(eul_weights, index, w)
                # Then accumulate the weighted force
                delta_f = Fk * w * Ak
                wp.atomic_add(eul_forces, index, delta_f)

        @wp.kernel
        def compute_eulerian_velocity_from_f_1(f_1: wp.array4d(dtype=Any), eul_velocities: wp.array(dtype=wp.vec3)):
            i, j, k = wp.tid()
            index = wp.vec3i(i, j, k)
            # Read from thread local memory
            _f_1_thread = _f_vec()

            for l in range(self.velocity_set.q):
                _f_1_thread[l] = self.compute_dtype(f_1[l, index[0], index[1], index[2]])

            _rho, _u = self.macroscopic.warp_functional(_f_1_thread)

            eul_velocities[grid_to_hash_idx(i, j, k, _dim_x, _dim_y)] = _u

        @wp.kernel
        def correct_population_ibm(f_1: wp.array4d(dtype=Any), eul_forces: wp.array(dtype=wp.vec3)):
            i, j, k = wp.tid()
            index = wp.vec3i(i, j, k)

            # Initialize thread-local storage for populations
            _f1_thread = _f_vec()

            # Retrieve f_1 values for the current grid point
            for l in range(self.velocity_set.q):
                _f1_thread[l] = self.compute_dtype(f_1[l, index[0], index[1], index[2]])

            # Compute macroscopic quantities (rho, u) from f_1
            _rho, _u = self.macroscopic.warp_functional(_f1_thread)

            # Retrieve the force at the current grid point
            force = eul_forces[grid_to_hash_idx(i, j, k, _dim_x, _dim_y)]

            # Compute equilibrium with force applied
            feq_force = self.equilibrium.warp_functional(_rho, _u + force)
            feq = self.equilibrium.warp_functional(_rho, _u)

            # Update f_1 with the new post-collision population
            for l in range(self.velocity_set.q):
                f_1[l, index[0], index[1], index[2]] += self.store_dtype(feq_force[l] - feq[l])

        # Add a new kernel that combines force interpolation and conservation in one step
        @wp.kernel
        def improved_interpolate_force_to_eulerian(
            lag_positions: wp.array(dtype=wp.vec3),
            lag_forces: wp.array(dtype=wp.vec3),
            lag_areas: wp.array(dtype=Any),
            eul_positions: wp.array(dtype=wp.vec3),
            eul_forces: wp.array(dtype=wp.vec3),  # Will store desired velocity, not force directly
            eul_weights: wp.array(dtype=Any),  # For normalization
            grid: wp.uint64,
        ):
            tid = wp.tid()
            Xk = lag_positions[tid]
            Fk = lag_forces[tid]  # Fk here represents the desired velocity change at the Lagrangian point
            Ak = lag_areas[tid]

            # Query neighboring Eulerian points
            query = wp.hash_grid_query(grid, Xk, 2.0)
            index = int(0)

            while wp.hash_grid_query_next(query, index):
                x_pos = eul_positions[index]
                w = weight(x_pos, Xk)

                # The weight represents how much this Lagrangian point influences this Eulerian point
                wp.atomic_add(eul_weights, index, w)

                # We accumulate the weighted desired velocity from each Lagrangian point
                # Each Lagrangian point contributes according to its weight and area
                target_velocity = Fk * w * Ak
                wp.atomic_add(eul_forces, index, target_velocity)

        # Add this to the constructor
        self.improved_interpolate_force_to_eulerian = improved_interpolate_force_to_eulerian

        _ibm_relaxation = self.compute_dtype(self.ibm_relaxation)

        @wp.kernel
        def compute_velocity_and_correct(
            f_1: wp.array4d(dtype=Any),
            eul_forces: wp.array(dtype=wp.vec3),
            eul_weights: wp.array(dtype=Any),
            eul_velocities: wp.array(dtype=wp.vec3),
        ):
            i, j, k = wp.tid()
            index = wp.vec3i(i, j, k)

            _f1_thread = _f_vec()

            for l in range(self.velocity_set.q):
                _f1_thread[l] = self.compute_dtype(f_1[l, index[0], index[1], index[2]])

            _rho, _u = self.macroscopic.warp_functional(_f1_thread)

            hash_idx = grid_to_hash_idx(i, j, k, _dim_x, _dim_y)
            eul_velocities[hash_idx] = _u

            weight_sum = eul_weights[hash_idx]

            if weight_sum > self.compute_dtype(0.0):
                target_velocity = eul_forces[hash_idx] / weight_sum
                correction_force = target_velocity - _u
                eul_forces[hash_idx] = _ibm_relaxation * correction_force

        @wp.kernel
        def interpolate_velocity_and_update_force(
            lag_positions: wp.array(dtype=wp.vec3),
            eul_positions: wp.array(dtype=wp.vec3),
            eul_velocities: wp.array(dtype=wp.vec3),
            solid_lagr_velocities: wp.array(dtype=wp.vec3),
            lag_forces: wp.array(dtype=wp.vec3),
            lag_forces_prev: wp.array(dtype=wp.vec3),
            convergence_flag: wp.array(dtype=wp.int32),
            compute_residual: int,
            tolerance_sq: Any,
            grid: wp.uint64,
        ):
            tid = wp.tid()
            Xk = lag_positions[tid]

            numerator = wp.vec3(self.compute_dtype(0.0), self.compute_dtype(0.0), self.compute_dtype(0.0))
            denominator = self.compute_dtype(0.0)

            query = wp.hash_grid_query(grid, Xk, 2.0)
            index = int(0)

            while wp.hash_grid_query_next(query, index):
                x_pos = eul_positions[index]
                u = eul_velocities[index]
                w_val = weight(x_pos, Xk)
                numerator += u * w_val
                denominator += w_val

            if denominator > self.compute_dtype(0.0):
                u_interp = numerator / denominator
            else:
                u_interp = wp.vec3(self.compute_dtype(0.0), self.compute_dtype(0.0), self.compute_dtype(0.0))

            delta_F = solid_lagr_velocities[tid] - u_interp
            lag_forces[tid] += delta_F

            if compute_residual != 0:
                diff = lag_forces[tid] - lag_forces_prev[tid]
                squared_norm = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]
                if squared_norm > tolerance_sq:
                    wp.atomic_max(convergence_flag, 0, 1)

        self.compute_velocity_and_correct = compute_velocity_and_correct
        self.interpolate_velocity_and_update_force = interpolate_velocity_and_update_force

        self.initialize_lagr_force = initialize_lagr_force
        self.interpolate_force_to_eulerian_atomic = interpolate_force_to_eulerian_atomic
        self.compute_eulerian_velocity_from_f_1 = compute_eulerian_velocity_from_f_1
        self.correct_population_ibm = correct_population_ibm

    @Operator.register_backend(ComputeBackend.WARP)
    def warp_implementation(
        self,
        f_0,
        f_1,
        s_lagr_vertices_wp,
        lagr_solid_vertex_areas_wp,
        lagr_solid_velocities_wp,
        bc_mask,
        missing_mask,
        omega,
        timestep,
    ):
        self._ensure_marker_buffers(s_lagr_vertices_wp.shape[0])
        with self.timer_context:
            if self.ibm_scheme == "direct_forcing":
                self._direct_forcing_step(
                    f_0, f_1, s_lagr_vertices_wp, lagr_solid_vertex_areas_wp, lagr_solid_velocities_wp, bc_mask, missing_mask, omega, timestep
                )
            else:
                self._velocity_target_step(
                    f_0, f_1, s_lagr_vertices_wp, lagr_solid_vertex_areas_wp, lagr_solid_velocities_wp, bc_mask, missing_mask, omega, timestep
                )
            if self.accumulate_wrench:
                self._accumulate_wrench(s_lagr_vertices_wp, lagr_solid_vertex_areas_wp)
        return f_0, f_1, self.s_lagr_forces

    def _velocity_target_step(
        self,
        f_0,
        f_1,
        s_lagr_vertices_wp,
        lagr_solid_vertex_areas_wp,
        lagr_solid_velocities_wp,
        bc_mask,
        missing_mask,
        omega,
        timestep,
    ):
        self.s_lagr_forces.zero_()
        s_lagr_forces_prev = self._s_lagr_forces_prev
        convergence_flag = self._convergence_flag
        convergence_flag_host = self._convergence_flag_host
        flag_pending = False  # Tracks whether an async convergence check is outstanding
        tolerance_sq = self.compute_dtype(self.ibm_tolerance * self.ibm_tolerance)

        self.launch_fluid_kernel(f_0, f_1, bc_mask, missing_mask, omega, timestep)
        for iteration in range(self.ibm_max_iterations):
            if flag_pending:
                # Complete any in-flight convergence update before using the host flag
                wp.synchronize_stream()
                needs_more_iterations = bool(convergence_flag_host[0])
                flag_pending = False
                if not needs_more_iterations:
                    break

            wp.copy(s_lagr_forces_prev, self.s_lagr_forces)

            self.f_eulerian_forces.zero_()
            self.f_eulerian_weights.zero_()

            wp.launch(
                kernel=self.improved_interpolate_force_to_eulerian,
                dim=s_lagr_vertices_wp.shape[0],
                inputs=[
                    s_lagr_vertices_wp,
                    self.s_lagr_forces,
                    lagr_solid_vertex_areas_wp,
                    self.f_eulerian_points,
                    self.f_eulerian_forces,
                    self.f_eulerian_weights,
                    wp.uint64(self.hash_grid.id),
                ],
            )

            wp.launch(
                kernel=self.compute_velocity_and_correct,
                dim=f_1.shape[1:],
                inputs=[f_1, self.f_eulerian_forces, self.f_eulerian_weights, self.f_eulerian_velocities],
            )

            compute_residual_flag = 1 if (iteration > 0 and self.ibm_tolerance > 0) else 0
            if compute_residual_flag:
                convergence_flag.zero_()

            wp.launch(
                kernel=self.interpolate_velocity_and_update_force,
                dim=s_lagr_vertices_wp.shape[0],
                inputs=[
                    s_lagr_vertices_wp,
                    self.f_eulerian_points,
                    self.f_eulerian_velocities,
                    lagr_solid_velocities_wp,
                    self.s_lagr_forces,
                    s_lagr_forces_prev,
                    convergence_flag,
                    compute_residual_flag,
                    tolerance_sq,
                    wp.uint64(self.hash_grid.id),
                ],
            )

            if compute_residual_flag:
                # Device flag will be read at the start of the next iteration
                flag_pending = True

        if flag_pending:
            wp.synchronize_stream()

        wp.launch(kernel=self.correct_population_ibm, dim=f_1.shape[1:], inputs=[f_1, self.f_eulerian_forces])

    # ------------------------------------------------------------------------------------------
    # Direct forcing
    # ------------------------------------------------------------------------------------------
    def _construct_direct_forcing_warp(self):
        _, _, _, post_stream = self._construct_warp_helpers()
        _d = self.velocity_set.d
        _u_vec = wp.types.vector(length=_d, dtype=self.compute_dtype)
        has_body_force = self.use_body_force_field
        trilinear = self.ibm_kernel == "trilinear"
        # stencil points per direction and offset of the first one from floor(X)
        _n = 2 if trilinear else 4
        _first = 0 if trilinear else -1
        _cdt = self.compute_dtype

        @wp.func
        def kernel_weight_1d(r: Any):
            # Trilinear hat (2 points) or Peskin's 4-point cosine-free kernel; both sum to one
            # over their stencil for any marker position.
            a = wp.abs(r)
            w = _cdt(0.0)
            if wp.static(trilinear):
                if a < _cdt(1.0):
                    w = _cdt(1.0) - a
            else:
                if a <= _cdt(1.0):
                    w = _cdt(0.125) * (_cdt(3.0) - _cdt(2.0) * a + wp.sqrt(_cdt(1.0) + _cdt(4.0) * a - _cdt(4.0) * a * a))
                elif a <= _cdt(2.0):
                    w = _cdt(0.125) * (_cdt(5.0) - _cdt(2.0) * a - wp.sqrt(_cdt(-7.0) + _cdt(12.0) * a - _cdt(4.0) * a * a))
            return w

        @wp.func
        def stencil_point(X: wp.vec3, s: int):
            """Node index and weight of stencil point s (0 .. n^3 - 1) of a marker at X."""
            base = wp.vec3i(int(wp.floor(X[0])), int(wp.floor(X[1])), int(wp.floor(X[2])))
            node = wp.vec3i(base[0] + _first + s % _n, base[1] + _first + (s // _n) % _n, base[2] + _first + s // (_n * _n))
            w = (
                kernel_weight_1d(_cdt(X[0]) - _cdt(node[0]))
                * kernel_weight_1d(_cdt(X[1]) - _cdt(node[1]))
                * kernel_weight_1d(_cdt(X[2]) - _cdt(node[2]))
            )
            return node, w

        @wp.kernel
        def marker_bounds(X: wp.array(dtype=wp.vec3), bounds: wp.array(dtype=wp.vec3)):
            m = wp.tid()
            wp.atomic_min(bounds, 0, X[m])
            wp.atomic_max(bounds, 1, X[m])

        @wp.kernel
        def box_moments(
            f_0: wp.array4d(dtype=Any),
            f_1: wp.array4d(dtype=Any),
            bc_mask: wp.array4d(dtype=Any),
            missing_mask: wp.array4d(dtype=Any),
            timestep: int,
            body_force: wp.array4d(dtype=Any),
            origin: wp.vec3i,
            box_rho: wp.array4d(dtype=Any),
            box_u: wp.array4d(dtype=Any),
            box_force: wp.array4d(dtype=Any),
        ):
            # Post-streaming density and physical velocity (m + F_body / 2) / rho in the box, as
            # the fluid kernel will see them, and a zeroed IBM force.
            li, lj, lk = wp.tid()
            i = li + origin[0]
            j = lj + origin[1]
            k = lk + origin[2]
            index = wp.vec3i(i, j, k)
            _boundary_id = bc_mask[0, i, j, k]
            _rho = _cdt(1.0)
            _u = _u_vec()
            if _boundary_id != wp.uint8(BC_SOLID):
                _f_post_stream, _missing_mask = post_stream(f_0, f_1, missing_mask, index, timestep, _boundary_id)
                _rho, _u = self.macroscopic.warp_functional(_f_post_stream)
                if wp.static(has_body_force):
                    for d in range(_d):
                        _u[d] += _cdt(0.5) * _cdt(body_force[d, i, j, k]) / _rho
            box_rho[0, li, lj, lk] = self.store_dtype(_rho)
            for d in range(_d):
                box_u[d, li, lj, lk] = self.store_dtype(_u[d])
                box_force[d, li, lj, lk] = self.store_dtype(0.0)

        @wp.kernel
        def marker_force(
            X: wp.array(dtype=wp.vec3),
            U: wp.array(dtype=wp.vec3),
            origin: wp.vec3i,
            extent: wp.vec3i,
            box_rho: wp.array4d(dtype=Any),
            box_u: wp.array4d(dtype=Any),
            box_force: wp.array4d(dtype=Any),
            relaxation: Any,
            dF: wp.array(dtype=wp.vec3),
            F: wp.array(dtype=wp.vec3),
        ):
            # Velocity at the marker including the IBM force spread so far (half of it, as in
            # the forcing scheme), and the force increment that brings it to the marker velocity.
            m = wp.tid()
            u_m = wp.vec3(0.0, 0.0, 0.0)
            rho_m = float(0.0)
            for s in range(_n * _n * _n):
                node, w = stencil_point(X[m], s)
                li = node[0] - origin[0]
                lj = node[1] - origin[1]
                lk = node[2] - origin[2]
                if li >= 0 and li < extent[0] and lj >= 0 and lj < extent[1] and lk >= 0 and lk < extent[2]:
                    r = float(box_rho[0, li, lj, lk])
                    for d in range(3):
                        u_m[d] += float(w) * (float(box_u[d, li, lj, lk]) + 0.5 * float(box_force[d, li, lj, lk]) / r)
                    rho_m += float(w) * r
            df = float(relaxation) * 2.0 * rho_m * (U[m] - u_m)
            dF[m] = df
            F[m] = F[m] + df

        @wp.kernel
        def spread_force(
            X: wp.array(dtype=wp.vec3),
            A: wp.array(dtype=Any),
            origin: wp.vec3i,
            extent: wp.vec3i,
            dF: wp.array(dtype=wp.vec3),
            box_force: wp.array4d(dtype=Any),
        ):
            m = wp.tid()
            for s in range(_n * _n * _n):
                node, w = stencil_point(X[m], s)
                li = node[0] - origin[0]
                lj = node[1] - origin[1]
                lk = node[2] - origin[2]
                if li >= 0 and li < extent[0] and lj >= 0 and lj < extent[1] and lk >= 0 and lk < extent[2]:
                    g = dF[m] * (float(w) * float(A[m]))
                    for d in range(3):
                        wp.atomic_add(box_force, d, li, lj, lk, self.store_dtype(g[d]))

        self._marker_bounds = marker_bounds
        self._box_moments = box_moments
        self._marker_force = marker_force
        self._spread_force = spread_force
        self._stencil_reach = 1 if trilinear else 2

    def _update_box(self, vertices):
        """Bounding box of the markers' stencils, clipped to the grid; grows the box buffers if needed.

        Finding the box reads the marker bounds back from the device, which synchronises. With
        ``ibm_static_markers`` the box is kept while the same marker array is passed.
        """
        if self.marker_bounds is not None:
            lo, hi = (np.asarray(b, dtype=np.float64) for b in self.marker_bounds)
        else:
            key = (vertices.ptr, vertices.shape[0])
            if self.ibm_static_markers and key == self._box_key:
                return tuple(int(v) for v in self.local_extent)
            self._box_key = key
            big = 3.0e38
            self._bounds.assign(np.array([[big, big, big], [-big, -big, -big]], dtype=np.float32))
            wp.launch(self._marker_bounds, dim=vertices.shape[0], inputs=[vertices, self._bounds])
            lo, hi = self._bounds.numpy()
        reach = self._stencil_reach
        shape = np.array(self.grid_dim)
        origin = np.clip(np.floor(lo).astype(int) - reach + 1, 0, shape)
        end = np.clip(np.floor(hi).astype(int) + reach + 1, 0, shape)
        extent = np.maximum(end - origin, 0)
        if np.any(extent > np.array(self._box_capacity)):
            capacity = tuple(int(min(n, e + 8)) for n, e in zip(shape, np.maximum(extent, self._box_capacity)))
            self._box_capacity = capacity
            self._box_rho = wp.zeros((1,) + capacity, dtype=self.store_dtype)
            self._box_u = wp.zeros((3,) + capacity, dtype=self.store_dtype)
            self.local_force = wp.zeros((3,) + capacity, dtype=self.store_dtype)
        self.local_origin = wp.vec3i(*[int(v) for v in origin])
        self.local_extent = wp.vec3i(*[int(v) for v in extent])
        return tuple(int(v) for v in extent)

    def _direct_forcing_step(
        self,
        f_0,
        f_1,
        vertices,
        areas,
        velocities,
        bc_mask,
        missing_mask,
        omega,
        timestep,
    ):
        extent = self._update_box(vertices)
        num_markers = vertices.shape[0]
        self.s_lagr_forces.zero_()
        if min(extent) > 0 and num_markers > 0:
            origin = self.local_origin
            wp.launch(
                self._box_moments,
                dim=extent,
                inputs=[f_0, f_1, bc_mask, missing_mask, timestep, self.body_force, origin, self._box_rho, self._box_u, self.local_force],
            )
            relaxation = self.compute_dtype(self.ibm_relaxation)
            for _ in range(self.ibm_max_iterations):
                wp.launch(
                    self._marker_force,
                    dim=num_markers,
                    inputs=[
                        vertices,
                        velocities,
                        origin,
                        self.local_extent,
                        self._box_rho,
                        self._box_u,
                        self.local_force,
                        relaxation,
                        self._s_lagr_dforces,
                        self.s_lagr_forces,
                    ],
                )
                wp.launch(
                    self._spread_force,
                    dim=num_markers,
                    inputs=[vertices, areas, origin, self.local_extent, self._s_lagr_dforces, self.local_force],
                )
        self.launch_fluid_kernel(f_0, f_1, bc_mask, missing_mask, omega, timestep)

    # ------------------------------------------------------------------------------------------
    # Force and moment on the body
    # ------------------------------------------------------------------------------------------
    def _construct_wrench_warp(self):
        @wp.kernel
        def body_wrench(
            X: wp.array(dtype=wp.vec3),
            A: wp.array(dtype=Any),
            F: wp.array(dtype=wp.vec3),
            reference_point: wp.vec3,
            out: wp.array(dtype=wp.vec3d),
        ):
            m = wp.tid()
            f = -F[m] * float(A[m])
            r = X[m] - reference_point
            wp.atomic_add(out, 0, wp.vec3d(f))
            wp.atomic_add(out, 1, wp.vec3d(wp.cross(r, f)))

        self._body_wrench_kernel = body_wrench

    def body_wrench(self, vertices, areas, lagrangian_forces=None, reference_point=(0.0, 0.0, 0.0)):
        """Force and moment the fluid exerts on the body, from one step's marker forces.

        ``F = -sum_k F_k A_k`` and ``M = -sum_k (X_k - x_ref) x F_k A_k`` in lattice units
        (force ``rho0 dx^4 / dt^2``, moment ``rho0 dx^5 / dt^2``), where ``F_k`` is the force per unit
        area marker ``k`` exerts on the fluid. Meaningful for the ``"direct_forcing"`` scheme only;
        see the class docstring.

        Returns
        -------
        tuple of numpy.ndarray
            ``(force, moment)``, each of shape ``(3,)``.
        """
        if self.ibm_scheme != "direct_forcing":
            raise RuntimeError("body_wrench needs ibm_scheme='direct_forcing'; the velocity-target scheme's marker values are not forces.")
        out = wp.zeros(2, dtype=wp.vec3d)
        forces = self.s_lagr_forces if lagrangian_forces is None else lagrangian_forces
        wp.launch(self._body_wrench_kernel, dim=vertices.shape[0], inputs=[vertices, areas, forces, wp.vec3(*reference_point), out])
        force, moment = out.numpy()
        return force, moment

    def reset_wrench_average(self, reference_point=None):
        """Start averaging the body force and moment over the following steps.

        Every later step adds its wrench (about :attr:`wrench_reference_point`, which may be moved
        between steps) on the device; :meth:`mean_wrench` returns the average.
        """
        if self.ibm_scheme != "direct_forcing":
            raise RuntimeError("Wrench averaging needs ibm_scheme='direct_forcing'.")
        if reference_point is not None:
            self.wrench_reference_point = wp.vec3(*reference_point)
        self._wrench_sum.zero_()
        self._wrench_count = 0
        self.accumulate_wrench = True

    def _accumulate_wrench(self, vertices, areas):
        wp.launch(
            self._body_wrench_kernel,
            dim=vertices.shape[0],
            inputs=[vertices, areas, self.s_lagr_forces, self.wrench_reference_point, self._wrench_sum],
        )
        self._wrench_count += 1

    def mean_wrench(self, reset=True):
        """Mean ``(force, moment)`` on the body over the steps since :meth:`reset_wrench_average`."""
        total = self._wrench_sum.numpy()
        count = max(self._wrench_count, 1)
        if reset:
            self._wrench_sum.zero_()
            self._wrench_count = 0
        return total[0] / count, total[1] / count
