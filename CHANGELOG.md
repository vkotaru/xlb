# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Per-cell body-force field for `IncompressibleNavierStokesStepper` (`body_force_field=True`, Warp), with Guo or exact-difference forcing, and a `GuoForcing` operator
- `RegularizedBGK` collision: regularised BGK with an eddy viscosity from a per-cell turbulence length scale (`turbulence_length_field=True`), a Smagorinsky floor, and Guo forcing that keeps the first-order non-equilibrium moment
- `SpongeLayer` operator and `sponge=` stepper option: relaxation toward a far-field state with a per-cell strength, and `SpongeLayer.strength_profile`
- `IBMStepper(ibm_scheme="direct_forcing")`: multi-direct forcing on the fluid kernel's forcing scheme, trilinear or Peskin 4-point kernel, computed in a box around the markers; marker values are forces per unit area, with `body_wrench` and a device-side wrench average
- `collision_type` accepts a collision operator instance
- `launch_fluid_kernel` hook so steppers that add work around the fluid update keep the per-cell fields

### Changed
- `IBMStepper` (velocity-target scheme) allocates its per-step buffers once; its docstring states that its marker values are accumulated velocity residuals, not forces

### Fixed
- The fused Warp kernel of `IncompressibleNavierStokesStepper` could be loaded from Warp's kernel cache for a different boundary-condition configuration (for example another `EquilibriumBC` velocity): the boundary-condition functionals were reached through loop-indexed `wp.static` expressions, which are not part of the module hash

## [0.3.2] - 2026-11-10

### Added
- Multi-resolution grid refinement and Neon backend support (#159)
- Differentiable LBM example for inverse problem solving with JAX (#156)

### Changed
- Upgraded Warp dependency to 1.19 (#168)
- PyPI builds omit the `[neon]` extra (direct-URL `neon_gpu` requirement); Neon remains available from source/git installs

### Removed
- Deprecated functions (#154)

## [0.2.1] - 2024-12-05

### Fixed
- mkdocs is now configured correctly for the new project structure
- JAX installation is now handled correctly for different configurations (CPU, CUDA, TPU)
- Fixed a couple of bugs in 2D regularied_bc and kbc (Warp) that emerged after merging 2d and 3d kernels

### Added

- Added abstraction layer for boundary condition efficient encoding/decoding of auxiliary data
- Added the capability to add profiles to boundary conditions
- Added prepare_fields method to the Stepper class to allow for more automatic preparation of fields

## [0.2.0] - 2024-10-22

### Added
- XLB is now installable via pip
- Complete rewrite of the codebase for better modularity and extensibility based on "Operators" design pattern
- Added NVIDIA's Warp backend for state-of-the-art performance