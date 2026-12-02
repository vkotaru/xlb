"""
Boundary-condition dispatch functions for fused Warp stepper kernels.

A fused stepper kernel applies, at every node, the functional of the boundary condition whose id
matches the node's ``bc_mask`` entry. The dispatch functions here are built as a chain of
``wp.func`` closures, one link per boundary condition. Each link references its boundary
condition's functional and id as closure variables, so Warp resolves them when the function is
declared and folds them into the module hash that keys its on-disk kernel cache. A stepper built
with different boundary conditions (a different prescribed velocity, say) therefore never loads a
binary compiled for another configuration.

A ``wp.static`` expression indexed by a loop variable, such as
``wp.static(self.boundary_conditions[i].warp_functional)`` inside
``for i in range(wp.static(len(...)))``, is resolved only during code generation, which runs after
the module hash is computed and only when the cache misses. Functions reached that way are not part
of the hash, and a cached binary for another boundary-condition configuration is reused silently.
"""

from typing import Any

import warp as wp

from xlb.operator.boundary_condition.boundary_condition import ImplementationStep


def build_bc_dispatch(boundary_conditions, extrapolation_outflow_bc_ids, functional_attr="warp_functional"):
    """Build ``apply_bc(index, timestep, bc_id, missing_mask, f_0, f_1, f_pre, f_post, is_post_streaming)``.

    With ``is_post_streaming`` true, the matching boundary condition is applied if it is a
    streaming-step condition; otherwise, if it is a collision-step condition. For an
    extrapolation-outflow condition the auxiliary data are assembled after collision. Nodes whose
    id matches no boundary condition return ``f_post`` unchanged.

    Parameters
    ----------
    boundary_conditions : list of BoundaryCondition
    extrapolation_outflow_bc_ids : collection of int
        Ids of the boundary conditions whose auxiliary data are assembled after collision.
    functional_attr : str
        Name of the boundary-condition attribute holding the functional to call.
    """

    @wp.func
    def apply_none(
        index: Any,
        timestep: Any,
        _boundary_id: Any,
        _missing_mask: Any,
        f_0: Any,
        f_1: Any,
        f_pre: Any,
        f_post: Any,
        is_post_streaming: bool,
    ):
        return f_post

    dispatch = apply_none
    for bc in boundary_conditions:
        dispatch = _bc_link(dispatch, bc, bc.id in extrapolation_outflow_bc_ids, functional_attr)
    return dispatch


def _bc_link(prev, bc, is_outflow, functional_attr):
    bc_functional = getattr(bc, functional_attr)
    bc_id = wp.uint8(bc.id)
    on_streaming = bc.implementation_step == ImplementationStep.STREAMING
    on_collision = bc.implementation_step == ImplementationStep.COLLISION
    assemble = bc.assemble_auxiliary_data if is_outflow else bc_functional

    @wp.func
    def apply_link(
        index: Any,
        timestep: Any,
        _boundary_id: Any,
        _missing_mask: Any,
        f_0: Any,
        f_1: Any,
        f_pre: Any,
        f_post: Any,
        is_post_streaming: bool,
    ):
        f_result = prev(index, timestep, _boundary_id, _missing_mask, f_0, f_1, f_pre, f_post, is_post_streaming)
        if _boundary_id == bc_id:
            if is_post_streaming:
                if wp.static(on_streaming):
                    f_result = bc_functional(index, timestep, _missing_mask, f_0, f_1, f_pre, f_post)
            else:
                if wp.static(on_collision):
                    f_result = bc_functional(index, timestep, _missing_mask, f_0, f_1, f_pre, f_post)
                if wp.static(is_outflow):
                    f_result = assemble(index, timestep, _missing_mask, f_0, f_1, f_pre, f_post)
        return f_result

    return apply_link


def build_aux_recovery_dispatch(boundary_conditions, center_index, opp_indices, q, store_dtype):
    """Build ``apply_aux_recovery_bc(index, bc_id, missing_mask, f_0, f_1)``.

    For boundary conditions that store auxiliary data in ``f_1`` (in the central population and
    the missing directions), copy that data back into ``f_0`` so it survives the buffer swap.
    """

    @wp.func
    def recover_none(index: Any, _boundary_id: Any, _missing_mask: Any, f_0: Any, f_1: Any):
        return

    dispatch = recover_none
    for bc in boundary_conditions:
        if bc.needs_aux_recovery:
            dispatch = _aux_link(dispatch, wp.uint8(bc.id), center_index, opp_indices, q, store_dtype)
    return dispatch


def _aux_link(prev, bc_id, center_index, opp_indices, q, store_dtype):
    @wp.func
    def recover_link(index: Any, _boundary_id: Any, _missing_mask: Any, f_0: Any, f_1: Any):
        prev(index, _boundary_id, _missing_mask, f_0, f_1)
        if _boundary_id == bc_id:
            for l in range(q):
                if l == center_index:
                    f_0[l, index[0], index[1], index[2]] = store_dtype(f_1[l, index[0], index[1], index[2]])
                elif _missing_mask[l] == wp.uint8(1):
                    f_0[opp_indices[l], index[0], index[1], index[2]] = store_dtype(f_1[opp_indices[l], index[0], index[1], index[2]])

    return recover_link
