"""Terminal (Maxwell) matrices of the DC potential solvers: the capacitance matrix of electrostatics, the conductance
matrix of electric currents, over every held region in add order (voltage regions and floating / charge /
current-driven ones alike; the reference is everything else held at its value: other Dirichlet faces, the
infinite-element surface, a linear electrolyte's bulk). q = C v at the operator of the last solve, q the flux each
terminal sends into the domain (charge, current), v the terminal potentials.

Units (held_flux per volt): planar 2D per unit depth (F/m, S/m), (r, z) the whole ring and 3D whole totals (F, S), the
1D tensor slab per unit area (F/m^2, S/m^2): terminal_matrix_unit. Rows are unfolded totals: each row is scaled by its
terminal's mirror factor (terminal_network.mirror_rows), so mixed factors make the matrix nonsymmetric by
convention.

- Tensor meshes (PotentialPhysics, tensor_terminal_matrix): one unit solve per terminal on the live assembly, its
  faces and cells at 1 V, every other held value, face value and source 0 (the drive-unit states of solver.py, one per
  region; a linear electrolyte's bulk drive cancelled by _unit_source_density), the Maxwell columns directly. Value-only
  refreshes (update_face_value, refresh_held_values): no assembly, no factorisation; the live solve comes back exactly
  through DiffusionSystem.value_state, so fields, bases, unit responses and counters are untouched.
- Element meshes (FEMPotentialPhysics[3D], fem_terminal_matrix): difference columns on the kept factor: a base solve,
  then per terminal a solve with its voltage + 1 V (a voltage region: lift) or a unit drawn-half flux load on its tied
  class (floating / charge / current), minus the base (sources, Neumann and Robin drives and the targets cancel); the
  hybrid matrix (rows: fluxes of voltage terminals, potentials of tied ones) becomes Maxwell through
  terminal_network.maxwell_from_hybrid. The last solve comes back through solve_state. One solve per column, no block
  solve: the column inputs are condition values the system's own solve turns into lifts. A voltage region holding the
  grounded planes of a BEM exterior gets its row and column from the flux balance and the uniform state instead
  (_plane_balance: the plane is infinite, its images hold it at 0 V). With an iterative (PCG)
  linear role the difference columns are accurate only to the solver tolerance relative to the full rhs (strong
  sources or high voltages cost digits): prefer a direct back end there.
Both refuse before the first solve or after an unsolved change, with a nonlinear electrolyte, during an optimization
study and on an outer face held by two voltage regions at once (it would count for both)."""
import numpy as np

from ...core.memory_estimate import FLOAT32_BYTES, FLOAT64_BYTES
from .solver import _bc_value, _face_held_by, _valued_bc
from .terminal_network import maxwell_from_hybrid, mirror_rows

MATRIX_QUANTITIES = {'electrostatics': 'capacitance', 'currents': 'conductance'}
_PER_VOLT = {'C': 'F', 'A': 'S'}   # first letter of a held flux unit -> the unit of flux per volt


def terminal_matrix_unit(solver) -> str:
    """Unit of the solver's terminal matrix: its held_flux unit per volt (C/m -> F/m, A -> S, C/m^2 -> F/m^2)."""
    unit = solver.flux_unit
    return _PER_VOLT[unit[0]] + unit[1:]


def terminal_matrix_transient_bytes(unknowns, tensor, solve_bytes=FLOAT64_BYTES) -> int:
    """Peak extra bytes of one call besides the n x n host matrices (independent of the terminal count: the columns
    are solved one at a time). Tensor (device, unknowns = window cells): DiffusionSystem.value_state's 7 arrays and the
    held-value buffer in the solve dtype, ~3 float64 temporaries of a flux reading (fixed_region_outflow), a float32
    unit source (linear electrolyte with a bulk potential). Element meshes (host, unknowns = full-mesh dofs): the
    values copy, the iterative start (solve dtype) and ~4 float64 load / lift / residual vectors of one solve. Time:
    n (tensor) / n + 1 (element) solves on the kept operator, no assembly or factorisation."""
    if tensor:
        return int(unknowns) * (8 * solve_bytes + 3 * FLOAT64_BYTES + FLOAT32_BYTES)
    return int(unknowns) * (5 * FLOAT64_BYTES + solve_bytes)


def kind_matrix(solver, kind) -> tuple:
    """solver.terminal_matrix() when the solver is of `kind` (capacitance_matrix: electrostatics, conductance_matrix:
    currents), else ValueError naming the matrix of its own kind."""
    if solver.kind != kind:
        raise ValueError(f'{_label(solver)}: a {MATRIX_QUANTITIES[kind]} matrix needs {kind}; this is '
                         f'{solver.spec.label} (use {MATRIX_QUANTITIES[solver.kind]}_matrix or terminal_matrix)')
    return solver.terminal_matrix()


def tensor_terminal_matrix(solver) -> tuple:
    """(names, Maxwell matrix [terminal_matrix_unit]) of a PotentialPhysics: column j = the drawn-half fluxes of every
    held region with region j alone at 1 V (its still-held outer faces, Stern faces at external 1, and held cells) and
    every other face value, held value and source 0; rows x mirror factors. n solves on the live operator; the live
    solve restored exactly (DiffusionSystem.value_state). RuntimeError when a value-only refresh is refused (the
    states differ in values only, so that is a broken invariant) or a unit solve does not converge."""
    system = solver.system
    regions = _terminals(solver, system.operator_dirty or solver._source_dirty or solver._drive_dirty)
    label = _label(solver)
    declared = {face: getattr(solver.bcs, face) for face in system.faces}
    owners = _face_owners(regions, declared, lambda region, face: solver._holds_face(region, face, declared[face]),
                          label)
    factors = [solver.mirror_factor(region) for region in regions]
    # face values of the live assembly (a superposition state scales the declared ones: _face_scales)
    live = {face: _bc_value(bc) * solver._face_scales.get(face, 1.0) for face, bc in declared.items()}
    sources = solver._unit_source_density()   # 0-d zero, or minus a linear electrolyte's bulk drive
    zero = solver._zero_sources
    masks = [region.mask_window for region in regions]
    xp = solver.xp
    response = np.empty((len(regions), len(regions)))
    state = system.value_state()
    try:
        held = xp.zeros(system.window_shape, dtype=system.dtype) if solver._cell_holds else None
        for column, region in enumerate(regions):
            for face, bc in declared.items():
                value = 1.0 if owners.get(face) == column else 0.0
                if value != live[face]:
                    if not system.update_face_value(face, bc, _valued_bc(bc, value)):
                        raise RuntimeError(f'{label}: terminal matrix: the value of outer face {face} cannot be '
                                           'refreshed in place')
                    live[face] = value
            if held is not None:   # every held cell 0 (the reference) but the region's own, later holds win
                held.fill(0.0)
                if masks[column] is not None:
                    xp.copyto(held, 1.0, where=masks[column])
                    for later in masks[column + 1:]:
                        if later is not None:
                            xp.copyto(held, 0.0, where=later)
                system.set_fixed(system.fixed_user, held)
                if not system.refresh_held_values():
                    raise RuntimeError(f'{label}: terminal matrix: the held values cannot be refreshed in place')
            system.build_rhs(sources, zero)
            system.solve()
            _require_converged(system.linear_solver, label, region)
            response[:, column] = [solver._region_flux(kept, declared) for kept in regions]
    finally:
        system.restore_value_state(state)
    return tuple(region.name for region in regions), mirror_rows(response, factors)


def fem_terminal_matrix(solver) -> tuple:
    """(names, Maxwell matrix [terminal_matrix_unit]) of a FEMPotentialPhysics[3D]: hybrid columns by difference with
    a base solve on the kept factor (a voltage region at its voltage + 1 V through set_held_voltage, values only; a
    tied region with a unit drawn-half flux load, ElectrodeTies.unit_load), rows the drawn-half flux of the voltage
    regions (whole ring on (r, z)) and the potential of the tied ones, then maxwell_from_hybrid with the mirror
    factors. n + 1 solves, no factorisation; voltages, the last solve (FEMDiffusionSystemCommon.solve_state), the
    published V and the source mark restored. RuntimeError when a solve does not converge."""
    system = solver.system
    regions = _terminals(solver, system.operator_dirty or solver._source_dirty)
    label = _label(solver)
    bcs = solver.bcs
    _face_owners(regions, tuple(bcs),
                 lambda region, face: region.drive == 'voltage' and _face_held_by(bcs[face], region), label)
    tied = np.array([region.drive != 'voltage' for region in regions], dtype=bool)
    factors = [solver.mirror_factor(region) for region in regions]
    ring = solver._ring_scale()   # system loads / reactions are per radian on (r, z)
    electrodes = solver._electrodes
    plane = solver.exterior_plane_region()   # a grounded BEM-exterior plane: its row and column by balance

    def solved(extra, region):
        # every column starts at the live solution: the unit load of a tied region (1 C: ~1e15 V) would leave its
        # rounding in the next column of an iterative solver
        if state['solution'] is not None:
            system._solution[...] = state['solution']
        system.solve(None, extra)
        _require_converged(system.linear_solver, label, region)
        return np.array([electrodes.potential(system, kept) if kept.drive != 'voltage'
                         else solver._held_reaction(kept) * ring for kept in regions])

    hybrid = np.empty((len(regions), len(regions)))
    source_dirty = solver._source_dirty
    state = system.solve_state()
    try:
        base = solved(None, None)
        for column, region in enumerate(regions):
            if region is plane:
                continue
            if region.drive != 'voltage':
                hybrid[:, column] = solved(electrodes.unit_load(system, region, ring), region) - base
                continue
            voltage = region.voltage
            solver.set_held_voltage(region, voltage + 1.0, hold=region.hold, outline=region.outline)
            try:
                hybrid[:, column] = solved(None, region) - base
            finally:
                solver.set_held_voltage(region, voltage, hold=region.hold, outline=region.outline)
    finally:
        system.restore_solve_state(state)
        solver._source_dirty = source_dirty
        solver._values_changed()   # V of the restored values (set_held_voltage of held elements published others)
    if plane is not None:
        _plane_balance(hybrid, tied, regions.index(plane))
    try:
        maxwell = maxwell_from_hybrid(hybrid, tied, factors)
    except ValueError as error:
        raise ValueError(f'{label}: terminal matrix of {", ".join(region.name for region in regions)}: {error}'
                         ) from error
    return tuple(region.name for region in regions), maxwell


def _plane_balance(hybrid, tied, index) -> None:
    """Row and column `index` of a hybrid matrix in place for the voltage region holding the grounded planes of a BEM
    exterior (fem.bem_coupling images): an infinite plane carries charge / current beyond the window that no reaction
    sees, and its images hold it at 0 V. Row: the balance of every column (the terminal fluxes, the unit load of a
    tied column, and the plane's sum to 0: nothing reaches infinity past a grounded plane). Column: the uniform state
    (every voltage terminal and the plane + 1 V: no flux, the tied potentials + 1) minus the other voltage columns."""
    others = ~tied
    others[index] = False
    columns = np.arange(hybrid.shape[1]) != index
    hybrid[index, columns] = -(hybrid[others][:, columns].sum(axis=0) + tied[columns])
    hybrid[:, index] = tied.astype(np.float64) - hybrid[:, others].sum(axis=1)


def _label(solver) -> str:
    return f"{solver.spec.label} '{solver.name}'"


def _terminals(solver, stale) -> tuple:
    """The held regions (terminals, add order); RuntimeError before a solve of the current model, ValueError with a
    nonlinear electrolyte, an optimization study or no held region."""
    label = _label(solver)
    if solver.system.n_solves == 0 or stale:
        raise RuntimeError(f'{label}: the terminal matrix needs a solve of the current model first (step after the '
                           'last change)')
    if getattr(solver, 'nonlinear', False):
        raise ValueError(f'{label}: no terminal matrix with a nonlinear electrolyte (its response is not linear in the '
                         'terminal potentials)')
    if getattr(solver, 'design_regions', None):
        raise ValueError(f'{label}: no terminal matrix in an optimization study (the design changes the operator)')
    regions = tuple(solver.held_regions)
    if not regions:
        raise ValueError(f'{label}: the terminal matrix needs at least one voltage / terminal feature')
    return regions


def _face_owners(regions, faces, holds, label) -> dict:
    """{outer face: index of the region holding it} (holds(region, face) -> bool); ValueError for a face two regions
    hold at once (equal voltages: both would count its flux)."""
    owners = {}
    for face in faces:
        holding = [index for index, region in enumerate(regions) if face in region.faces and holds(region, face)]
        if len(holding) > 1:
            raise ValueError(f"{label}: outer face {face} is held by {', '.join(regions[i].name for i in holding)} at "
                             'once (one voltage): a terminal matrix would count it for each; select it in one feature')
        if holding:
            owners[face] = holding[0]
    return owners


def _require_converged(linear_solver, label, region) -> None:
    if not linear_solver.last_converged:
        what = 'base solve' if region is None else f"column of '{region.name}'"
        raise RuntimeError(f'{label}: terminal matrix {what}: {linear_solver.last_warning or "not converged"}')
