"""Analytic self-tests of magnetostatics (planar current sheet on a graded mesh; axisymmetric solenoid; permeable slab and
empty axisymmetric box in an external field; remanent slab; coil pair inductance; half model on a symmetry face;
saturating sheet (Picard); the sheet
in a tabulated B-H curve is run by selftests_backend) and the 'flux_concentrator_needle' template; specs built fresh.
Every expectation is the exact finite-volume solution on the run's cells."""
import math

import numpy as np

from ...core.constants import MU0
from ...model.schema import GLOBAL_DERIVED_OPERATION, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import (EXACT_CG_TOLERANCE, cell_edges, max_relative_error, relative_error, solver_role,
                                       with_direct_node, with_exact_cg, worst_error)
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           ParameterSpec, PhysicsSpec, RefinementSpec, SolverSpec, StudySpec, SweepSpec)

MAGNETOSTATICS_TYPE_NAME = 'magnetostatics'   # = the definition's type name (the definition imports this module)
_MAGNETIC = 'magnetic'                        # physics instance name = the type's default instance
_RUN = 'run'
_TOLERANCE = 1e-6   # the exact-CG error ~1e4 x 1e-12 is far below it

# Layout shared by the 1D cases: a 1 x 0.1 mm window of 10 um cells (100 x 10, no EM physics, so no PML), symmetry
# (Neumann) y faces, so every quantity depends on x (axisymmetric: r) only. The band x in [0.4, 0.6] mm (cells
# 40..59, edges on cell edges) holds the current sheet, the solenoid winding, the iron slab or the magnet. The
# 3-point scheme makes the face fluxes exact (conservation) and A the exact sum of face flux times half-cell
# reluctance: the closed forms below are discrete identities up to the CG residual and the float32 field storage.
_LENGTH = 1e-3                     # m, x (r) extent
_WIDTH = 1e-4                      # m, y (z) extent
_CELL = 1e-5                       # m
_N_CELLS = (round(_LENGTH / _CELL), round(_WIDTH / _CELL))   # (100, 10)
_BAND = (0.4e-3, 0.6e-3)           # m
_CURRENT_DENSITY = 1e6             # A/m^2: sheet / winding, B ~ mu0 J 0.2 mm = 2.5e-4 T
_PROBE_CELL = (24, 5)              # window cell of the vector potential probe (uniform mesh)
# The symmetry faces are model mirror planes (core.mirror.MIRROR_FEATURES): the type's own totals (energy, losses, coil
# results of a coil reaching the plane) count one image per plane, x 2 each. Both y faces of the 1D layout: x 4.
_Y_MIRROR_FACTOR = 4.0

# Graded variant: refinement line on x = 0.5 mm (dx 2.5 um, margin 0.45 mm), the band edges then off the cell edges:
# the band is the cells whose float32 centres fall in it (as the build rasterises), edges rebuilt from the centres.
_GRADED_LINE_X = 0.5e-3
_GRADED_CELL = 2.5e-6
_GRADED_REACH = 0.45e-3
_GRADED_MIN_RATIO = 2.0

# External-field cases: the outer window ring is held, so only the free cells (ring excluded) are compared.
_APPLIED_FIELD = 1e-3              # T
_SLAB_PERMEABILITY = 1e5           # mu_dc of the slab (pins the contrast)
_UNIFORM_DOMAIN = (0.5e-3, 0.2e-3)   # m, axisymmetric empty box (50 x 20 cells)

_REMANENCE = 1.0                   # T along y in the band: H = -B_r t / (mu0 L) = -1.59e5 A/m, B 0.8 / -0.2 T

# Axisymmetric psi-form half cells (magnet_axisymmetric_graded, magnet_ac_axisymmetric_graded): each half cell is the
# ring integral int r / nu dr, so a B_z piecewise uniform in r (faces between materials on cell faces) is the discrete
# solution itself on any r widths and mu contrast: the closed forms below are discrete identities.
_AXI_GRADED_SIZE = (0.5e-3, 0.05e-3)   # m (r, z): 10 um base cells, 5 rows
_AXI_LINE = 0.02e-3                    # m, the r refinement line of the graded runs (dx_y stays the base cell)
_AXI_FINE = 1e-6                       # m, r cells on the line: the cells grow 1 -> 10 um on both sides
_AXI_MARGIN = 0.1e-3                   # m, grading reach of the line (the axis cells lie in the ramp)
_AXI_MAGNET_RADIUS = 0.1e-3            # m, remanent cylinder r < a (its face inside the ramp: unequal cells)
_AXI_CORE_SIZE = (0.3e-3, 0.05e-3)     # m (r, z), uniform _CELL cells (30 x 5)
_AXI_CORE_RADIUS = 2e-5                # m, iron core of two cells: the radial interface one cell beyond the axis cell
_AXI_CORE_PERMEABILITY = 1000.0
_AXI_HELD_PSI = 2.5e-10                # T m^2 held on the last cell column (B ~1e-3 T in the air)
_AXI_RUNS = ('uniform_field', 'magnet', 'iron_core')

# Saturation (stage 4): iron mu_dc 1000 with J_s = 1 T (Frohlich-Kennelly curve, a = mu0 (mu - 1) / J_s = 1.255e-3 m/A).
# _SATURATING_FIELD: the applied B_x of the flux-driven slabs of selftests_fem (B uniform whatever nu). Current-
# driven: J = 1e7 A/m^2 in the band, insulation x_lo, symmetry x_hi and y faces, iron everywhere: face H = -(current to
# the right of the face) exactly, so H runs 0 .. -2000 A/m and every cell solves B = B(H_centre) of the curve (0.72 T at
# 2000 A/m, nu 3.5 x its initial value; d ln nu / d ln B up to 2.5 needs relaxation < 0.57; the damped Picard factor
# |1 - r (1 + k)| over k in [0, 2.5] is smallest, ~0.56 at both ends, at r = 2 / (2 + 2.5) = 0.44, the sheet's value).
_IRON_PERMEABILITY = 1000.0
_IRON_SATURATION = 1.0             # T
_SATURATING_FIELD = 0.8            # T, applied B_x of the flux-driven slab (selftests_fem)
_SATURATING_CURRENT_DENSITY = 1e7  # A/m^2
# Loop stop 1e-8 of ln nu: well above the solve noise of the proposals (the sheet solves with host SuperLU, round-off
# only; the tabulated sheet CG ~1e-11), well below the 1e-6 tolerance in B. The sheet runs the damped Picard loop, the
# tabulated sheet (selftests_backend) Anderson at relaxation 0.5 on the exact pcg node; Anderson on a J_s curve deep in
# saturation is the example magnetic/bh_curve_table_core. The sheet's sparse_direct node replaces ~170 warm-started CG
# iterations per loop step by one host LU of the 1000 unknowns. _NONLINEAR_SETTINGS also serves selftests_3d / _fem3d.
_NONLINEAR_SETTINGS = {'nonlinear_tolerance': 1e-8, 'nonlinear_max_iterations': 300, 'nonlinear_relaxation': 0.3}
_PICARD_SETTINGS = {**_NONLINEAR_SETTINGS, 'nonlinear_method': 'picard', 'nonlinear_relaxation': 0.44}
_DIRECT_NAME = 'direct'            # sparse_direct node of the saturating sheet
_ANDERSON_SETTINGS = {**_NONLINEAR_SETTINGS, 'nonlinear_method': 'anderson', 'nonlinear_relaxation': 0.5}
# Tabulated B-H curve: the test iron's curve sampled at _TABLE_FIELDS as a bh_curve without the origin row (bh_curve
# prepends it); the 1e7 A/m^2 sheet drives H to 2000 A/m, past the last row (1500 A/m), so the cells left of the band
# sit on the mu0 extension B = B_n + mu0 (H - H_n) and the band cells cross every row.
_TABLE_FIELDS = (50.0, 100.0, 200.0, 400.0, 700.0, 1000.0, 1500.0)   # A/m

# Coil pair: 'go' x in [0.2, 0.3] mm carries +I, 'back' x in [0.7, 0.8] mm carries -I, 10 turns each.
_COIL_RANGES = {'go': (0.2e-3, 0.3e-3), 'back': (0.7e-3, 0.8e-3)}
_COIL_CURRENT = 0.1                # A per turn
_COIL_TURNS = 10


# ---- exact discrete solutions (numpy, float64) ----
def _in_range(edges, lo, hi):
    """Cells whose float32 centre lies in [lo, hi), as the build rasterises rectangles."""
    centres = (0.5 * (edges[:-1] + edges[1:])).astype(np.float32)
    return (centres >= np.float32(lo)) & (centres < np.float32(hi))


def _planar_line_solution(edges, current_density, permeability, remanence=None):
    """Exact discrete planar solution in x between A = 0 faces: H_y at the faces and centres [A/m], A [T m] and B_y [T]
    at the centres, energy per m of depth per m of y width [J/m^2]."""
    widths = np.diff(edges)
    reluctivity = 1.0 / (MU0 * permeability)
    half_resistance = 0.5 * widths / reluctivity            # dA / H over a half cell
    resistance = np.zeros(widths.size + 1)
    resistance[:-1] += half_resistance
    resistance[1:] += half_resistance
    remanence = np.zeros_like(widths) if remanence is None else remanence
    drive = np.zeros(widths.size + 1)                        # A_L - A_R from B_r over the two half cells
    drive[:-1] += 0.5 * remanence * widths
    drive[1:] += 0.5 * remanence * widths
    enclosed = np.concatenate(([0.0], np.cumsum(current_density * widths)))   # Ampere: H_f - H_0
    face_field = enclosed - (np.sum(enclosed * resistance) + np.sum(drive)) / np.sum(resistance)
    drop = face_field * resistance + drive                   # A_L - A_R per face (sum 0: A = 0 on both faces)
    centre_field = 0.5 * (face_field[:-1] + face_field[1:])
    return {'H_y': centre_field, 'A': -np.cumsum(drop[:-1]), 'B_y': centre_field / reluctivity + remanence,
            'energy_per_width': 0.5 * float(np.sum(drop ** 2 / resistance))}


def _axisymmetric_line_solution(edges, current_density=None, permeability=None, remanence=None, held_value=None,
                                exact_halves=True):
    """Exact discrete psi(r) of the axisymmetric psi = r A_phi operator in 1D (symmetry z faces), solved densely in
    float64: psi = 0 on the axis through the axis half cell r_c^2 / (2 nu) (the doubled half-cell conductance), every
    other half cell the ring integral int r / nu dr = (w / 2)(r_c -+ w / 4) / nu (exact_halves=False: the plain
    (w / 2) r_c / nu of the earlier scheme, to report what it missed), psi = 0 on x_hi through the last cell's outer
    half, or the last cell held at held_value (the free neighbour's half alone). Per cell: J_phi [A/m^2] (default 0),
    mu_dc (1), remanence B_r,z [T] (0; drive r B_r integrated over the same halves, the axis half B_r r_c^2 / 2).
    Returns, over the n_free free cells, psi [T m^2], A = psi / r_c, B_y = B_z and H_y = H_z at the centres (the
    centre mean of the face flows, as the solver), the face flows [A/m per m of height] and energy_per_height [J/m]
    = pi sum g dpsi^2 (the operator identity without the drive terms)."""
    widths = np.diff(edges)
    radii = 0.5 * (edges[:-1] + edges[1:])
    count = widths.size
    current_density = np.zeros(count) if current_density is None else np.asarray(current_density, dtype=np.float64)
    permeability = np.ones(count) if permeability is None else np.asarray(permeability, dtype=np.float64)
    remanence = np.zeros(count) if remanence is None else np.asarray(remanence, dtype=np.float64)
    reluctivity = 1.0 / (MU0 * permeability)
    quarter = 0.25 * widths if exact_halves else 0.0
    lower_weight = 0.5 * widths * (radii - quarter)          # int r dr over the half toward x_lo
    upper_weight = 0.5 * widths * (radii + quarter)          # ... toward x_hi
    lower_weight[0] = 0.25 * widths[0] * radii[0]            # the axis half r_c^2 / 2 (both schemes)
    n_free = count if held_value is None else count - 1
    outside = 0.0 if held_value is None else float(held_value)
    resistance = np.empty(n_free + 1)                        # faces 0..n_free per m of height, the axis first
    drive = np.empty(n_free + 1)                             # psi_L - psi_R offsets: int r B_r dr over both halves
    resistance[0] = lower_weight[0] / reluctivity[0]
    drive[0] = lower_weight[0] * remanence[0]
    resistance[1:-1] = (upper_weight[:n_free - 1] / reluctivity[:n_free - 1]
                        + lower_weight[1:n_free] / reluctivity[1:n_free])
    drive[1:-1] = upper_weight[:n_free - 1] * remanence[:n_free - 1] + lower_weight[1:n_free] * remanence[1:n_free]
    resistance[-1] = upper_weight[n_free - 1] / reluctivity[n_free - 1]   # x_hi half, or toward the held cell
    drive[-1] = upper_weight[n_free - 1] * remanence[n_free - 1]
    conductance = 1.0 / resistance
    # face flow toward +r F = g (psi_L - psi_R + D); cell balance F_out - F_in = J w
    matrix = (np.diag(conductance[:-1] + conductance[1:]) - np.diag(conductance[1:-1], 1)
              - np.diag(conductance[1:-1], -1))
    rhs = current_density[:n_free] * widths[:n_free] + conductance[:-1] * drive[:-1] - conductance[1:] * drive[1:]
    rhs[-1] += conductance[-1] * outside
    psi = np.linalg.solve(matrix, rhs)
    padded = np.concatenate(([0.0], psi, [outside]))
    flux = conductance * (padded[:-1] - padded[1:] + drive)   # toward +r per m of height (= -H_z at the face)
    field = -0.5 * (flux[:-1] + flux[1:])
    return {'psi': psi, 'A': psi / radii[:n_free], 'H_y': field,
            'B_y': field / reluctivity[:n_free] + remanence[:n_free], 'flux': flux,
            'energy_per_height': math.pi * float(np.sum(conductance * (padded[:-1] - padded[1:]) ** 2))}


def _curve_flux_density(field):
    """B [T] of the Frohlich-Kennelly curve of the test iron at H [A/m] (odd in H)."""
    slope = MU0 * (_IRON_PERMEABILITY - 1.0) / _IRON_SATURATION
    magnitude = np.abs(field)
    return np.sign(field) * (MU0 * magnitude + _IRON_SATURATION * slope * magnitude / (1.0 + slope * magnitude))


def _curve_field(flux_density):
    """H [A/m] of the curve at B >= 0 [T]: bisection on the monotone B(H) (independent of the solver's closed form)."""
    low, high = 0.0, flux_density / MU0
    for _ in range(200):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if _curve_flux_density(middle) < flux_density else (low, middle)
    return 0.5 * (low + high)


def _table_rows():
    """bh_curve rows [[H, B], ...] of the test iron's curve at _TABLE_FIELDS (plain floats, no origin row)."""
    return [[field, float(_curve_flux_density(field))] for field in _TABLE_FIELDS]


def _table_flux_density(field):
    """B [T] of the piecewise-linear test table at H [A/m] (odd in H): linear between the origin and the rows, slope
    mu0 beyond the last row (forward B(H), independent of the solver's inverse H(B))."""
    nodes = np.array([[0.0, 0.0]] + _table_rows())
    magnitude = np.abs(field)
    flux = np.where(magnitude > nodes[-1, 0], nodes[-1, 1] + MU0 * (magnitude - nodes[-1, 0]),
                    np.interp(magnitude, nodes[:, 0], nodes[:, 1]))
    return np.sign(field) * flux


def _nonlinear_iterations(results):
    """Picard iterations of the run (study summary solver records), None when not reported."""
    record = (results.summary().get('solvers') or {}).get(_MAGNETIC, {})
    return (record.get('counters') or {}).get('nonlinear_iterations')


# ---- specs ----
def _band_rectangle(name, x0, x1, height=_WIDTH):
    return GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': 0.0, 'x1': x1, 'y1': height})


def _model(title, features, materials=(), geometry=(), derived_values=(), axisymmetric=False, graded=False,
           size=(_LENGTH, _WIDTH), extra_settings=None, direct=False):
    """Stationary magnetostatics-only model, float64 CG to 1e-12 (direct: host SuperLU), uniform _CELL mesh or graded
    toward x = 0.5 mm."""
    settings = dict(extra_settings or {})
    if axisymmetric:
        settings['geometry'] = 'axisymmetric'
    geometry, mesh = list(geometry), MeshSpec(mode='uniform', dx=_CELL)
    if graded:
        title = f'{title}, graded mesh'
        geometry.append(GeometrySpec('refine_line', 'line',
                                     {'x0': _GRADED_LINE_X, 'y0': 0.0, 'x1': _GRADED_LINE_X, 'y1': size[1]}))
        mesh = MeshSpec(mode='nonuniform', dx=_CELL,
                        refinements=[RefinementSpec('refine_line', _GRADED_CELL, _GRADED_REACH)])
    spec = ModelSpec(
        title=title, domain=DomainSpec(size_x=size[0], size_y=size[1]), geometry=geometry, materials=list(materials),
        physics=[PhysicsSpec(_MAGNETIC, MAGNETOSTATICS_TYPE_NAME, settings=settings, features=list(features))],
        mesh=mesh, study=StudySpec(type=STATIONARY_STUDY), derived_values=list(derived_values))
    if direct:   # the host SuperLU node _DIRECT_NAME as the magnetic 'linear' solver
        return with_direct_node(spec, 'scipy_splu', physics_names=(_MAGNETIC,), node_name=_DIRECT_NAME)
    return with_exact_cg(spec)


def _mirror_y():
    """Fresh symmetry feature on both y faces (1D in x)."""
    return FeatureSpec('mirror', 'symmetry', ['y_lo', 'y_hi'])


def _scalar_value(name, expression):
    """Fresh derived value of a scalar-output expression (operation 'expression': no field reduction, so also on a
    triangle mesh with mirror planes, where max / min over the images are not evaluated)."""
    return DerivedValueSpec(name, expression, [], GLOBAL_DERIVED_OPERATION)


def _energy_value():
    """Fresh derived value W = the energy scalar."""
    return _scalar_value('W', f'{_MAGNETIC}_energy')


def _current_sheet_specs(graded=False):
    """'run': J = 1e6 A/m^2 in the band between insulation x faces, a probe in uniform cell (24, 5)."""
    probe_x, probe_y = ((index + 0.5) * _CELL for index in _PROBE_CELL)
    return {_RUN: _model(
        'Self-test: planar current sheet (magnetostatics)',
        [FeatureSpec('walls', 'magnetic_insulation', ['x_lo', 'x_hi']), _mirror_y(),
         FeatureSpec('sheet', 'current_source', ['band'], {'density': _CURRENT_DENSITY}),
         FeatureSpec('potential', 'probe', ['probe_point'])],
        geometry=[_band_rectangle('band', *_BAND), GeometrySpec('probe_point', 'point', {'x': probe_x, 'y': probe_y})],
        derived_values=[_energy_value()], graded=graded)}


def _solenoid_specs():
    """'run': axisymmetric winding J_phi = 1e6 A/m^2 in a < r < b, symmetry on both z faces, insulation on x_hi (the
    default; a symmetry face cannot sit on the r_max cylinder)."""
    return {_RUN: _model(
        'Self-test: long solenoid (axisymmetric magnetostatics)',
        [_mirror_y(), FeatureSpec('winding', 'current_source', ['band'], {'density': _CURRENT_DENSITY})],
        geometry=[_band_rectangle('band', *_BAND)], derived_values=[_energy_value()], axisymmetric=True)}


def _permeable_slab_specs():
    """'run': mu_dc 1e5 band across the full y span in an applied B_x = 1e-3 T (normal to the slab faces)."""
    return {_RUN: _model(
        'Self-test: permeable slab in an applied field (magnetostatics)',
        [FeatureSpec('applied', 'external_field', ['all'], {'B_x': _APPLIED_FIELD, 'B_y': 0.0})],
        materials=[MaterialSpec('iron', properties={'mu_dc': _SLAB_PERMEABILITY}, selection=['band'])],
        geometry=[_band_rectangle('band', *_BAND)], derived_values=[_energy_value()])}


def _uniform_field_axisymmetric_specs():
    """'run': empty axisymmetric box, applied axial B = 1e-3 T."""
    return {_RUN: _model(
        'Self-test: uniform axial field (axisymmetric magnetostatics)',
        [FeatureSpec('applied', 'external_field', ['all'], {'B_x': 0.0, 'B_y': _APPLIED_FIELD})],
        axisymmetric=True, size=_UNIFORM_DOMAIN)}


def _remanent_slab_specs():
    """'run': magnet with remanence_y = 1 T in the band between insulation x faces."""
    return {_RUN: _model(
        'Self-test: remanent slab between insulating faces (magnetostatics)',
        [FeatureSpec('walls', 'magnetic_insulation', ['x_lo', 'x_hi']), _mirror_y()],
        materials=[MaterialSpec('magnet', properties={'remanence_y': _REMANENCE}, selection=['band'])],
        geometry=[_band_rectangle('band', *_BAND)])}


def axisymmetric_psi_model(type_name, title, features, materials=(), geometry=(), derived_values=(), graded=False,
                           settings=None):
    """Stationary axisymmetric model of the psi-form runs: graded (_AXI_GRADED_SIZE, r refinement line _AXI_LINE) or
    the uniform _AXI_CORE_SIZE window of _CELL cells; float64 exact CG for magnetostatics (magnetic_fields_ac: its
    host direct solve)."""
    size = _AXI_GRADED_SIZE if graded else _AXI_CORE_SIZE
    geometry, mesh = list(geometry), MeshSpec(mode='uniform', dx=_CELL)
    if graded:
        geometry.append(GeometrySpec('refine_axis', 'line', {'x0': _AXI_LINE, 'y0': 0.0, 'x1': _AXI_LINE,
                                                             'y1': size[1]}))
        mesh = MeshSpec(mode='nonuniform', dx=_CELL,
                        refinements=[RefinementSpec('refine_axis', _AXI_FINE, _AXI_MARGIN, dx_y=_CELL)])
    spec = ModelSpec(
        title=title, domain=DomainSpec(size_x=size[0], size_y=size[1]), geometry=geometry, materials=list(materials),
        physics=[PhysicsSpec(_MAGNETIC, type_name, settings={'geometry': 'axisymmetric', **(settings or {})},
                             features=list(features))],
        mesh=mesh, study=StudySpec(type=STATIONARY_STUDY), derived_values=list(derived_values))
    return with_exact_cg(spec) if type_name == MAGNETOSTATICS_TYPE_NAME else spec


def axisymmetric_psi_specs(type_name=MAGNETOSTATICS_TYPE_NAME, settings=None, runs=_AXI_RUNS):
    """{run: spec} of the psi-form half-cell runs: 'uniform_field' (external axial field, graded r), 'magnet'
    (remanent cylinder r < _AXI_MAGNET_RADIUS, insulation x_hi, symmetry z faces, graded r), 'iron_core' (mu_dc 1000
    for r < _AXI_CORE_RADIUS, psi held on the last cell column, symmetry z faces, uniform r)."""
    label = f'({type_name}, axisymmetric)'
    builders = {
        'uniform_field': lambda: axisymmetric_psi_model(
            type_name, f'Self-test: uniform axial field on graded r {label}',
            [FeatureSpec('applied', 'external_field', ['all'], {'B_x': 0.0, 'B_y': _APPLIED_FIELD})],
            derived_values=[_energy_value()], graded=True, settings=settings),
        'magnet': lambda: axisymmetric_psi_model(
            type_name, f'Self-test: remanent cylinder on graded r {label}', [_mirror_y()],
            materials=[MaterialSpec('magnet', properties={'remanence_y': _REMANENCE}, selection=['magnet'])],
            geometry=[_band_rectangle('magnet', 0.0, _AXI_MAGNET_RADIUS, _AXI_GRADED_SIZE[1])], graded=True,
            settings=settings),
        'iron_core': lambda: axisymmetric_psi_model(
            type_name, f'Self-test: iron core near the axis {label}',
            [_mirror_y(), FeatureSpec('held', 'fixed_potential', ['outer_column'], {'potential': _AXI_HELD_PSI})],
            materials=[MaterialSpec('iron', properties={'mu_dc': _AXI_CORE_PERMEABILITY}, selection=['core'])],
            geometry=[_band_rectangle('core', 0.0, _AXI_CORE_RADIUS, _AXI_CORE_SIZE[1]),
                      _band_rectangle('outer_column', _AXI_CORE_SIZE[0] - _CELL, _AXI_CORE_SIZE[0],
                                      _AXI_CORE_SIZE[1])],
            derived_values=[_energy_value()], settings=settings),
    }
    return {name: builders[name]() for name in runs}


def _iron(selection):
    return MaterialSpec('iron', properties={'mu_dc': _IRON_PERMEABILITY, 'saturation_polarization': _IRON_SATURATION},
                        selection=list(selection))


def _saturating_sheet_specs(density=_SATURATING_CURRENT_DENSITY, settings=None, material=None, direct=True):
    """'run': J in the band, saturating iron everywhere (J_s curve unless material is given), insulation x_lo,
    symmetry x_hi and y faces (damped Picard unless settings are given; sparse_direct node, else exact pcg)."""
    return {_RUN: _model(
        'Self-test: current sheet in saturating iron (magnetostatics)',
        [FeatureSpec('wall', 'magnetic_insulation', ['x_lo']),
         FeatureSpec('mirror', 'symmetry', ['x_hi', 'y_lo', 'y_hi']),
         FeatureSpec('sheet', 'current_source', ['band'], {'density': density})],
        materials=[_iron(['all']) if material is None else material], geometry=[_band_rectangle('band', *_BAND)],
        extra_settings=_PICARD_SETTINGS if settings is None else settings, direct=direct)}


def _tabulated_sheet_specs():
    """'run': the 1e7 A/m^2 sheet in iron given by the bh_curve table (Anderson at relaxation 0.5, exact pcg node;
    selftests_backend magnet_cpu_gpu)."""
    return _saturating_sheet_specs(settings=_ANDERSON_SETTINGS, direct=False, material=MaterialSpec(
        'iron_table', properties={'bh_curve': _table_rows()}, selection=['all']))


def _coil_pair_specs(build=None, title='Self-test: go / return coil pair (magnetostatics)'):
    """'run': coils go (+I) and back (-I), 10 turns each, between insulation x faces; derived W, L_go, L_back; built
    by build(title, features, geometry=, derived_values=) (None: _model, the tensor grid; selftests_fem its
    triangles)."""
    return {_RUN: (build or _model)(
        title,
        [_mirror_y(),
         FeatureSpec('go', 'coil', ['go'], {'current': _COIL_CURRENT, 'turns': _COIL_TURNS}),
         FeatureSpec('back', 'coil', ['back'], {'current': -_COIL_CURRENT, 'turns': _COIL_TURNS})],
        geometry=[_band_rectangle(name, *span) for name, span in _COIL_RANGES.items()],
        derived_values=[_energy_value(), _scalar_value('L_go', f'{_MAGNETIC}_go_inductance'),
                        _scalar_value('L_back', f'{_MAGNETIC}_back_inductance')])}


# Half model on a symmetry face: the coil pair layout with one coil 'winding' (10 turns over the band [0.4, 0.6] mm,
# even about x = 0.5 mm) as 'full'; 'half' = the window x in [0.5, 1] mm, drawn from 0, with symmetry on x_lo (and the
# y faces), insulation x_hi and the winding's right half (5 turns over [0, 0.1] mm: the same J).
_HALF_TURNS = (10, 5)              # full, half


def _half_model_specs():
    """'full' / 'half': the even winding between insulation x faces, and its x >= 0.5 mm half on a symmetry x_lo."""
    def model(half):
        size = (_LENGTH / 2, _WIDTH) if half else (_LENGTH, _WIDTH)
        band = (0.0, (_BAND[1] - _BAND[0]) / 2) if half else _BAND
        faces = ([FeatureSpec('mirror', 'symmetry', ['x_lo', 'y_lo', 'y_hi']),
                  FeatureSpec('wall', 'magnetic_insulation', ['x_hi'])] if half
                 else [FeatureSpec('walls', 'magnetic_insulation', ['x_lo', 'x_hi']), _mirror_y()])
        return _model(f"Self-test: winding {'half model on a symmetry face' if half else 'full model'} "
                      '(magnetostatics)',
                      [*faces, FeatureSpec('winding', 'coil', ['winding'],
                                           {'current': _COIL_CURRENT, 'turns': _HALF_TURNS[int(half)]})],
                      geometry=[_band_rectangle('winding', *band)], size=size,
                      derived_values=[_energy_value(), _scalar_value('L', f'{_MAGNETIC}_winding_inductance')])
    return {'full': model(False), 'half': model(True)}


# ---- checks (CPU, on Results-like objects) ----
def _window_field(results, component, shape=_N_CELLS, graded=False):
    """(float64 window values, float64 x edges, float64 y centres) of a magnetic field; ValueError unless a uniform
    run has `shape` and a graded one x widths spanning at least _GRADED_MIN_RATIO."""
    field_data = results.field(f'{_MAGNETIC}.{component}')
    values = np.asarray(field_data.values, dtype=np.float64)
    edges = cell_edges(np.asarray(field_data.x_centers, dtype=np.float64), float(field_data.extent[0]))
    widths = np.diff(edges)
    if not graded and values.shape != shape:
        raise ValueError(f'{component}: expected the window shape {shape}, got {values.shape}')
    if graded and not (values.shape[0] == widths.size and np.max(widths) >= _GRADED_MIN_RATIO * np.min(widths)):
        raise ValueError(f'{component}: expected graded x cells (widest / narrowest >= {_GRADED_MIN_RATIO:g}), got '
                         f'{widths.size} cells of {np.min(widths):.4g} .. {np.max(widths):.4g} m')
    return values, edges, np.asarray(field_data.y_centers, dtype=np.float64)


def _derived_value(results, name):
    return float(results.summary()['derived'][name])   # float() also reads 'nan'


def _cg_iterations(results):
    """CG iterations of the run's solves (study summary solvers: the linear role's counters), None when not reported."""
    return solver_role(results, _MAGNETIC).get('counters', {}).get('cg_iterations')


def _report(measured, expected, errors, **details):
    return {'measured': measured, 'expected': expected, 'error': worst_error(errors), 'tolerance': _TOLERANCE,
            'details': {'errors': errors, **details}}


def _check_current_sheet(results_by_name, graded=False):
    """A, B_y, B_x = 0, H_y, the energy scalar and the probe against the exact discrete sheet solution."""
    results = results_by_name[_RUN]
    potential, edges, _ = _window_field(results, 'A', graded=graded)
    flux_density_y, _, _ = _window_field(results, 'B_y', graded=graded)
    flux_density_x, _, _ = _window_field(results, 'B_x', graded=graded)
    field_y, _, _ = _window_field(results, 'H_y', graded=graded)
    density = np.where(_in_range(edges, *_BAND), _CURRENT_DENSITY, 0.0)
    exact = _planar_line_solution(edges, density, np.ones_like(density))
    energy_closed = _Y_MIRROR_FACTOR * _WIDTH * exact['energy_per_width']   # the y mirror images counted
    energy = _derived_value(results, 'W')
    probe_cell = int(np.clip(np.searchsorted(edges, (_PROBE_CELL[0] + 0.5) * _CELL, side='right') - 1,
                             0, edges.size - 2))
    probe = float(np.asarray(results.result(_MAGNETIC, 'potential')['values'], dtype=np.float64)[-1])
    potential_scale = float(np.max(np.abs(exact['A'])))
    field_scale = float(np.max(np.abs(exact['B_y'])))
    errors = {'A': max_relative_error(potential, exact['A'][:, None], potential_scale),
              'B_y': max_relative_error(flux_density_y, exact['B_y'][:, None], field_scale),
              'B_x': max_relative_error(flux_density_x, 0.0, field_scale),
              'H_y': max_relative_error(field_y, exact['H_y'][:, None], float(np.max(np.abs(exact['H_y'])))),
              'energy': relative_error(energy, energy_closed),
              'probe': max_relative_error(probe, exact['A'][probe_cell], potential_scale)}
    return _report(energy, energy_closed, errors, energy_J_per_m=energy, B_max_T=field_scale,
                   A_probe=probe, probe_cell=probe_cell, n_cells=list(potential.shape))


def _check_solenoid(results_by_name):
    """A_phi = psi / r_c, B_z, the jump B_z(axis) - B_z(x_hi) = mu0 J (b - a), B_r = 0 and the energy (x 4: the y
    mirror images)."""
    results = results_by_name[_RUN]
    potential, edges, _ = _window_field(results, 'A')
    axial, _, _ = _window_field(results, 'B_y')
    radial, _, _ = _window_field(results, 'B_x')
    density = np.where(_in_range(edges, *_BAND), _CURRENT_DENSITY, 0.0)
    exact = _axisymmetric_line_solution(edges, density)
    jump = MU0 * _CURRENT_DENSITY * (_BAND[1] - _BAND[0])   # Ampere across the winding (uniform B on both sides)
    energy_closed = _Y_MIRROR_FACTOR * _WIDTH * exact['energy_per_height']
    energy = _derived_value(results, 'W')
    measured_jump = float(np.mean(axial[0]) - np.mean(axial[-1]))
    errors = {'A': max_relative_error(potential, exact['A'][:, None], float(np.max(np.abs(exact['A'])))),
              'B_z': max_relative_error(axial, exact['B_y'][:, None], jump),
              'B_z_jump': relative_error(measured_jump, jump),
              'B_r': max_relative_error(radial, 0.0, jump),
              'energy': relative_error(energy, energy_closed)}
    return _report(measured_jump, jump, errors, B_inside_T=float(np.mean(axial[0])),
                   B_outside_T=float(np.mean(axial[-1])), energy_J=energy, energy_closed_J=energy_closed,
                   n_cells=list(potential.shape))


def _check_permeable_slab(results_by_name):
    """B_x = B, B_y = 0, A = B y and H_x = B / (mu0 mu) in the free cells and the energy; reports the CG iterations."""
    results = results_by_name[_RUN]
    potential, edges, y_centres = _window_field(results, 'A')
    flux_density_x, _, _ = _window_field(results, 'B_x')
    flux_density_y, _, _ = _window_field(results, 'B_y')
    field_x, _, _ = _window_field(results, 'H_x')
    free = (slice(1, -1), slice(1, -1))
    permeability = np.where(_in_range(edges, *_BAND), _SLAB_PERMEABILITY, 1.0)
    widths = np.diff(edges)
    free_height = float(np.sum(np.diff(cell_edges(y_centres, 0.0))[1:-1]))
    energy_closed = 0.5 * _APPLIED_FIELD ** 2 * free_height * float(np.sum(widths[1:-1] / (MU0 * permeability[1:-1])))
    energy = _derived_value(results, 'W')
    field_closed = _APPLIED_FIELD / (MU0 * permeability)
    iterations = _cg_iterations(results)
    errors = {'B_x': max_relative_error(flux_density_x[free], _APPLIED_FIELD, _APPLIED_FIELD),
              'B_y': max_relative_error(flux_density_y[free], 0.0, _APPLIED_FIELD),
              'A': max_relative_error(potential[free], _APPLIED_FIELD * y_centres[None, 1:-1], _APPLIED_FIELD * _WIDTH),
              'H_x': max_relative_error(field_x[free], field_closed[1:-1, None], float(np.max(field_closed))),
              'energy': relative_error(energy, energy_closed)}
    return _report(float(np.mean(flux_density_x[free])), _APPLIED_FIELD, errors, cg_iterations=iterations,
                   cg_iterations_over_20x_axis=None if iterations is None else iterations > 20 * max(_N_CELLS),
                   energy_J_per_m=energy, energy_closed_J_per_m=energy_closed, n_cells=list(potential.shape))


def _check_uniform_field_axisymmetric(results_by_name):
    """B_z = B, B_r = 0 and A_phi = B r_c / 2 in every free cell (the axis column included)."""
    results = results_by_name[_RUN]
    shape = tuple(round(size / _CELL) for size in _UNIFORM_DOMAIN)
    potential, edges, _ = _window_field(results, 'A', shape=shape)
    axial, _, _ = _window_field(results, 'B_y', shape=shape)
    radial, _, _ = _window_field(results, 'B_x', shape=shape)
    free = (slice(0, -1), slice(1, -1))   # the ring: x_hi column and both z rows (x_lo is the axis)
    radii = 0.5 * (edges[:-1] + edges[1:])
    errors = {'B_z': max_relative_error(axial[free], _APPLIED_FIELD, _APPLIED_FIELD),
              'B_z_axis': max_relative_error(axial[0, 1:-1], _APPLIED_FIELD, _APPLIED_FIELD),
              'B_r': max_relative_error(radial[free], 0.0, _APPLIED_FIELD),
              'A': max_relative_error(potential[free], 0.5 * _APPLIED_FIELD * radii[:-1, None],
                                      0.5 * _APPLIED_FIELD * _UNIFORM_DOMAIN[0])}
    return _report(float(np.mean(axial[0, 1:-1])), _APPLIED_FIELD, errors, n_cells=list(potential.shape))


def _check_remanent_slab(results_by_name):
    """H_y uniform = -B_r t / (mu0 L), B_y = mu0 H + B_r and A against the exact discrete magnet solution."""
    results = results_by_name[_RUN]
    potential, edges, _ = _window_field(results, 'A')
    flux_density, _, _ = _window_field(results, 'B_y')
    field, _, _ = _window_field(results, 'H_y')
    remanence = np.where(_in_range(edges, *_BAND), _REMANENCE, 0.0)
    exact = _planar_line_solution(edges, np.zeros_like(remanence), np.ones_like(remanence), remanence)
    field_closed = -_REMANENCE * (_BAND[1] - _BAND[0]) / (MU0 * _LENGTH)
    errors = {'H_y': max_relative_error(field, exact['H_y'][:, None], abs(field_closed)),
              'H_closed': max_relative_error(exact['H_y'], field_closed, abs(field_closed)),
              'B_y': max_relative_error(flux_density, exact['B_y'][:, None], _REMANENCE),
              'A': max_relative_error(potential, exact['A'][:, None], float(np.max(np.abs(exact['A']))))}
    return _report(float(np.mean(field)), field_closed, errors, B_inside_T=float(np.max(exact['B_y'])),
                   B_outside_T=float(np.min(exact['B_y'])), n_cells=list(potential.shape))


def _cylinder_flux_function(radii, radius, inner_flux_density, outer_flux_density):
    """psi = int_0^r B_z r' dr' [T m^2] of B_z = inner_flux_density for r < radius, outer_flux_density beyond."""
    return np.where(radii <= radius, 0.5 * inner_flux_density * radii ** 2,
                    0.5 * inner_flux_density * radius ** 2 + 0.5 * outer_flux_density * (radii ** 2 - radius ** 2))


def _leading_cells(edges, mask, label):
    """Count of the leading True cells of mask (a material from the axis); ValueError unless they are contiguous."""
    count = int(np.sum(mask))
    if count == 0 or not np.all(mask[:count]):
        raise ValueError(f'{label}: expected the material in the first cells from the axis, got the cells '
                         f'{np.flatnonzero(mask).tolist()} of {edges.size - 1}')
    return count


def _psi_fields(results, suffix, shape=None, graded=False):
    """{name: float64 window values} of A, B_y, B_x (H_y when present) + suffix ('' magnetostatics, '_re' the real
    phasor part; '_im' added with it), the x edges and the y centres."""
    names = ['A', 'B_y', 'B_x'] + (['A_im', 'B_y_im'] if suffix else ['H_y'])
    fields = {}
    for name in names:
        component = name if name.endswith('_im') else f'{name}{suffix}'
        values, edges, y_centres = _window_field(results, component, shape=shape or _N_CELLS, graded=graded)
        fields[name] = values
    return fields, edges, y_centres


def _imaginary_errors(fields):
    """{} for a static run; a phasor run (real drive, no conductor): max |A_im|, |B_z,im| over the real maxima."""
    if 'A_im' not in fields:
        return {}
    return {'A_im': max_relative_error(fields['A_im'], 0.0, float(np.max(np.abs(fields['A'])))),
            'B_z_im': max_relative_error(fields['B_y_im'], 0.0, float(np.max(np.abs(fields['B_y']))))}


def _check_psi_uniform_field(results, suffix='', energy_factor=1.0):
    """Graded r, external axial field B: A_phi = B r_c / 2, B_z = B, B_r = 0 in every free cell (axis column
    included) and the energy B^2 / (2 mu0) pi r_f^2 h of the free cylinder (r_f the ring's inner face, h the free
    height; x energy_factor: 1/2 for a time average of the phasor amplitude)."""
    fields, edges, y_centres = _psi_fields(results, suffix, graded=True)
    free = (slice(0, -1), slice(1, -1))   # the ring: x_hi column and both z rows (x_lo is the axis)
    radii = 0.5 * (edges[:-1] + edges[1:])
    y_edges = cell_edges(y_centres, 0.0)
    energy_closed = (energy_factor * _APPLIED_FIELD ** 2 / (2.0 * MU0) * math.pi * edges[-2] ** 2
                     * (y_edges[-2] - y_edges[1]))
    energy = _derived_value(results, 'W')
    errors = {'B_z': max_relative_error(fields['B_y'][free], _APPLIED_FIELD, _APPLIED_FIELD),
              'B_z_axis': max_relative_error(fields['B_y'][0, 1:-1], _APPLIED_FIELD, _APPLIED_FIELD),
              'B_r': max_relative_error(fields['B_x'][free], 0.0, _APPLIED_FIELD),
              'A': max_relative_error(fields['A'][free], 0.5 * _APPLIED_FIELD * radii[:-1, None],
                                      0.5 * _APPLIED_FIELD * edges[-1]),
              'energy': relative_error(energy, energy_closed), **_imaginary_errors(fields)}
    widths = np.diff(edges)
    return errors, {'energy_J': energy, 'energy_closed_J': energy_closed, 'n_cells': list(fields['A'].shape),
                    'dr_min_um': float(np.min(widths)) * 1e6, 'dr_max_um': float(np.max(widths)) * 1e6,
                    'dr_axis_cell_um': float(widths[0]) * 1e6}


def _check_psi_magnet(results, suffix=''):
    """Graded r, remanent cylinder r < a (mu 1) between the axis and insulation x_hi (psi(R) = 0: zero net flux):
    uniform H_0 = -B_r a^2 / (mu0 R^2), B_z = B_r (1 - a^2 / R^2) inside, -B_r a^2 / R^2 outside, psi their
    integral, B_r = 0; a = the magnet cells' outer face. Also the dense discrete chain against the closed form and,
    reported, the error of the earlier plain-half-cell scheme."""
    fields, edges, _ = _psi_fields(results, suffix, graded=True)
    radii = 0.5 * (edges[:-1] + edges[1:])
    magnet = _in_range(edges, 0.0, _AXI_MAGNET_RADIUS)
    radius, outer = edges[_leading_cells(edges, magnet, 'magnet')], edges[-1]
    inside = _REMANENCE * (1.0 - radius ** 2 / outer ** 2)
    outside = -_REMANENCE * radius ** 2 / outer ** 2
    field_closed = outside / MU0
    flux_density = np.where(magnet, inside, outside)
    potential = _cylinder_flux_function(radii, radius, inside, outside) / radii
    remanence = np.where(magnet, _REMANENCE, 0.0)
    discrete = _axisymmetric_line_solution(edges, remanence=remanence)
    previous = _axisymmetric_line_solution(edges, remanence=remanence, exact_halves=False)
    potential_scale = float(np.max(np.abs(potential)))
    errors = {'A': max_relative_error(fields['A'], potential[:, None], potential_scale),
              'B_z': max_relative_error(fields['B_y'], flux_density[:, None], _REMANENCE),
              'B_r': max_relative_error(fields['B_x'], 0.0, _REMANENCE),
              'closed_vs_discrete_A': max_relative_error(discrete['A'], potential, potential_scale),
              'closed_vs_discrete_B_z': max_relative_error(discrete['B_y'], flux_density, _REMANENCE)}
    if 'H_y' in fields:
        errors['H_z'] = max_relative_error(fields['H_y'], field_closed, abs(field_closed))
    errors.update(_imaginary_errors(fields))
    return errors, {'B_inside_T': inside, 'B_outside_T': outside, 'magnet_radius_m': radius,
                    'previous_scheme_A_error': max_relative_error(previous['A'], potential, potential_scale),
                    'previous_scheme_H_error': max_relative_error(previous['H_y'], field_closed, abs(field_closed)),
                    'n_cells': list(fields['A'].shape)}


def _check_psi_iron_core(results, suffix='', energy_factor=1.0):
    """Uniform r, iron (mu_r) for r < a, psi_h held on the last column (the free cells end at its inner face r_f),
    symmetry z faces: H_0 = 2 psi_h / (mu0 (mu_r a^2 + r_f^2 - a^2)) uniform, B_z = mu0 mu_r H_0 in the iron and mu0
    H_0 in the air (ratio mu_r), psi their integral, B_r = 0 in the free cells, the energy pi h (mu0 H_0^2 / 2)(mu_r
    a^2 + r_f^2 - a^2) x 4 (the z mirror planes; x energy_factor); the dense discrete chain against the closed form
    and, reported, the earlier scheme's errors (its half cells (w / 2) r_c / nu miss (w / 2)(w / 4) / nu on the iron
    side of r = a and at the held face)."""
    shape = tuple(round(size / _CELL) for size in _AXI_CORE_SIZE)
    fields, edges, _ = _psi_fields(results, suffix, shape=shape)
    radii = 0.5 * (edges[:-1] + edges[1:])
    iron = _in_range(edges, 0.0, _AXI_CORE_RADIUS)
    radius, held_face = edges[_leading_cells(edges, iron, 'iron core')], edges[-2]
    permeability = np.where(iron, _AXI_CORE_PERMEABILITY, 1.0)
    reluctance = 0.5 * MU0 * (_AXI_CORE_PERMEABILITY * radius ** 2 + held_face ** 2 - radius ** 2)
    field_closed = _AXI_HELD_PSI / reluctance
    inside, outside = MU0 * _AXI_CORE_PERMEABILITY * field_closed, MU0 * field_closed
    free = slice(0, -1)
    flux_density = np.where(iron, inside, outside)[free]
    potential = (_cylinder_flux_function(radii, radius, inside, outside) / radii)[free]
    energy_closed = (energy_factor * _Y_MIRROR_FACTOR * math.pi * _AXI_CORE_SIZE[1] * field_closed ** 2
                     * reluctance)
    discrete = _axisymmetric_line_solution(edges, permeability=permeability, held_value=_AXI_HELD_PSI)
    previous = _axisymmetric_line_solution(edges, permeability=permeability, held_value=_AXI_HELD_PSI,
                                           exact_halves=False)
    potential_scale = float(np.max(np.abs(potential)))
    energy = _derived_value(results, 'W')
    measured_ratio = float(np.mean(fields['B_y'][0])) / float(np.mean(fields['B_y'][-2]))
    errors = {'A': max_relative_error(fields['A'][free], potential[:, None], potential_scale),
              'B_z': max_relative_error(fields['B_y'][free], flux_density[:, None], inside),
              'B_r': max_relative_error(fields['B_x'][free], 0.0, inside),
              'B_ratio': relative_error(measured_ratio, _AXI_CORE_PERMEABILITY),
              'energy': relative_error(energy, energy_closed),
              'closed_vs_discrete_A': max_relative_error(discrete['A'], potential, potential_scale),
              'closed_vs_discrete_B_z': max_relative_error(discrete['B_y'], flux_density, inside),
              'closed_vs_discrete_energy': relative_error(
                  energy_factor * _Y_MIRROR_FACTOR * _AXI_CORE_SIZE[1] * discrete['energy_per_height'],
                  energy_closed)}
    if 'H_y' in fields:
        errors['H_z'] = max_relative_error(fields['H_y'][free], field_closed, field_closed)
    errors.update(_imaginary_errors(fields))
    return errors, {'B_iron_T': inside, 'B_air_T': outside, 'B_ratio': measured_ratio, 'energy_J': energy,
                    'energy_closed_J': energy_closed,
                    'previous_scheme_B_iron_error': relative_error(float(previous['B_y'][0]), inside),
                    'previous_scheme_A_error': max_relative_error(previous['A'], potential, potential_scale),
                    'n_cells': list(fields['A'].shape)}


def check_axisymmetric_psi(results_by_name, suffix='', energy_factor=1.0):
    """The psi-form runs present (axisymmetric_psi_specs) against their closed forms; suffix / energy_factor as
    _psi_fields / _check_psi_uniform_field (a phasor run, suffix '_re', also needs A_im = B_z,im = 0)."""
    checks = {'uniform_field': lambda results: _check_psi_uniform_field(results, suffix, energy_factor),
              'magnet': lambda results: _check_psi_magnet(results, suffix),
              'iron_core': lambda results: _check_psi_iron_core(results, suffix, energy_factor)}
    errors, details = {}, {}
    for name, check in checks.items():
        if name not in results_by_name:
            continue
        run_errors, run_details = check(results_by_name[name])
        errors.update({f'{name}_{item}': value for item, value in run_errors.items()})
        details[name] = run_details
    iron = details.get('iron_core', {})
    return _report(iron.get('B_ratio', math.nan), _AXI_CORE_PERMEABILITY, errors, **details)


def _check_saturating_sheet(results_by_name, sheet_density=_SATURATING_CURRENT_DENSITY,
                            curve_flux_density=_curve_flux_density):
    """H_y = -(current to the right) at the faces, centre mean exact; B_y = B(H_y) of the curve in every cell."""
    results = results_by_name[_RUN]
    flux_density, edges, _ = _window_field(results, 'B_y')
    field, _, _ = _window_field(results, 'H_y')
    flux_density_x, _, _ = _window_field(results, 'B_x')
    widths = np.diff(edges)
    density = np.where(_in_range(edges, *_BAND), sheet_density, 0.0)
    right_current = np.concatenate((np.cumsum((density * widths)[::-1])[::-1], [0.0]))
    field_closed = -0.5 * (right_current[:-1] + right_current[1:])
    flux_closed = curve_flux_density(field_closed)
    field_scale = float(np.max(np.abs(field_closed)))
    flux_scale = float(np.max(np.abs(flux_closed)))
    errors = {'H_y': max_relative_error(field, field_closed[:, None], field_scale),
              'B_y': max_relative_error(flux_density, flux_closed[:, None], flux_scale),
              'B_x': max_relative_error(flux_density_x, 0.0, flux_scale)}
    return _report(float(np.min(flux_density)), float(np.min(flux_closed)), errors, unit='T',
                   linear_B_min_T=float(np.min(MU0 * _IRON_PERMEABILITY * field_closed)),
                   nonlinear_iterations=_nonlinear_iterations(results), n_cells=list(field.shape))


def _check_coil_pair(results_by_name):
    """A, the energy, the go coil's flux linkage and L_go + L_back = 2 W / I^2 against the exact discrete pair."""
    results = results_by_name[_RUN]
    potential, edges, _ = _window_field(results, 'A')
    widths = np.diff(edges)
    masks = {name: _in_range(edges, *span) for name, span in _COIL_RANGES.items()}
    sign = {'go': 1.0, 'back': -1.0}
    density = sum(sign[name] * _COIL_TURNS * _COIL_CURRENT / (_WIDTH * float(np.sum(widths[mask])))
                  * mask.astype(np.float64) for name, mask in masks.items())
    exact = _planar_line_solution(edges, density, np.ones_like(widths))
    # both coils reach both y mirror planes: each joins its images (x 4), as the energy counts them
    energy_closed = _Y_MIRROR_FACTOR * _WIDTH * exact['energy_per_width']
    loop_inductance = 2.0 * energy_closed / _COIL_CURRENT ** 2
    linkage_closed = _Y_MIRROR_FACTOR * _COIL_TURNS * float(np.sum(exact['A'][masks['go']] * widths[masks['go']])
                                                            / np.sum(widths[masks['go']]))
    energy = _derived_value(results, 'W')
    inductance_sum = _derived_value(results, 'L_go') + _derived_value(results, 'L_back')
    linkage = float(results.result(_MAGNETIC, 'go')['flux_linkage'])
    errors = {'A': max_relative_error(potential, exact['A'][:, None], float(np.max(np.abs(exact['A'])))),
              'energy': relative_error(energy, energy_closed),
              'flux_linkage_go': relative_error(linkage, linkage_closed),
              'loop_inductance': relative_error(inductance_sum, loop_inductance)}
    return _report(inductance_sum, loop_inductance, errors, unit='H/m', energy_J_per_m=energy,
                   flux_linkage_go_Wb_per_m=linkage, n_cells=list(potential.shape))


def _check_half_model(results_by_name):
    """The half on the symmetry face reports the full model's energy and coil inductance (its image counted: x 2 for
    x_lo on top of the y faces' x 4; the winding reaches x_lo, so it joins its image), its A / B_y equal the full
    model's right half, and Results.field(unfold=True) over x_lo (and the y faces) gives the full A and B_y (B_y odd
    about the plane); mirror_factor 4 (full) and 8 (half)."""
    full, half = results_by_name['full'], results_by_name['half']
    errors, details = {}, {}
    for name in ('W', 'L'):
        values = (_derived_value(full, name), _derived_value(half, name))
        errors[name] = relative_error(values[1], values[0])
        details[name] = values
    plane = _N_CELLS[0] // 2
    for component in ('A', 'B_y'):
        full_values, _, _ = _window_field(full, component)
        half_values, _, _ = _window_field(half, component, shape=(plane, _N_CELLS[1]))
        scale = float(np.max(np.abs(full_values)))
        errors[f'{component}_half'] = max_relative_error(half_values, full_values[plane:], scale)
        unfolded = np.asarray(half.field(f'{_MAGNETIC}.{component}', unfold=True).values, dtype=np.float64)
        errors[f'{component}_unfolded'] = (math.inf if unfolded.shape[0] != _N_CELLS[0] else
                                           max_relative_error(unfolded, full_values[:, :1], scale))
        details[f'{component}_unfolded_shape'] = list(unfolded.shape)
    factors = tuple(float(results.result(_MAGNETIC, 'winding')['mirror_factor']) for results in (full, half))
    errors['mirror_factors'] = 0.0 if factors == (_Y_MIRROR_FACTOR, 2.0 * _Y_MIRROR_FACTOR) else math.inf
    return _report(details['L'][1], details['L'][0], errors, unit='H/m', mirror_factors=factors, **details)


# ---- template ----
# flux_concentrator_needle: Metglas needle r = 31 um, l = 15 mm (mu_dc 1e5) on the axis of a 10 x 40 mm (r, z) box in
# an axial applied field; sensor disc (r < 31 um, 10 um thick) 'gap' below the lower tip. Mesh: base 0.5 mm, the
# needle's side refined in r only (vertical line, 5 um), the lower tip zone in r and z (5 um, holds every sensor
# position of the sweep), the upper tip at 20 um. The external-field ring sits 10 mm (r) and 12.5 mm (z) from the
# needle, where its own dipole field is small but not zero.
FLUX_CONCENTRATOR_LABEL = 'Flux-concentrator needle'
FLUX_CONCENTRATOR_DESCRIPTION = (
    'Magnetostatics, axisymmetric, stationary sweep: a Metglas needle (r = 31 um, l = 15 mm, mu_dc 1e5) in a uniform '
    'axial field B_ext = 1e-4 T concentrates the flux at its tip; derived B_sensor (mean |B| over a 31 um disc a gap '
    'below the tip) and gain = B_sensor / B_ext (EF = 20 log10(gain) dB), swept over gap = 25 .. 400 um.')
_NEEDLE_RADIUS = 31e-6             # m
_NEEDLE_LENGTH = 15e-3             # m
_NEEDLE_BOTTOM = 12.5e-3           # m, z of the lower tip
_NEEDLE_DOMAIN = (10e-3, 40e-3)    # m (r, z)
_SENSOR_THICKNESS = 10e-6          # m
_GAPS = [25e-6, 50e-6, 100e-6, 200e-6, 400e-6]   # m


_NEEDLE_PARAMETERS = (('B_ext', 1e-4, 'applied axial flux density [T] (AC: amplitude)'),
                      ('mu_needle', 1e5, 'relative permeability of the needle'))
_GAP_PARAMETER = ('gap', 100e-6, 'distance from the lower needle tip to the sensor centre [m]')


def needle_model(title, description, physics_type, settings, parameters, needle_properties, sweep):
    """Flux-concentrator needle model shared by the DC (gap sweep) and AC (frequency sweep) templates: geometry, mesh,
    external field, metglas needle, derived B_sensor / gain; parameters (name, value, description) after B_ext and
    mu_needle, needle_properties added to mu_dc = mu_needle."""
    size_r, size_z = _NEEDLE_DOMAIN
    top = _NEEDLE_BOTTOM + _NEEDLE_LENGTH
    half_sensor = 0.5 * _SENSOR_THICKNESS

    def rectangle(name, x0, y0, x1, y1):
        return GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1})

    return ModelSpec(
        title=title,
        description=description,
        parameters=[ParameterSpec(*entry) for entry in (*_NEEDLE_PARAMETERS, *parameters)],
        domain=DomainSpec(size_x=size_r, size_y=size_z),
        geometry=[rectangle('needle', 0.0, _NEEDLE_BOTTOM, _NEEDLE_RADIUS, top),
                  rectangle('sensor', 0.0, f'{_NEEDLE_BOTTOM!r} - gap - {half_sensor!r}', _NEEDLE_RADIUS,
                            f'{_NEEDLE_BOTTOM!r} - gap + {half_sensor!r}'),
                  GeometrySpec('needle_side', 'line', {'x0': _NEEDLE_RADIUS, 'y0': _NEEDLE_BOTTOM,
                                                       'x1': _NEEDLE_RADIUS, 'y1': top}),
                  rectangle('tip_zone', 0.0, _NEEDLE_BOTTOM - 0.6e-3, 0.2e-3, _NEEDLE_BOTTOM + 0.2e-3),
                  rectangle('top_zone', 0.0, top - 0.2e-3, 0.2e-3, top + 0.2e-3)],
        materials=[MaterialSpec('metglas', properties={'mu_dc': 'mu_needle', **needle_properties},
                                selection=['needle'])],
        physics=[PhysicsSpec(_MAGNETIC, physics_type, settings={'geometry': 'axisymmetric', **settings},
                             features=[FeatureSpec('applied', 'external_field', ['all'],
                                                   {'B_x': 0.0, 'B_y': 'B_ext'})])],
        mesh=MeshSpec(mode='nonuniform', dx=0.5e-3,
                      refinements=[RefinementSpec('needle_side', 5e-6, 2e-3),
                                   RefinementSpec('tip_zone', 5e-6, 1e-3),
                                   RefinementSpec('top_zone', 20e-6, 1e-3)]),
        study=StudySpec(type=STATIONARY_STUDY, sweep=sweep),
        derived_values=[DerivedValueSpec('B_sensor', 'B_abs', ['sensor'], 'mean'),
                        DerivedValueSpec('gain', 'B_abs / B_ext', ['sensor'], 'mean')])


def flux_concentrator_needle_spec():
    """Template 'flux_concentrator_needle' (axisymmetric magnetostatics, stationary sweep over gap) with a pcg node
    'cg' at tolerance 1e-10 (the 1e5 permeability contrast)."""
    spec = needle_model(FLUX_CONCENTRATOR_LABEL, FLUX_CONCENTRATOR_DESCRIPTION, MAGNETOSTATICS_TYPE_NAME, {},
                        [_GAP_PARAMETER], {}, SweepSpec('gap', list(_GAPS)))
    spec.solvers.append(SolverSpec('cg', 'pcg', {'tolerance': 1e-10, 'max_iterations': 100000}))
    spec.physics[0].solvers['linear'] = 'cg'
    return spec


# ---- mirror parity (symmetry 2.5; CPU, no run) ----
_MIRROR_EM = 'em'   # a wave physics whose bc_x_lo symmetric makes x_lo a model mirror plane (mirror_faces reads specs)


def _mirror_parity_spec(face_features):
    """Spec (never built) of the magnetic physics with face_features and an em_fdfd_ez setting the x_lo mirror."""
    return ModelSpec(title='magnet mirror parity', domain=DomainSpec(size_x=_LENGTH / 2, size_y=_WIDTH),
                     physics=[PhysicsSpec(_MAGNETIC, MAGNETOSTATICS_TYPE_NAME, features=list(face_features)),
                              PhysicsSpec(_MIRROR_EM, 'em_fdfd_ez', settings={'bc_x_lo': 'symmetric'})])


def _check_mirror_parity(_results_by_name):
    """Plane signs from the magnetic face feature (symmetry +1, default / explicit insulation -1, last wins) and the
    unfolded half of the exact symmetric sheet / antisymmetric sheet pair vs the full solution (A, B_y, H_y)."""
    from ...core.mirror import mirror_faces, unfold_field
    from ...model.session import FieldData
    from .renderer import MAGNETIC_FIELD_INFOS
    symmetry = FeatureSpec('mirror', 'symmetry', ['x_lo'])
    insulation = FeatureSpec('wall', 'magnetic_insulation', ['x_lo'])
    signs = {'symmetry': mirror_faces(_mirror_parity_spec([symmetry]), _MAGNETIC).get('x_lo'),
             'default': mirror_faces(_mirror_parity_spec([]), _MAGNETIC).get('x_lo'),
             'last_wins': mirror_faces(_mirror_parity_spec([symmetry, insulation]), _MAGNETIC).get('x_lo')}
    errors = {f'sign_{name}': 0.0 if sign == expected else math.inf
              for (name, sign), expected in zip(signs.items(), (1, -1, -1))}
    edges = np.linspace(0.0, _LENGTH, _N_CELLS[0] + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    plane = _N_CELLS[0] // 2   # the plane x = 0.5 mm, the half's x_lo
    in_band = (centres >= _BAND[0]) & (centres < _BAND[1])
    layouts = {'symmetry': np.where(in_band, _CURRENT_DENSITY, 0.0),   # A even about the plane
               'default': np.where(in_band, _CURRENT_DENSITY * np.sign(centres - _LENGTH / 2), 0.0)}   # A odd
    for name, density in layouts.items():
        exact = _planar_line_solution(edges, density, np.ones_like(density))
        faces = {'x_lo': signs[name]}
        for component in ('A', 'B_y', 'H_y'):
            half = FieldData(_MAGNETIC, component, exact[component][plane:, None].astype(np.float32),
                             (_LENGTH / 2, _LENGTH, 0.0, _WIDTH), MAGNETIC_FIELD_INFOS[component], 0.0, None)
            unfolded = np.asarray(unfold_field(half, faces).values, dtype=np.float64)[:, 0]
            errors[f'{name}_{component}'] = (math.inf if unfolded.shape != exact[component].shape else
                                             max_relative_error(unfolded, exact[component],
                                                                float(np.max(np.abs(exact[component])))))
    return _report(signs['symmetry'], 1, errors, signs=signs)


# ---- cases ----
_WINDOW_TEXT = (f'a {_LENGTH * 1e3:g} x {_WIDTH * 1e3:g} mm window of uniform {_CELL * 1e6:g} um cells '
                f'({_N_CELLS[0]} x {_N_CELLS[1]}, no PML) with symmetry y faces (1D in x; both are model mirror '
                f'planes, so the energy and the results of coils spanning the height count x {_Y_MIRROR_FACTOR:g})')
_LAYOUT_TEXT = f'{_WINDOW_TEXT}, solved in float64 to a CG tolerance of {EXACT_CG_TOLERANCE:g} in a stationary study'
_DIRECT_LAYOUT_TEXT = (f"{_WINDOW_TEXT}, each loop step solved by host SuperLU (sparse_direct node, back_end "
                       "'scipy_splu', float64) in a stationary study")
_BUDGET_TEXT = (f'tolerance {_TOLERANCE:g}: the expectation is the exact finite-volume solution on the cells (face '
                'fluxes from Ampere / conservation, A summed over the half-cell reluctances), so only the CG residual '
                'and the float32 field storage (~1e-7) remain; the energy scalar comes from the float64 solution')

AXISYMMETRIC_PSI_TEXT = (
    "Axisymmetric (geometry 'axisymmetric') psi = r A_phi on the planar operator with c = nu / r_c, every half cell "
    'the ring integral int r / nu dr = (dr / 2)(r_c -+ dr / 4) / nu (the axis half r_c^2 / (2 nu): the doubled x_lo '
    'conductance), the remanence drive int r B_r dr over the same halves, so a B_z piecewise uniform in r (material '
    'faces on cell faces) is the exact discrete solution on any r widths and mu contrast. uniform_field: an empty '
    f'{_AXI_GRADED_SIZE[0] * 1e3:g} x {_AXI_GRADED_SIZE[1] * 1e3:g} mm (r, z) box, external_field B_y = '
    f'{_APPLIED_FIELD:g} T, r graded by a refinement line on r = {_AXI_LINE * 1e3:g} mm (dr {_AXI_FINE * 1e6:g} um '
    f'growing to the {_CELL * 1e6:g} um base within {_AXI_MARGIN * 1e3:g} mm, so the axis cells grade too; z '
    f'{_CELL * 1e6:g} um): A_phi = B r_c / 2, B_z = B, B_r = 0 in every free cell (axis column included) and the '
    'energy B^2 / (2 mu0) pi r_f^2 h of the free cylinder. magnet (same graded mesh, symmetry z faces, insulation '
    f'x_hi): remanence_y = {_REMANENCE:g} T for r < {_AXI_MAGNET_RADIUS * 1e3:g} mm (its face inside the ramp): psi(R) '
    '= 0 gives H_0 = -B_r a^2 / (mu0 R^2), B_z = B_r (1 - a^2 / R^2) inside and -B_r a^2 / R^2 outside. iron_core '
    f'(uniform {_CELL * 1e6:g} um, {_AXI_CORE_SIZE[0] * 1e3:g} x {_AXI_CORE_SIZE[1] * 1e3:g} mm, symmetry z faces): '
    f'mu_dc {_AXI_CORE_PERMEABILITY:g} for r < {_AXI_CORE_RADIUS * 1e6:g} um (the radial interface one cell beyond '
    f'the axis cell), psi = {_AXI_HELD_PSI:g} T m^2 held on the last cell column: H_0 = 2 psi_h / (mu0 (mu_r a^2 + '
    'r_f^2 - a^2)), B_z = mu0 mu_r H_0 in the iron and mu0 H_0 outside (ratio mu_r), the energy pi h (mu0 H_0^2 / '
    '2)(mu_r a^2 + r_f^2 - a^2) x 4 (the z mirror planes). A_phi = psi / r_c of the integral of B_z and B_r = 0 in '
    'every free cell; a = the material cells\' outer face (edges rebuilt from the float64 centres). The dense 1D '
    'discrete chain (selftests._axisymmetric_line_solution) is checked against the closed forms too; the details '
    'report the error of the earlier plain half cells (dr / 2) r_c / nu (iron core: ~5 % in B_z, the iron side of '
    'r = a and the held face).')

SELFTEST_CASES = (
    SelfTestCase(
        name='magnet_slab_current_sheet_graded', label='Magnetostatics: planar current sheet on a graded mesh',
        description=(f'Magnetostatics on a {_LENGTH * 1e3:g} x {_WIDTH * 1e3:g} mm window (symmetry y faces, 1D in '
                     f"x), float64 CG to {EXACT_CG_TOLERANCE:g}, stationary, mode 'nonuniform': base "
                     f'{_CELL * 1e6:g} um and a refinement line on x = {_GRADED_LINE_X * 1e3:g} mm (dx '
                     f'{_GRADED_CELL * 1e6:g} um, margin {_GRADED_REACH * 1e3:g} mm). J_z = {_CURRENT_DENSITY:g} '
                     f'A/m^2 (current_source) in the band x in [{_BAND[0] * 1e3:g}, {_BAND[1] * 1e3:g}] mm, magnetic '
                     'insulation A = 0 on x_lo / x_hi, a vector potential probe at the centre of base cell (24, 5). '
                     'The band edges fall off the cell edges, so the band is the cells whose float32 centres lie in '
                     'it and the closed forms run on the actual cells (edges rebuilt from the float64 centres); the '
                     f'check raises unless the widest / narrowest x cell >= {_GRADED_MIN_RATIO:g}. Exact: H_y at the '
                     'faces from Ampere (H_0 plus the enclosed current, H_0 fixed by A = 0 on both faces), A the sum '
                     'of H times the half-cell reluctance dx / (2 nu), B_y = mu0 H (centre average of two exact face '
                     'values), B_x = 0, the energy (1/2) sum H^2 r_f w times 4 (the symmetry y faces are model mirror '
                     'planes: one image each). error = max of the relative A, B_y, B_x, H_y, '
                     f'energy and probe errors; measured = the energy scalar; {_BUDGET_TEXT}. Pins the c_xx = nu_yy '
                     'assembly, B = curl A and its sign (B_y > 0 right of a +z current), H, the energy scalar, the '
                     'unequal-width face reluctances and the graded probe lookup.'),
        specs=lambda: _current_sheet_specs(True),
        check=lambda results_by_name: _check_current_sheet(results_by_name, True)),
    SelfTestCase(
        name='magnet_solenoid_axisymmetric', label='Magnetostatics: long solenoid (axisymmetric)',
        description=(f"Axisymmetric magnetostatics (geometry 'axisymmetric') through {_LAYOUT_TEXT} (x = r, y = z): "
                     f'J_phi = {_CURRENT_DENSITY:g} A/m^2 in the winding r in [{_BAND[0] * 1e3:g}, '
                     f'{_BAND[1] * 1e3:g}] mm, symmetry on both z faces, magnetic insulation (psi = 0) on x_hi (a '
                     'symmetry face is refused on the r_max cylinder: it has no mirror image). Exact: the 1D chain '
                     'of the planar operator with c = nu / r_c, every half cell the ring integral (dr / 2)(r_c -+ dr '
                     '/ 4) / nu (psi = 0 on the axis with the doubled half-cell conductance 8 nu / dr^2 of the axis '
                     'cell, psi = 0 on x_hi through the outer half), solved densely: A_phi = psi / r_c, B_z from '
                     'the face fluxes (uniform inside and outside the winding, '
                     'the jump B_z(axis column) - B_z(x_hi column) = mu0 J (b - a) = '
                     f'{MU0 * _CURRENT_DENSITY * (_BAND[1] - _BAND[0]):.6g} T by Ampere), B_r = 0, the energy pi h '
                     'sum F^2 / G times 4 (the z faces are model mirror planes). error = max of the relative A_phi, '
                     f'B_z, jump, B_r and energy errors; {_BUDGET_TEXT}. Pins the psi '
                     'formulation on the planar operator (never the ring-weighted one), the axis rule (x_lo '
                     'conductance_factor 2: assembly, face flux in B and the energy face term) and the axisymmetric '
                     'signs of B.'),
        specs=_solenoid_specs, check=_check_solenoid),
    SelfTestCase(
        name='magnet_permeable_slab', label='Magnetostatics: permeable slab in an applied field',
        description=(f'Magnetostatics on a {_LENGTH * 1e3:g} x {_WIDTH * 1e3:g} mm window of uniform '
                     f'{_CELL * 1e6:g} um cells ({_N_CELLS[0]} x {_N_CELLS[1]}, float64 CG to '
                     f'{EXACT_CG_TOLERANCE:g}, stationary): an '
                     f'external_field B_x = {_APPLIED_FIELD:g} T (outer ring held) and a slab of mu_dc = '
                     f'{_SLAB_PERMEABILITY:g} across the full y span on the band (B normal to its faces). Exact in '
                     'every free cell: B_x = B (normal B continuous), B_y = 0, A = B y, H_x = B / (mu0 mu), energy '
                     '(1/2) B^2 sum over the free columns of dx / (mu0 mu) times the free height (the held-free faces '
                     'count their free half cell). error = max of the relative B_x, B_y, A, H_x and energy errors; '
                     f'{_BUDGET_TEXT}; the CG iterations are reported (details, flagged above 20 x the longest axis). '
                     'Pins the held-ring values at the inner faces (centre values would give B (1 + dx / L)), the '
                     '1e5 contrast and H = B / (mu0 mu).'),
        specs=_permeable_slab_specs, check=_check_permeable_slab),
    SelfTestCase(
        name='magnet_uniform_field_axisymmetric', label='Magnetostatics: uniform axial field (axisymmetric)',
        description=(f'Axisymmetric magnetostatics in an empty {_UNIFORM_DOMAIN[0] * 1e3:g} x '
                     f'{_UNIFORM_DOMAIN[1] * 1e3:g} mm (r, z) box of {_CELL * 1e6:g} um cells: external_field B_y = '
                     f'{_APPLIED_FIELD:g} T (axial). The ring holds psi = B r^2 / 2 on both z rows (at the centres) '
                     'and on x_hi (at its inner face); x_lo is the axis. Exact in every free '
                     'cell including the axis column: B_z = B, B_r = 0, A_phi = B r_c / 2. error = max of the '
                     f'relative B_z, axis B_z, B_r and A_phi errors; {_BUDGET_TEXT}. Pins the axisymmetric ring '
                     'values and the axis conductance.'),
        specs=_uniform_field_axisymmetric_specs, check=_check_uniform_field_axisymmetric),
    SelfTestCase(
        name='magnet_axisymmetric_graded',
        label='Magnetostatics: axisymmetric half cells on graded r and at interfaces',
        description=AXISYMMETRIC_PSI_TEXT + (
            f' Float64 CG to {EXACT_CG_TOLERANCE:g}. The H_z of the magnet and the iron core are checked too. error = '
            f'max of all relative errors; measured = the iron / air B_z ratio (expected mu_r); {_BUDGET_TEXT}.'),
        specs=axisymmetric_psi_specs, check=check_axisymmetric_psi),
    SelfTestCase(
        name='magnet_remanent_slab', label='Magnetostatics: remanent slab between insulating faces',
        description=(f'Magnetostatics through {_LAYOUT_TEXT}: remanence_y = {_REMANENCE:g} T (mu_dc 1) in the band, '
                     'magnetic insulation on x_lo / x_hi. No current, so H_y is uniform; A = 0 on both faces makes '
                     f'the integral of B_y vanish: H = -B_r t / (mu0 L) = '
                     f'{-_REMANENCE * (_BAND[1] - _BAND[0]) / (MU0 * _LENGTH):.6g} A/m, B_y = mu0 H + B_r (0.8 T in '
                     'the magnet, -0.2 T outside), exactly also in the cells at the magnet edges (H from the physical '
                     'face flux, B = mu0 mu H + B_r), A the sum of (H r_f + the B_r half-cell drive). error = max of '
                     f'the relative H_y, closed-form H, B_y and A errors; {_BUDGET_TEXT}. Pins the remanence face '
                     'sources (sign and size) and the H / B reconstruction.'),
        specs=_remanent_slab_specs, check=_check_remanent_slab),
    SelfTestCase(
        name='magnet_coil_inductance', label='Magnetostatics: go / return coil pair inductance',
        description=(f'Magnetostatics through {_LAYOUT_TEXT}: stranded coils go (x in [0.2, 0.3] mm, '
                     f'+{_COIL_CURRENT:g} A) and back (x in [0.7, 0.8] mm, -{_COIL_CURRENT:g} A), {_COIL_TURNS} turns each, J = N I / '
                     'area, insulation x faces (default). Exact discrete A as magnet_slab_current_sheet_graded, energy W, '
                     'the go flux linkage N * mean A over the coil, and the loop inductance 2 W / I^2 = L_go + L_back '
                     '(each coil feature reports flux linkage / its own current; for series coils with +I and -I they '
                     'add up to the loop value); both coils span the height, so they reach both y mirror planes and '
                     'join their images: energy and linkages x 4 (mirror_factor 4). error = max of the relative A, '
                     'energy, go flux linkage and loop '
                     f'inductance errors; measured = L_go + L_back [H/m]; {_BUDGET_TEXT}. Pins the coil current '
                     'density, the flux linkage / inductance results and scalars, and the energy identity.'),
        specs=_coil_pair_specs, check=_check_coil_pair),
    SelfTestCase(
        name='magnet_symmetry_half_model', label='Magnetostatics: half model on a symmetry face',
        description=(f'Magnetostatics through {_LAYOUT_TEXT}: full = a stranded coil of {_HALF_TURNS[0]} turns, '
                     f'{_COIL_CURRENT:g} A over the band [{_BAND[0] * 1e3:g}, {_BAND[1] * 1e3:g}] mm (even about x = '
                     f'0.5 mm) between insulation x faces; half = the window x in [0.5, 1] mm with a symmetry x_lo '
                     f'face, insulation x_hi and the coil\'s right half ({_HALF_TURNS[1]} turns over 0.1 mm: the '
                     'same J). '
                     'The symmetry face is a model mirror plane: the half reports the unfolded totals, energy x 2 '
                     'and, since the coil reaches the plane and joins its image, flux linkage / inductance x 2 '
                     '(mirror_factor 8 = 2 x 4 with the y faces, the full coil 4). Exact discrete identities: W and L '
                     'of the half equal the full model\'s, A and B_y of the half equal the full right half, and '
                     'Results.field(unfold=True) of the half (x_lo symmetry: A even, B_y odd; the y images repeat '
                     f'the rows) equals the full A / B_y. error = max of the relative errors; {_BUDGET_TEXT}. Pins '
                     'the symmetry face as a mirror plane (unfolding, window and coil factors).'),
        specs=_half_model_specs, check=_check_half_model),
    SelfTestCase(
        name='magnet_saturating_sheet', label='Magnetostatics: current sheet in saturating iron',
        description=(f'Magnetostatics through {_DIRECT_LAYOUT_TEXT}: J_z = {_SATURATING_CURRENT_DENSITY:g} A/m^2 in the '
                     f'band, iron (mu_dc {_IRON_PERMEABILITY:g}, saturation_polarization {_IRON_SATURATION:g} T) '
                     'everywhere, insulation on x_lo, symmetry on x_hi and the y faces. Face H_y = -(current to the '
                     'right of the face) exactly whatever nu (Ampere), so each cell must satisfy B_y = B(H_y) of the '
                     'curve at its centre mean H: 0 .. -0.72 T (linear iron would give -2.5 T). The current imposes H, '
                     "so undamped Picard on nu oscillates (d ln nu / d ln B up to 2.5): nonlinear_method 'picard', "
                     f"relaxation {_PICARD_SETTINGS['nonlinear_relaxation']:g} (balances the factor |1 - r (1 + k)| "
                     'over k = d ln nu / d ln B in [0, 2.5], below the 0.57 limit), tolerance '
                     f"{_PICARD_SETTINGS['nonlinear_tolerance']:g}. error = max of the relative H_y, B_y and B_x "
                     f'errors; measured = min B_y [T]; tolerance {_TOLERANCE:g} (the direct solves leave round-off '
                     'and the float32 field storage, ~1e-7, plus the loop stop); the Picard iterations are reported. '
                     'Pins the damped Picard loop on a current-driven part.'),
        specs=_saturating_sheet_specs, check=_check_saturating_sheet),
    SelfTestCase(
        name='magnet_mirror_parity', label='Magnetostatics: mirror parity of A, B and H',
        description=('Symmetry 2.5, CPU, no run: on a model mirror plane (an em_fdfd_ez bc_x_lo symmetric in the '
                     'spec) the magnetic fields unfold with the sign of their own face feature there '
                     '(core.mirror.mirror_faces: symmetry +1, magnetic insulation -1, also the default of an unset '
                     'face; the last feature wins). The exact discrete 1D solutions (the uniform 10 um sheet '
                     'layout, insulation x faces) of a sheet symmetric about x = 0.5 mm (A even) and of an '
                     'antisymmetric +J / -J sheet pair (A odd, A = 0 on the plane) are cut to x >= 0.5 mm and '
                     'unfolded over x_lo (core.mirror.unfold_field with the declared parities: A polar_z, B_y / H_y '
                     'axial_y). Expected: signs +1 / -1 / -1 and the unfolded A, B_y, H_y equal the full solutions. '
                     f'error = the largest relative deviation (signs: 0 or inf); tolerance {_TOLERANCE:g} (float32 '
                     'storage).'),
        specs=dict, check=_check_mirror_parity),
)
