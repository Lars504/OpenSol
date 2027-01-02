"""Self-tests of the magnetic couplings (induction heating of the skin-depth slab and of a thin sheet plus an impedance
boundary on triangles; the winding loss of stranded coils as heat, 2D / 3D, time-harmonic and transient; Lorentz
force on a current sheet); registered by coupling/definitions_magnetic. Expectations are
exact finite-volume identities on the run's cells (host float64) or balances of the transferred heat against the loss
scalars."""
import math

import numpy as np

from ...core.constants import MU0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase, SelfTestVariant
from ...model.selftest_helpers import EXACT_CG_TOLERANCE, SubChecks, max_relative_error, relative_error, with_exact_cg
from ...model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec,
                           MeshSpec, ModelSpec, PhysicsSpec, StudySpec)
from .selftests import (_BAND, _CELL, _CURRENT_DENSITY, _LENGTH, _MAGNETIC, _RUN, _TOLERANCE, _WIDTH,
                        MAGNETOSTATICS_TYPE_NAME, _band_rectangle, _derived_value, _in_range, _report, _scalar_value,
                        _window_field)
from .selftests_ac import _COPPER, _DRIVE_POTENTIAL, _SKIN_FREQUENCY, _skin_solution, _skin_specs
from .selftests_thin_layers import _DRIVE_STRIP, _FIELD_ELEMENT, _ac_model, _band

INDUCTION_COUPLING_NAME = 'magnetic_heat_induction'        # = the coupling type names (definitions_magnetic)
LORENTZ_COUPLING_NAME = 'magnetic_solid_lorentz_force'
HEAT_TYPE_NAME = 'heat'                                    # = coupling.definitions.HEAT_TYPE_NAME
SOLID_TYPE_NAME = 'solid_mechanics'                        # = physics.mechanics SOLID_TYPE_NAME (not imported)
_HEAT = 'heat'
_SOLID = 'solid'
_T0 = 293.15                       # K
_SLAB_CONDUCTIVITY = 1.0           # W/(m K), unphysical for copper: a ~1 K rise from the ~1e4 W/m^2 skin loss
_YOUNGS_MODULUS = 1.1e11           # Pa
_POISSON_RATIO = 0.34
# the same runs on the cpu backend (numpy fields, host SuperLU AC solve, numpy pcg): the identities hold there too
_CPU_VARIANTS = (SelfTestVariant('cpu', tolerance=_TOLERANCE, backend='cpu'),)


# ---- exact discrete solutions (numpy, float64) ----
def _dirichlet_line_rise(widths, power_density, conductivity):
    """theta of the 3-point heat operator between theta = 0 x faces (half cells 2 k / w), per unit y length."""
    faces = np.empty(widths.size + 1)
    faces[0] = 2.0 * conductivity / widths[0]
    faces[1:-1] = 2.0 * conductivity / (widths[:-1] + widths[1:])
    faces[-1] = 2.0 * conductivity / widths[-1]
    matrix = np.diag(faces[:-1] + faces[1:]) - np.diag(faces[1:-1], 1) - np.diag(faces[1:-1], -1)
    return np.linalg.solve(matrix, power_density * widths)


def _sheet_force_density(edges):
    """f_x = -J B_y at the centres of the sheet between A = 0 on x_lo and a symmetry x_hi: face H_y = -(current to the
    right of the face) exactly, B_y = mu0 times its centre mean; total F_x = mu0 J^2 w^2 L_y / 2 per m of depth."""
    widths = np.diff(edges)
    density = np.where(_in_range(edges, *_BAND), _CURRENT_DENSITY, 0.0)
    right_current = np.concatenate((np.cumsum((density * widths)[::-1])[::-1], [0.0]))   # per unit y, at the faces
    flux_density = -MU0 * 0.5 * (right_current[:-1] + right_current[1:])
    band_width = float(np.sum(widths[density > 0]))
    return -density * flux_density, 0.5 * MU0 * (_CURRENT_DENSITY * band_width) ** 2 * _WIDTH


# ---- specs ----
def _induction_specs():
    """'run': the selftests_ac skin-slab model + heat (k = 1, T0 walls on x_lo / x_hi) and magnetic_heat_induction."""
    spec = _skin_specs()[_RUN]
    spec.title = 'Self-test: induction heating of the skin-depth slab (magnetic_fields_ac -> heat)'
    spec.materials = [MaterialSpec('copper', properties={'sigma_dc': _COPPER, 'k': _SLAB_CONDUCTIVITY},
                                   selection=['slab'])]
    spec.physics.append(PhysicsSpec(_HEAT, HEAT_TYPE_NAME, settings={'T0': _T0}, features=[
        FeatureSpec('walls', 'temperature', ['x_lo', 'x_hi'], {'temperature': _T0})]))
    spec.couplings = [CouplingSpec('induction', INDUCTION_COUPLING_NAME, _MAGNETIC, _HEAT)]
    spec.derived_values.append(DerivedValueSpec('Q_total', 'Q', ['all'], 'integral'))
    return {_RUN: with_exact_cg(spec)}


# sheet on x = 0.3 mm (outline of [x_s, L]), impedance conductor [0.6 mm, L]: copper, mu_r 1, d = 50 um
_SURFACE_SHEET_X = 0.3e-3
_SURFACE_CONDUCTOR_X = 0.6e-3
_SURFACE_SHEET_THICKNESS = 5e-5
_SURFACE_TOLERANCE = 1e-5     # float32 heat source per element


def _surface_loss_specs():
    """'run': the 1D thin-layer layout of selftests_thin_layers (P2 triangles, A0 on the drive strip, symmetry y): a
    thin_layer 'sheet' on x_s and an impedance_boundary 'wall' on the conductor [x_c, L]; heat (k = 1, T0 walls on
    x_lo / x_hi) on the same mesh with magnetic_heat_induction."""
    spec = _ac_model(
        'Self-test: thin-sheet and impedance-boundary loss heating (magnetic_fields_ac -> heat)',
        [FeatureSpec('drive', 'fixed_potential', ['drive_strip'], {'potential': _DRIVE_POTENTIAL}),
         FeatureSpec('sheet', 'thin_layer', ['beyond'], {'thickness': _SURFACE_SHEET_THICKNESS,
                                                        'conductivity': _COPPER, 'relative_permeability': 1.0}),
         FeatureSpec('wall', 'impedance_boundary', ['conductor'], {'conductivity': _COPPER,
                                                                   'relative_permeability': 1.0}),
         FeatureSpec('mirror', 'symmetry', ['y_lo', 'y_hi'])],
        [MaterialSpec('medium', properties={'k': _SLAB_CONDUCTIVITY}, selection=['all'])],
        [_band('drive_strip', 0.0, _DRIVE_STRIP), _band('beyond', _SURFACE_SHEET_X, _LENGTH),
         _band('conductor', _SURFACE_CONDUCTOR_X, _LENGTH)],
        _SKIN_FREQUENCY,
        [_scalar_value('P_sheet', f'{_MAGNETIC}_sheet_loss'), _scalar_value('P_wall', f'{_MAGNETIC}_wall_loss'),
         _scalar_value('P', f'{_MAGNETIC}_eddy_loss'),
         DerivedValueSpec('Q_total', f'{_HEAT}_Q', ['all'], 'integral'),
         DerivedValueSpec('Q_conductor', f'{_HEAT}_Q', ['conductor'], 'integral')],
        _FIELD_ELEMENT)
    spec.physics.append(PhysicsSpec(_HEAT, HEAT_TYPE_NAME, settings={'T0': _T0}, features=[
        FeatureSpec('walls', 'temperature', ['x_lo', 'x_hi'], {'temperature': _T0})]))
    spec.couplings = [CouplingSpec('induction', INDUCTION_COUPLING_NAME, _MAGNETIC, _HEAT)]
    return {_RUN: spec}


# ---- magnetic_winding_loss_heat: one stranded coil in air, heat on the same mesh ----
_COIL_SIGMA, _COIL_CURRENT, _COIL_TURNS, _COIL_FILL = 5.8e7, 10.0, 20, 0.5   # S/m, A (peak / constant), 1, 1
_COIL_SECTION = (0.008, 0.016)          # m: the 2D coil's x range, as wide as high
_COIL_RING = (0.008, 0.012, 0.004)      # m: the 3D square ring's outer and inner corner, height
_COIL_BOX, _COIL_CELL = (0.04, 0.04, 0.012), 0.004   # m
_COIL_STEP, _COIL_STEPS = 1e-3, 2       # s: the runs in time, heat insulated and stepped as often as the field
_COIL_CAPACITY = (1.0, 100.0)           # kg/m^3, J/(kg K): rises of some kelvin in these steps
_COIL_RUNS = {   # run -> (magnetic type, coupling, mesh kind)
    'axisymmetric': ('magnetic_fields_ac', INDUCTION_COUPLING_NAME, 'tensor'),
    'litz': ('magnetic_fields_ac', INDUCTION_COUPLING_NAME, TRIANGLE_MESH),
    'harmonic_losses': ('magnetic_fields_ac', INDUCTION_COUPLING_NAME, 'tensor'),
    'ac_in_time': ('magnetic_fields_ac', INDUCTION_COUPLING_NAME, TRIANGLE_MESH),
    'ac_3d': ('magnetic_fields_ac_3d', 'magnetic_3d_heat_induction', TETRAHEDRON_MESH),
    'transient': ('magnetic_fields_transient', 'magnetic_transient_heat_loss', TRIANGLE_MESH),
    'transient_3d': ('magnetic_fields_transient_3d', 'magnetic_transient_3d_heat_loss', TETRAHEDRON_MESH)}


def _coil_heat_spec(run):
    magnetic_type, coupling, mesh_kind = _COIL_RUNS[run]
    solid, transient = mesh_kind == TETRAHEDRON_MESH, run.startswith('transient')
    in_time = transient or run == 'ac_in_time'
    geometry_setting = {'geometry': 'axisymmetric'} if run == 'axisymmetric' else {}
    width, height, depth = _COIL_BOX
    faces = ['x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi'][int(run == 'axisymmetric'):6 if solid else 4]
    if solid:
        rings = [GeometrySpec(name, 'box', {
            'x0': corner, 'x1': width - corner, 'y0': corner, 'y1': height - corner,
            'z0': 0.5 * (depth - _COIL_RING[2]), 'z1': 0.5 * (depth + _COIL_RING[2])})
            for name, corner in zip(('outer', 'inner'), _COIL_RING)]
        geometry = [*rings, GeometrySpec('winding', 'difference', {'base': 'outer', 'subtract': ['inner']})]
    else:
        half = 0.5 * (_COIL_SECTION[1] - _COIL_SECTION[0])
        geometry = [GeometrySpec('winding', 'rectangle', {'x0': _COIL_SECTION[0], 'y0': 0.5 * height - half,
                                                          'x1': _COIL_SECTION[1], 'y1': 0.5 * height + half})]
    coil = {'current': _COIL_CURRENT, 'turns': _COIL_TURNS,
            **({'winding': 'litz', 'strands': 50, 'strand_diameter': 2e-4} if run == 'litz'
               else {'fill_factor': _COIL_FILL}), **({'waveform': 'constant'} if transient else {})}
    features = [FeatureSpec('wall', 'magnetic_insulation', faces), FeatureSpec('coil', 'coil', ['winding'], coil)]
    values = [DerivedValueSpec('Q', f'{_HEAT}_Q', ['all'], 'integral'),
              _scalar_value('P_eddy', f'{_MAGNETIC}_eddy_loss')]
    if run == 'harmonic_losses':
        triangle = [[0.0, -_COIL_CURRENT], [0.5, _COIL_CURRENT]]
        features += [FeatureSpec('current', 'winding',
                                 params={'coils': ['coil'], 'waveform': 'table', 'current_table': triangle}),
                     FeatureSpec('period', 'harmonic_losses')]
    else:
        values.append(_scalar_value('P_winding', f'{_MAGNETIC}_winding_loss'))
    if not transient:
        values.append(_scalar_value('P_magnetic', f'{_MAGNETIC}_magnetic_loss'))
    body = {'k': 1.0}
    heat = PhysicsSpec(_HEAT, HEAT_TYPE_NAME, settings={'T0': _T0, **geometry_setting}, features=[
        FeatureSpec('walls', 'temperature', ['y_lo', 'y_hi'], {'temperature': _T0})])
    if in_time:
        body.update(zip(('rho', 'cp'), _COIL_CAPACITY))
        heat.settings.update(time_mode='transient', time_step=_COIL_STEP)
        heat.features.clear()
        values.append(DerivedValueSpec('stored', f'{math.prod(_COIL_CAPACITY)!r}*{_HEAT}_T_rise', ['all'], 'integral'))
    return ModelSpec(
        title=f'Self-test: winding loss of a coil as heat ({run})',
        domain=DomainSpec(size_x=width, size_y=height, size_z=depth if solid else None), geometry=geometry,
        materials=[MaterialSpec('body', properties=body, selection=['all']),
                   MaterialSpec('copper', properties={**body, 'sigma_dc': _COIL_SIGMA}, selection=['winding'])],
        physics=[PhysicsSpec(_MAGNETIC, magnetic_type, settings={
                     **({'time_step': _COIL_STEP} if transient else {'frequency': 1e4}), **geometry_setting},
                     features=features), heat],
        couplings=[CouplingSpec('loss', coupling, _MAGNETIC, _HEAT)],
        mesh=MeshSpec(kind=mesh_kind, mode='uniform', dx=_COIL_CELL,
                      **({} if mesh_kind == 'tensor' else {'mesher': 'builtin'})),
        study=(StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _COIL_STEPS * _COIL_STEP}) if in_time
               else StudySpec(type=STATIONARY_STUDY)),
        derived_values=values)


def _lorentz_specs():
    """'run': J = 1e6 A/m^2 in the band, insulation x_lo, symmetry x_hi and y faces; a solid fixed on both x faces and
    magnetic_solid_lorentz_force."""
    return {_RUN: with_exact_cg(ModelSpec(
        title='Self-test: Lorentz force on a current sheet (magnetostatics -> solid_mechanics)',
        domain=DomainSpec(size_x=_LENGTH, size_y=_WIDTH), geometry=[_band_rectangle('band', *_BAND)],
        materials=[MaterialSpec('copper', properties={'youngs_modulus': _YOUNGS_MODULUS,
                                                      'poisson_ratio': _POISSON_RATIO}, selection=['all'])],
        physics=[PhysicsSpec(_MAGNETIC, MAGNETOSTATICS_TYPE_NAME, features=[
                     FeatureSpec('wall', 'magnetic_insulation', ['x_lo']),
                     FeatureSpec('mirror', 'symmetry', ['x_hi', 'y_lo', 'y_hi']),
                     FeatureSpec('sheet', 'current_source', ['band'], {'density': _CURRENT_DENSITY})]),
                 PhysicsSpec(_SOLID, SOLID_TYPE_NAME, features=[
                     FeatureSpec('left', 'fixed', ['x_lo']), FeatureSpec('right', 'fixed', ['x_hi'])])],
        couplings=[CouplingSpec('lorentz', LORENTZ_COUPLING_NAME, _MAGNETIC, _SOLID)],
        mesh=MeshSpec(mode='uniform', dx=_CELL), study=StudySpec(type=STATIONARY_STUDY)))}


# ---- checks ----
def _plain_field(results, name):
    """float64 window values of a field of any physics (the 1D layout's shape)."""
    values = np.asarray(results.field(name).values, dtype=np.float64)
    if values.shape != (round(_LENGTH / _CELL), round(_WIDTH / _CELL)):
        raise ValueError(f'{name}: expected the 1D layout window, got {values.shape}')
    return values


def _check_induction(results_by_name):
    """Q = q_eddy + q_magnetic cellwise, Q against the exact skin loss, integral Q = eddy_loss, and T - T0 against
    the exact discrete Dirichlet line of the run's own Q."""
    results = results_by_name[_RUN]
    loss_density, edges, _ = _window_field(results, 'q_eddy')
    magnetic_loss_density, _, _ = _window_field(results, 'q_magnetic')
    heat_source = _plain_field(results, f'{_HEAT}.Q')
    rise = _plain_field(results, f'{_HEAT}.T_rise')
    widths = np.diff(edges)
    exact_loss = _skin_solution(edges)
    rise_closed = _dirichlet_line_rise(widths, heat_source.mean(axis=1), _SLAB_CONDUCTIVITY)
    rise_peak = float(np.max(rise_closed))
    eddy_loss = _derived_value(results, 'P')
    total_source = _derived_value(results, 'Q_total')
    errors = {'Q_transfer': max_relative_error(heat_source, loss_density + magnetic_loss_density,
                                               float(np.max(loss_density))),
              'Q_skin': max_relative_error(heat_source[1:], exact_loss['q_eddy'][:, None], float(np.max(exact_loss['q_eddy']))),
              'Q_integral': relative_error(total_source, eddy_loss),
              'T_rise': max_relative_error(rise, rise_closed[:, None], rise_peak)}
    return _report(float(np.max(rise)), rise_peak, errors, eddy_loss_W_per_m=eddy_loss,
                   Q_integral_W_per_m=total_source, T_rise_max_K=float(np.max(rise)),
                   drive_potential_T_m=_DRIVE_POTENTIAL, frequency_Hz=_SKIN_FREQUENCY, n_cells=list(rise.shape))


def _check_surface_losses(results_by_name):
    """Both surface losses positive, eddy_loss 0 (no volume conductor), the heat source integral = sheet_loss +
    wall_loss, and its integral over the conductor = wall_loss (the impedance loss sits in the conductor's skin
    elements, the sheet loss beside the sheet)."""
    results = results_by_name[_RUN]
    values = {name: _derived_value(results, name) for name in ('P_sheet', 'P_wall', 'P', 'Q_total', 'Q_conductor')}
    checks = SubChecks()
    checks.add('losses_positive', values['P_sheet'] > 0.0 and values['P_wall'] > 0.0,
               [values['P_sheet'], values['P_wall']])
    checks.add_error('eddy_loss_zero', abs(values['P']) / values['P_wall'], _SURFACE_TOLERANCE)
    checks.add_relative('heat_total', values['Q_total'], values['P_sheet'] + values['P_wall'], _SURFACE_TOLERANCE)
    checks.add_relative('heat_in_conductor', values['Q_conductor'], values['P_wall'], _SURFACE_TOLERANCE)
    return checks.result(**values)


def _check_coil_heat(results_by_name):
    """Per run: the winding loss against R_dc <I^2>, R_dc = turns^2 path / (fill area sigma_dc), and the integral of the
    heat source against the magnetic losses (each once); in time the heat stored against the closed loss times the
    duration: the first step has its loss and the last one is not left out."""
    checks, details = SubChecks(), {}
    side = _COIL_SECTION[1] - _COIL_SECTION[0]
    per_path = _COIL_TURNS ** 2 / (_COIL_FILL * _COIL_SIGMA)
    ring = 4.0 * (_COIL_BOX[0] - _COIL_RING[0] - _COIL_RING[1]) / ((_COIL_RING[1] - _COIL_RING[0]) * _COIL_RING[2])
    closed = {'axisymmetric': 0.5 * per_path * 2.0 * math.pi * 0.5 * sum(_COIL_SECTION) / side ** 2,
              'harmonic_losses': per_path / side ** 2 / 3.0,   # triangle wave: <I^2> = I^2 / 3
              'ac_in_time': 0.5 * per_path / side ** 2,
              'ac_3d': 0.5 * per_path * ring, 'transient': per_path / side ** 2, 'transient_3d': per_path * ring}
    for run, results in results_by_name.items():
        names = ('P_eddy', *(('P_winding',) if run != 'harmonic_losses' else ()),
                 *(('P_magnetic',) if not run.startswith('transient') else ()))
        losses = {name: _derived_value(results, name) for name in names}
        heat = _derived_value(results, 'Q')
        checks.add_relative(f'{run}_heat', heat, sum(losses.values()), _SURFACE_TOLERANCE)
        if run in closed:
            checks.add_relative(f'{run}_loss', heat, closed[run] * _COIL_CURRENT ** 2, _SURFACE_TOLERANCE)
        else:
            checks.add(f'{run}_parts', min(losses['P_winding'], losses['P_magnetic']) > 0.0, losses)
        details[run] = {'Q': heat, **losses}
        if 'stored' in results.summary()['derived']:
            details[run]['stored'] = stored = _derived_value(results, 'stored')
            checks.add_relative(f'{run}_stored', stored,
                                closed[run] * _COIL_CURRENT ** 2 * _COIL_STEPS * _COIL_STEP, _SURFACE_TOLERANCE)
    return checks.result(**details)


def _check_lorentz(results_by_name):
    """body_force_x = -J B_y (exact discrete B) and body_force_y = 0 in the solid; the support reactions balance the
    closed-form total force mu0 J^2 w^2 L_y / 2."""
    results = results_by_name[_RUN]
    flux_density, edges, _ = _window_field(results, 'B_y')
    force_x = _plain_field(results, f'{_SOLID}.body_force_x')
    force_y = _plain_field(results, f'{_SOLID}.body_force_y')
    force_closed, total_closed = _sheet_force_density(edges)
    widths = np.diff(edges)
    cell_height = _WIDTH / force_x.shape[1]
    total_load = float(np.sum(force_x * widths[:, None])) * cell_height
    reaction = sum(float(results.result(_SOLID, name)['F_x']) for name in ('left', 'right'))
    scale = float(np.max(np.abs(force_closed)))
    errors = {'body_force_x': max_relative_error(force_x, force_closed[:, None], scale),
              'body_force_y': max_relative_error(force_y, 0.0, scale),
              'total_force': relative_error(total_load, total_closed),
              'reaction_balance': relative_error(-reaction, total_closed)}
    return _report(total_load, total_closed, errors, unit='N/m', reaction_N_per_m=reaction,
                   B_y_min_T=float(np.min(flux_density)), n_cells=list(force_x.shape))


# ---- cases ----
INDUCTION_CASES = (
    SelfTestCase(
        name='magnet_induction_heating_strip', label='Magnetic AC -> heat: induction heating of a copper slab',
        description=('The skin-slab model of magnet_ac_cpu_gpu (copper window of 10 um cells, A = '
                     f'{_DRIVE_POTENTIAL:g} T m held on the first column, f = {_SKIN_FREQUENCY:g} Hz, symmetry y '
                     f'faces) plus heat with k = {_SLAB_CONDUCTIVITY:g} W/(m K) (a ~1 K rise), T0 walls on x_lo / x_hi '
                     f'(float64 CG to {EXACT_CG_TOLERANCE:g}) and {INDUCTION_COUPLING_NAME}, stationary. '
                     'Exact: heat Q = q_eddy + q_magnetic cellwise (a float32 copy), Q against the exact discrete skin '
                     'loss sigma omega^2 |A|^2 / 2, the integral of Q = the eddy_loss scalar, and T - T0 against the '
                     '3-point Dirichlet line solved densely for the run\'s own y-mean Q. error = max of the four; '
                     f'measured = max T - T0 [K]; tolerance {_TOLERANCE:g} (CG residual and float32 storage). Pins the '
                     "transfer, its 'sum' slot and the units of the loss density. Variant cpu: the same run on the "
                     'cpu backend, same tolerance.'),
        specs=_induction_specs, check=_check_induction, variants=_CPU_VARIANTS),
    SelfTestCase(
        name='magnet_induction_heating_surface_losses',
        label='Magnetic AC -> heat: thin-sheet and impedance-boundary losses as heat',
        description=(f'The 1D layout of magnet_ac_fem_thin_sheet (P2 triangles of {_FIELD_ELEMENT * 1e6:g} um, A0 = '
                     f'{_DRIVE_POTENTIAL:g} T m held on the drive strip, symmetry y faces, f = {_SKIN_FREQUENCY:g} '
                     f'Hz): a copper thin_layer of d = {_SURFACE_SHEET_THICKNESS * 1e6:g} um on x = '
                     f'{_SURFACE_SHEET_X * 1e3:g} mm and a copper impedance_boundary on the conductor [x = '
                     f'{_SURFACE_CONDUCTOR_X * 1e3:g} mm, L]; steady heat on the same mesh (T0 on both x faces) with '
                     f'{INDUCTION_COUPLING_NAME}. The integral of the heat source Q equals sheet_loss + wall_loss, its '
                     'integral over the conductor equals wall_loss (the impedance loss heats the conductor skin), '
                     'eddy_loss is 0 (the closed-form loss magnitudes are checked by the thin-layer self-tests). '
                     f'Relative tolerance {_SURFACE_TOLERANCE:g} (float32 heat source). Pins the transfer of the '
                     'surface losses and its conservation.'),
        specs=_surface_loss_specs, check=_check_surface_losses),
    SelfTestCase(
        name='magnetic_winding_loss_heat', label='Magnetic AC / transient, 2D / 3D -> heat: winding loss of a coil',
        description=(f'One stranded coil ({_COIL_TURNS} turns, {_COIL_CURRENT:g} A, sigma_dc {_COIL_SIGMA:g} S/m) in '
                     f'air, heat on the same mesh of {_COIL_CELL * 1e3:g} mm. Runs axisymmetric (tensor, '
                     f'{INDUCTION_COUPLING_NAME}), litz (triangles; proximity loss in magnetic_loss, skin effect in '
                     'winding_loss), harmonic_losses (tensor, a triangle current: the winding loss is in eddy_loss), '
                     'ac_3d and transient_3d (a square ring on tetrahedra), transient and ac_in_time '
                     f'(triangles). In the last three heat is insulated and takes {_COIL_STEPS} steps under a constant '
                     'current or amplitude, in the others it is steady. The integral of the heat source equals '
                     'the sum of the loss scalars, each once, and (all but litz) the closed form R_dc <I^2>, R_dc = '
                     f'turns^2 path / (fill area sigma_dc), and the heat stored in time is that loss times the '
                     f'duration, no step without its loss; relative {_SURFACE_TOLERANCE:g} (float32 heat source). '
                     'Variant cpu: the same runs on the cpu backend, same tolerance.'),
        specs=lambda: {run: _coil_heat_spec(run) for run in _COIL_RUNS}, check=_check_coil_heat,
        variants=(SelfTestVariant('cpu', tolerance=_SURFACE_TOLERANCE, backend='cpu'),)),
)

LORENTZ_CASES = (
    SelfTestCase(
        name='magnet_lorentz_force_sheet', label='Magnetostatics -> solid: Lorentz force on a current sheet',
        description=(f'J_z = {_CURRENT_DENSITY:g} A/m^2 in the band x in [{_BAND[0] * 1e3:g}, {_BAND[1] * 1e3:g}] mm '
                     f'of the 1 x 0.1 mm window ({_CELL * 1e6:g} um cells), magnetic insulation on x_lo, symmetry on '
                     'x_hi and the y faces: face H_y = -(current right of the face) exactly, B_y = mu0 times its centre '
                     'mean (<= 0 in the band). A solid (E = 1.1e11 Pa, nu = 0.34) everywhere, fixed on both x faces, '
                     f'float64 CG to {EXACT_CG_TOLERANCE:g}, receives {LORENTZ_COUPLING_NAME}. Exact: '
                     'body_force_x = -J B_y, body_force_y = 0, the total force mu0 J^2 w^2 L_y / 2 per m of depth (the '
                     'trapezoid rule is exact on the linear H), and the two support reactions balance it. error = max '
                     f'of the four; measured = the total load [N/m]; tolerance {_TOLERANCE:g}. Pins the sign of J x B, '
                     'the transfer of the force pair and its reach into the solid load. Variant cpu: the same run on '
                     'the cpu backend, same tolerance.'),
        specs=_lorentz_specs, check=_check_lorentz, variants=_CPU_VARIANTS),
)
