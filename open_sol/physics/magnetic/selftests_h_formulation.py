"""Self-tests of magnetic_fields_h_transient (h_formulation.py): the transport AC loss of a round superconducting wire
(E-J power law) against an independent 1D power-law solution of the same wire, Norris's critical-state value and the
energy balance; the magnetisation AC loss of a long superconducting cylinder in an axial field (axisymmetric, a half
model on a symmetry plane) against an independent 1D power-law solution in r (Bean's closed form reported); a
homogenised winding of tapes in a uniform field against the closed form of its law (elliptic Kim, current sharing); a
uniform applied field over a saturating window (planar bh_curve table, axisymmetric J_s curve) relaxing to B = B(H0)
with the stored energy (H0 B(H0) - W(H0)) V. External circuit: a wire driven by a voltage source through a resistor
reaching its DC end state V / (R + R_wire), the field's input energy matching the circuit's V I. Periodic condition: a
field step on a copper strip one cell of a periodic row (x_lo -> x_hi) against the slab flux-diffusion series of
selftests_transient3d (the tied edge circulations and the cell count of the totals); an applied field along the cut
(the eddy loss of a row of plates) and a half-turn sector against its full model. A permeability changing at constant H
(the loss of dB/dt). Linear permanent
magnets: a closed stack of layers against its magnetic circuit (the static start, kept by the steps, and a ramp of the
remanence beside copper). Jiles-Atherton iron in a cyclic uniform field against a fine integration of the scalar law.
Infinite elements: the
conducting permeable cylinder / sphere of selftests_infinite's transient case in a stepped field applied at infinity,
at its DC limit against the closed forms, with the energy balance of the lifted field. Registered by definition_h
(H_FORMULATION_SELFTEST_CASES)."""
import math

from ...core.constants import MU0, TRIANGLE_MESH
from ...model.schema import GLOBAL_DERIVED_OPERATION, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, RefinementSpec, SolverDefaultsSpec, StudySpec)
from .selftests_infinite import _ELEMENT as _LAYER_ELEMENT
from .selftests_infinite import _FIELD as _LAYER_FIELD
from .selftests_infinite import _HALF as _LAYER_HALF
from .selftests_infinite import _RADIUS as _LAYER_RADIUS
from .selftests_infinite import (_IMPROVEMENT, _PERMEABILITY, _TRANSIENT_AXIAL_PROBES, _TRANSIENT_PROBES,
                                 _TRANSIENT_SIGMA, _TRANSIENT_STEP, _TRANSIENT_STEPS, _TRANSIENT_TOLERANCE,
                                 _axial_offset, _circle, _cylinder_field, _layer_feature, _points, _ring)
from .selftests_transient3d import (_SLAB_CELL, _SLAB_FIELD, _SLAB_RANGE, _SLAB_RUNS, _SLAB_SIGMA, _SLAB_SIZE,
                                    _SLAB_SKIP, _SLAB_STEP, _SLAB_STEPS, _slab_centre_flux, _slab_eddy_loss)

H_TYPE_NAME = 'magnetic_fields_h_transient'   # = definition_h.MAGNETIC_H_TYPE_NAME (not imported)
_PHYSICS = 'magnetic'

# ---- magnetic_h_norris_round_wire ----
_RADIUS, _HALF = 1e-3, 2e-3                      # m: wire radius, half window (wire centred)
_FINE, _COARSE = 80e-6, 0.4e-3                   # m: triangles in the wire, outside
_CRITICAL, _INDEX, _CRITICAL_FIELD = 1e8, 25.0, 1e-4   # J_c [A/m^2], n, E_c [V/m]
_CRITICAL_CURRENT = _CRITICAL * math.pi * _RADIUS ** 2   # I_c [A]
_FRACTION = 0.6                                  # F = I_m / I_c
_AMPLITUDE = _FRACTION * _CRITICAL_CURRENT       # I_m [A]
# 5 Hz puts the surface E above E_c at this I_m (mu0 dI/dt ln(R / a) / 2 pi): the power law sits above Bean
_FREQUENCY, _STEPS, _PERIODS = 5.0, 100, 2       # Hz, backward-Euler steps per period, periods (the second measured)
_REFERENCE_CELLS, _REFERENCE_SAMPLES = 200, 4000   # radial cells of the 1D reference, loss samples over a period
_TOLERANCE = 0.08          # 80 um triangles (a few across the current shell) and the steps against the fine 1D solution
_NORRIS_TOLERANCE = 0.3    # n 25 with the surface E above E_c: J above J_c in the shell, the loss above Bean's
_BALANCE_TOLERANCE = 1e-4  # |energy_balance_error| / loss_energy (Newton residual)


def _value(name, scalar):
    return DerivedValueSpec(name, f'{_PHYSICS}_{scalar}', [], GLOBAL_DERIVED_OPERATION)


def _wire_spec():
    """The wire at the centre of a 4 mm square, superconductor and conductor features over it, I = I_m sin(2 pi f t);
    every outer face at the default (the line-current field of the transport current)."""
    features = [FeatureSpec('tape', 'superconductor', ['wire'], {'critical_current_density': _CRITICAL,
                                                                 'power_index': _INDEX,
                                                                 'critical_field': _CRITICAL_FIELD}),
                FeatureSpec('transport', 'conductor', ['wire'], {'current': _AMPLITUDE, 'waveform': 'sine',
                                                                 'frequency': _FREQUENCY})]
    step = 1.0 / (_FREQUENCY * _STEPS)
    return ModelSpec(
        title='Superconducting round wire with an AC transport current (H formulation, E-J power law)',
        domain=DomainSpec(size_x=2 * _HALF, size_y=2 * _HALF),
        geometry=[GeometrySpec('wire', 'circle', {'cx': _HALF, 'cy': _HALF, 'r': _RADIUS})],
        materials=[],
        physics=[PhysicsSpec(_PHYSICS, H_TYPE_NAME, settings={'time_step': step, 'thickness': 1.0,
                                                              'nonlinear_tolerance': 1e-8,
                                                              'nonlinear_max_iterations': 100},
                             features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='nonuniform', dx=_COARSE,
                         refinements=[RefinementSpec('wire', _FINE)])],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _PERIODS / _FREQUENCY}),
        derived_values=[_value('Q_cycle', 'tape_cycle_loss'), _value('E_loss', 'loss_energy'),
                        _value('balance_error', 'energy_balance_error')])


def _norris_loss() -> float:
    """Norris's critical-state transport loss per cycle and length of a round wire [J/m]."""
    fraction = _FRACTION
    return (MU0 * _CRITICAL_CURRENT ** 2 / math.pi
            * ((1.0 - fraction) * math.log(1.0 - fraction) + (2.0 - fraction) * fraction / 2.0))


def _power_law_wire_loss() -> float:
    """Loss of the last period per length [J/m] by an independent 1D solution of the same power law: the enclosed
    current u(r) = 2 pi r H_theta at the cell edges, mu0 du/dt = 2 pi r dE/dr, J the cell mean of du / (2 pi r dr),
    u(0) = 0, u(R) = I(t); adaptive LSODA."""
    import numpy as np
    from scipy.integrate import solve_ivp
    edges = np.linspace(0.0, _RADIUS, _REFERENCE_CELLS + 1)
    areas = math.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    width = _RADIUS / _REFERENCE_CELLS
    omega = 2.0 * math.pi * _FREQUENCY

    def current_and_field(time, inner):   # inner: u / I_m at the interior edges
        levels = np.concatenate(([0.0], inner, [math.sin(omega * time)]))
        current = np.diff(levels) * _AMPLITUDE / areas
        ratio = current / _CRITICAL
        return current, _CRITICAL_FIELD * np.abs(ratio) ** (_INDEX - 1.0) * ratio

    def rate(time, inner):
        electric = current_and_field(time, inner)[1]
        return 2.0 * math.pi * edges[1:-1] * np.diff(electric) / (MU0 * width * _AMPLITUDE)

    period = 1.0 / _FREQUENCY
    end = _PERIODS * period
    times = np.linspace(end - period, end, _REFERENCE_SAMPLES + 1)
    solution = solve_ivp(rate, (0.0, end), np.zeros(_REFERENCE_CELLS - 1), method='LSODA', t_eval=times, lband=1,
                         uband=1, rtol=1e-7, atol=1e-9, max_step=period / _STEPS)
    if not solution.success:
        raise RuntimeError(f'the 1D power-law wire reference failed: {solution.message}')
    power = np.empty(times.size)
    for index, time in enumerate(times):
        current, electric = current_and_field(time, solution.y[:, index])
        power[index] = float((current * electric) @ areas)
    return float(np.sum(0.5 * (power[1:] + power[:-1]) * np.diff(times)))


def _check_wire(results_by_name):
    """The last period's tape_cycle_loss against the 1D power-law solution and Norris; the energy balance."""
    derived = results_by_name['run'].summary()['derived']
    loss = float(derived['Q_cycle'])
    checks = SubChecks()
    checks.add_relative('cycle_loss_power_law', loss, _power_law_wire_loss(), _TOLERANCE)
    checks.add_relative('cycle_loss_norris', loss, _norris_loss(), _NORRIS_TOLERANCE)
    checks.add_error('energy_balance', abs(float(derived['balance_error'])) / abs(float(derived['E_loss'])),
                     _BALANCE_TOLERANCE)
    return checks.result(critical_current_A=_CRITICAL_CURRENT)


# ---- magnetic_h_superconductor_winding ----
_TAPE = (4e-3, 1e-6, 2)                          # m, m: tape width and thickness; tapes in parallel per turn
_TAPE_CRITICAL, _TAPE_INDEX, _TAPE_NORMAL = 2.5e10, 10.0, 2e-9   # J_c0 [A/m^2], n, normal_resistivity [Ohm m]
_TAPE_KIM = (1.0, 4.0, 0.7)                      # elliptic Kim law: B across, along the tape face [T], exponent
_TAPE_FIELD, _TAPE_ANGLE = 2.0, 60.0             # T, deg from the tape face (x)
_TAPE_WEAK = 0.5                                 # critical_current_factor of the second block
_TAPE_LOAD = 0.9                                 # turn current / I_c(B) of the sound turns (1.8 in the weak block)
_TAPE_STEP, _TAPE_STEPS = 0.2, 5                 # s, steps (the first is the ramp; then the screening currents decay)
_TAPE_TOLERANCE = 5e-3     # the rest of the screening currents, self field (a few mT in 2 T)


def _tape_critical_current() -> float:
    """I_c(B) of a sound turn [A] in the applied field."""
    across, along = (_TAPE_FIELD * part(math.radians(_TAPE_ANGLE)) for part in (math.sin, math.cos))
    width, thickness, tapes = _TAPE
    return (_TAPE_CRITICAL * (1.0 + math.hypot(across / _TAPE_KIM[0], along / _TAPE_KIM[1])) ** -_TAPE_KIM[2]
            * width * thickness * tapes)


def _tape_winding_spec():
    """Two rectangles of two turns each, homogenised, at rest in a uniform field with a constant current."""
    blocks = {'sound': 2e-3, 'weak': 5e-3}
    width, thickness, tapes = _TAPE
    drive = {'waveform': 'constant', 'ramp_time': _TAPE_STEP}
    features = [FeatureSpec('coil', 'winding', list(blocks), {
                    'current': _TAPE_LOAD * _tape_critical_current(), 'turns_y': 2, 'conductor_width': width,
                    'conductor_thickness': thickness, 'tapes_parallel': tapes,
                    'critical_current_factor': f'where(turn > 2, {_TAPE_WEAK}, 1)', **drive}),
                FeatureSpec('tape', 'superconductor', list(blocks), {
                    'critical_current_density': _TAPE_CRITICAL, 'power_index': _TAPE_INDEX,
                    'critical_field': _CRITICAL_FIELD, 'normal_resistivity': _TAPE_NORMAL,
                    'field_dependence': 'elliptic_kim', 'kim_field': _TAPE_KIM[0], 'kim_field_along': _TAPE_KIM[1],
                    'kim_exponent': _TAPE_KIM[2]}),
                FeatureSpec('applied', 'external_field', ['all'], {
                    'B_x': _TAPE_FIELD * math.cos(math.radians(_TAPE_ANGLE)),
                    'B_y': _TAPE_FIELD * math.sin(math.radians(_TAPE_ANGLE)), **drive})]
    return ModelSpec(
        title='Homogenised winding of superconducting tapes in a uniform field (H formulation)',
        domain=DomainSpec(size_x=12e-3, size_y=8e-3),
        geometry=[GeometrySpec(name, 'rectangle', {'x0': 4e-3, 'x1': 4e-3 + width, 'y0': low, 'y1': low + 1e-3})
                  for name, low in blocks.items()],
        materials=[],
        physics=[PhysicsSpec(_PHYSICS, H_TYPE_NAME, settings={'time_step': _TAPE_STEP, 'thickness': 1.0,
                                                              'air_resistivity': 0.5}, features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='nonuniform', dx=2e-3,
                         refinements=[RefinementSpec(name, 0.5e-3) for name in blocks])],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _TAPE_STEPS * _TAPE_STEP}))


def _check_tape_winding(results_by_name):
    """Per turn the current of J_c(B) (E / E_c)^(1/n) + E / rho_n at E = its voltage per length; the totals."""
    table = results_by_name['run'].result(_PHYSICS, 'coil')
    critical = _tape_critical_current()
    section = math.prod(_TAPE)
    checks = SubChecks()
    for row in table['rows']:
        turn = dict(zip(table['columns'], row))
        factor = _TAPE_WEAK if turn['domain'] == 'weak' else 1.0
        current = (factor * critical * (turn['voltage'] / _CRITICAL_FIELD) ** (1.0 / _TAPE_INDEX)
                   + section * turn['voltage'] / _TAPE_NORMAL)
        checks.add_relative(f"turn_{turn['turn']}_current", current, _TAPE_LOAD * critical, _TAPE_TOLERANCE)
    checks.add('turns', len(table['rows']) == 4, len(table['rows']))
    checks.add_relative('series_voltage', table['voltage'], math.fsum(row[7] for row in table['rows']), 1e-9)
    return checks.result(critical_current_A=critical)


# ---- magnetic_h_bean_cylinder_axial ----
_ROD_RADIUS = 1e-3                               # m: cylinder radius = the window width (x = r from the axis)
_ROD_CELL = 20e-6                                # m: triangle size; the window is two rows high
_ROD_HEIGHT = 2 * _ROD_CELL                      # m: drawn height above the y_lo symmetry plane (unfolded: twice)
_ROD_FIELD_FRACTION = 0.5                        # H_m / H_p, H_p = J_c R (full penetration field)
_ROD_FIELD = _ROD_FIELD_FRACTION * _CRITICAL * _ROD_RADIUS   # H_m [A/m]
# 1 Hz puts the surface E at the field's zero crossing near E_c (mu0 omega H_m^2 / 2 J_c)
_ROD_FREQUENCY, _ROD_STEPS, _ROD_PERIODS = 1.0, 100, 2   # Hz, backward-Euler steps per period, periods (last measured)
# Reference: the same power law solved in 1D for H_z(r). Bean's value is only reported: below E_c the current creeps
# under J_c, so the flux goes deeper and the loss lies above it (as for the A-formulation slab)
_ROD_TOLERANCE = 0.05      # 20 um triangles and backward-Euler steps against the fine 1D solution


def _rod_spec():
    """The cylinder r <= R filling the axisymmetric window (two triangle rows high) with a symmetry plane on y_lo, a
    superconductor over it and an axial external field B = mu0 H_m sin(2 pi f t) held on x_hi (y_hi holds H_r = 0):
    the infinite cylinder, 1D in r."""
    features = [FeatureSpec('rod_sc', 'superconductor', ['rod'], {'critical_current_density': _CRITICAL,
                                                                  'power_index': _INDEX,
                                                                  'critical_field': _CRITICAL_FIELD}),
                FeatureSpec('applied', 'external_field', ['all'], {'B_x': 0.0, 'B_y': MU0 * _ROD_FIELD,
                                                                   'waveform': 'sine', 'frequency': _ROD_FREQUENCY}),
                FeatureSpec('midplane', 'symmetry', ['y_lo'], {})]
    step = 1.0 / (_ROD_FREQUENCY * _ROD_STEPS)
    return ModelSpec(
        title='Superconducting cylinder in an axial AC field (H formulation, axisymmetric half model)',
        domain=DomainSpec(size_x=_ROD_RADIUS, size_y=_ROD_HEIGHT),
        geometry=[GeometrySpec('rod', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _ROD_RADIUS, 'y1': _ROD_HEIGHT})],
        materials=[],
        physics=[PhysicsSpec(_PHYSICS, H_TYPE_NAME, settings={'geometry': 'axisymmetric', 'time_step': step,
                                                              'nonlinear_tolerance': 1e-8,
                                                              'nonlinear_max_iterations': 100},
                             features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ROD_CELL)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _ROD_PERIODS / _ROD_FREQUENCY}),
        derived_values=[_value('Q_cycle', 'rod_sc_cycle_loss'), _value('E_loss', 'loss_energy'),
                        _value('balance_error', 'energy_balance_error')])


def _bean_cylinder_loss() -> float:
    """Bean's magnetisation loss per cycle [J] of a cylinder of radius R and length 2 h (the unfolded model) in an
    axial field of amplitude H_m < H_p = J_c R: (4 pi / 3) mu0 H_m^3 (R - H_m / (2 J_c)) / J_c per length (the slab
    loss 2 mu0 H_m^3 / 3 J_c per surface area, with the ring weights of the penetrated shell)."""
    per_length = (4.0 * math.pi / 3.0 * MU0 * _ROD_FIELD ** 3 * (_ROD_RADIUS - _ROD_FIELD / (2.0 * _CRITICAL))
                  / _CRITICAL)
    return per_length * 2.0 * _ROD_HEIGHT


def _power_law_rod_loss() -> float:
    """Loss of the last period [J] of the unfolded cylinder (x its height 2 h) by an independent 1D solution of the same
    power law: H_z at the nodes r_i = i dr (r_0 = 0 the axis, r_N = R held at H_a(t)), J_phi = -dH_z/dr per cell, the
    flux balance mu0 V_i dH_i/dt = -(c_i E_i - c_(i-1) E_(i-1)) over the dual rings (V_i = int r dr between the cell
    centres c, V_0 = dr^2 / 8), the loss 2 pi sum c_j dr E_j J_j; adaptive LSODA."""
    import numpy as np
    from scipy.integrate import solve_ivp
    width = _ROD_RADIUS / _REFERENCE_CELLS
    nodes = np.arange(_REFERENCE_CELLS) * width             # the free nodes r_0 .. r_(N-1)
    centres = nodes + 0.5 * width                           # cell j between nodes j and j + 1
    volumes = np.concatenate(([0.5 * centres[0] ** 2], nodes[1:] * width))
    omega = 2.0 * math.pi * _ROD_FREQUENCY

    def current_and_field(time, inner):   # inner: H / H_m at the free nodes
        levels = np.append(inner, math.sin(omega * time)) * _ROD_FIELD
        current = -np.diff(levels) / width
        ratio = current / _CRITICAL
        return current, _CRITICAL_FIELD * np.abs(ratio) ** (_INDEX - 1.0) * ratio

    def rate(time, inner):
        flux = centres * current_and_field(time, inner)[1]   # c_j E_j
        return -(flux - np.concatenate(([0.0], flux[:-1]))) / (MU0 * volumes * _ROD_FIELD)

    period = 1.0 / _ROD_FREQUENCY
    end = _ROD_PERIODS * period
    times = np.linspace(end - period, end, _REFERENCE_SAMPLES + 1)
    solution = solve_ivp(rate, (0.0, end), np.zeros(_REFERENCE_CELLS), method='LSODA', t_eval=times, lband=1,
                         uband=1, rtol=1e-7, atol=1e-9, max_step=period / _ROD_STEPS)
    if not solution.success:
        raise RuntimeError(f'the 1D power-law cylinder reference failed: {solution.message}')
    ring_areas = 2.0 * math.pi * centres * width
    power = np.empty(times.size)
    for index, time in enumerate(times):
        current, electric = current_and_field(time, solution.y[:, index])
        power[index] = float((current * electric) @ ring_areas)
    return float(np.sum(0.5 * (power[1:] + power[:-1]) * np.diff(times))) * 2.0 * _ROD_HEIGHT


def _check_rod(results_by_name):
    """The last period's rod_sc_cycle_loss (the unfolded cylinder: x 2 for the symmetry plane) against the 1D
    power-law solution (Bean's value reported); the energy balance."""
    derived = results_by_name['run'].summary()['derived']
    loss = float(derived['Q_cycle'])
    checks = SubChecks()
    checks.add_relative('cycle_loss_power_law', loss, _power_law_rod_loss(), _ROD_TOLERANCE)
    checks.add_error('energy_balance', abs(float(derived['balance_error'])) / abs(float(derived['E_loss'])),
                     _BALANCE_TOLERANCE)
    return checks.result(penetration_field_A_per_m=_CRITICAL * _ROD_RADIUS, bean_cycle_loss_J=_bean_cylinder_loss())


# ---- magnetic_h_saturable_uniform_field ----
_SAT_SQUARE, _SAT_CELL = 0.01, 2.5e-3            # m: planar window side, triangle size
_SAT_TABLE = ((100.0, 0.5), (300.0, 1.0), (1000.0, 1.4), (5000.0, 1.7))   # bh_curve rows (H [A/m], B [T])
_SAT_FIELD = (360.0, 480.0)                      # A/m: planar H0 (|H0| = 600: inside the 300 - 1000 segment)
_SAT_RADIUS, _SAT_HEIGHT, _SAT_AXIAL_CELL = 5e-3, 5e-3, 1.25e-3   # m: axisymmetric window r <= R, z in [0, h]
_SAT_PERMEABILITY, _SAT_POLARIZATION, _SAT_AXIAL = 1000.0, 1.5, 2000.0   # mu_dc, J_s [T], axial H0 [A/m]
_SAT_STEP, _SAT_STEPS = 1e-3, 6                  # s, backward-Euler steps (eddy time mu L^2 / rho_air ~ 0.1 us)
_SAT_TOLERANCE = 1e-6                            # relative: the Newton tolerance (1e-9) and the relaxation
_SAT_FLUX_TOLERANCE = 1e-5                       # relative: the float32 element field
_SAT_BALANCE_TOLERANCE = 1e-6                    # |energy_balance_error| / input_energy


def _table_stored_energy(field_strength) -> tuple:
    """(B(H0) [T], stored energy density H0 B - int_0^H0 B dH [J/m^3]) of _SAT_TABLE (linear between the rows from
    the origin; H0 below the last row), by the trapezoid rule over the segments (exact for the linear segments)."""
    nodes = ((0.0, 0.0),) + _SAT_TABLE
    coenergy = 0.0
    for (low_h, low_b), (high_h, high_b) in zip(nodes[:-1], nodes[1:]):
        if field_strength <= high_h:
            flux = low_b + (high_b - low_b) * (field_strength - low_h) / (high_h - low_h)
            coenergy += 0.5 * (low_b + flux) * (field_strength - low_h)
            return flux, field_strength * flux - coenergy
        coenergy += 0.5 * (low_b + high_b) * (high_h - low_h)
    raise ValueError(f'H0 = {field_strength} A/m lies beyond the table')


def _saturable_spec(axisymmetric):
    """The window filled with the saturating material, every face at the default (axisymmetric: x_lo the axis), a
    constant external_field H0 = B0 / mu0 held there, a B_y probe; no conductor (air_resistivity only)."""
    if axisymmetric:
        size, cell, flux = (_SAT_RADIUS, _SAT_HEIGHT), _SAT_AXIAL_CELL, (0.0, MU0 * _SAT_AXIAL)
        properties = {'mu_dc': _SAT_PERMEABILITY, 'saturation_polarization': _SAT_POLARIZATION}
        settings = {'geometry': 'axisymmetric'}
    else:
        size, cell, flux = (_SAT_SQUARE, _SAT_SQUARE), _SAT_CELL, tuple(MU0 * value for value in _SAT_FIELD)
        properties = {'bh_curve': [list(row) for row in _SAT_TABLE]}
        settings = {'thickness': 1.0}
    features = [FeatureSpec('applied', 'external_field', ['all'], {'B_x': flux[0], 'B_y': flux[1],
                                                                   'waveform': 'constant'}),
                FeatureSpec('centre_B', 'probe', ['centre_point'], {'component': 'B_y'})]
    return ModelSpec(
        title=f"Saturating {'cylinder in an axial' if axisymmetric else 'square in an oblique'} constant field (H "
              'formulation, co-energy exactness)',
        domain=DomainSpec(size_x=size[0], size_y=size[1]),
        geometry=[GeometrySpec('core', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': size[0], 'y1': size[1]}),
                  GeometrySpec('centre_point', 'point', {'x': 0.53 * size[0], 'y': 0.47 * size[1]})],
        materials=[MaterialSpec('iron', properties=properties, selection=['core'])],
        physics=[PhysicsSpec(_PHYSICS, H_TYPE_NAME, settings={**settings, 'time_step': _SAT_STEP,
                                                              'nonlinear_tolerance': 1e-9,
                                                              'nonlinear_max_iterations': 100},
                             features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=cell)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _SAT_STEP * _SAT_STEPS}),
        derived_values=[_value('W_mag', 'magnetic_energy'), _value('E_in', 'input_energy'),
                        _value('balance_error', 'energy_balance_error')])


def _check_saturable(results_by_name):
    """Per run: magnetic_energy = (H0 B(H0) - W(H0)) x the window volume (planar area x thickness 1 m, axisymmetric
    pi R^2 h), the probed B_y = B(H0) H0_y / |H0|, the energy balance."""
    from .selftests_h_formulation3d import saturated_stored_energy
    checks = SubChecks()
    planar_field = math.hypot(*_SAT_FIELD)
    cases = {'planar': (_table_stored_energy(planar_field), _SAT_SQUARE ** 2, _SAT_FIELD[1] / planar_field),
             'axisymmetric': (saturated_stored_energy(_SAT_AXIAL, _SAT_PERMEABILITY, _SAT_POLARIZATION),
                              math.pi * _SAT_RADIUS ** 2 * _SAT_HEIGHT, 1.0)}
    expected = {}
    for name, ((flux_density, density), volume, share) in cases.items():
        results = results_by_name[name]
        derived = results.summary()['derived']
        expected[f'{name}_energy_expected_J'] = density * volume
        checks.add_relative(f'{name}_magnetic_energy', float(derived['W_mag']), density * volume, _SAT_TOLERANCE)
        probe = results.result(_PHYSICS, 'centre_B')['values']
        checks.add_error(f'{name}_probe_B_y', abs(float(probe[-1]) - flux_density * share) / flux_density,
                         _SAT_FLUX_TOLERANCE)
        checks.add_error(f'{name}_energy_balance', abs(float(derived['balance_error'])) / abs(float(derived['E_in'])),
                         _SAT_BALANCE_TOLERANCE)
    return checks.result(**expected)


# ---- magnetic_h_circuit_wire_dc ----
_CIRCUIT_HALF, _CIRCUIT_SIDE = 2e-3, 1e-3         # m: half window, side of the square wire (centred)
_CIRCUIT_COARSE, _CIRCUIT_FINE = 0.4e-3, 0.25e-3  # m: triangles outside, in the wire
_CIRCUIT_SIGMA = 1e6                              # S/m: R_wire = 1 / (sigma side^2) = 1 Ohm per metre
_CIRCUIT_SOURCE, _CIRCUIT_RESISTANCE = 1.0, 1.0   # V, Ohm
# L ~ 0.3 uH/m and the wire's diffusion time ~ 0.3 us: both decay by ~1e-13 over 20 backward-Euler steps of 1 us
_CIRCUIT_STEP, _CIRCUIT_STEPS = 1e-6, 20
_CIRCUIT_TOLERANCE = 1e-6          # DC end state (float32 sigma 1e6 is exact; the transient has decayed to ~1e-13)
_CIRCUIT_ENERGY_TOLERANCE = 1e-6   # field input energy against sum dt V I of the circuit; the field balance


def _circuit_wire_spec():
    """A square normal-conducting wire at the centre of a 4 mm square, a conductor feature over it with drive
    'circuit', the netlist V1 (DC) -> R1 -> X1 (the conductor) -> ground, circuit probes of V(a) and I(X1); every
    outer face at the default (the line field of the circuit current)."""
    netlist = f'V1 in 0 DC {_CIRCUIT_SOURCE:g}\nR1 in a {_CIRCUIT_RESISTANCE:g}\nX1 a 0 wire_c'
    features = [FeatureSpec('wire_c', 'conductor', ['wire'], {'drive': 'circuit'}),
                FeatureSpec('supply', 'external_circuit', [], {'netlist': netlist}),
                FeatureSpec('v_wire', 'circuit_probe', [], {'quantity': 'V(a)'}),
                FeatureSpec('i_wire', 'circuit_probe', [], {'quantity': 'I(X1)'})]
    low, high = _CIRCUIT_HALF - _CIRCUIT_SIDE / 2, _CIRCUIT_HALF + _CIRCUIT_SIDE / 2
    return ModelSpec(
        title='Normal-conducting wire driven by a voltage source through a resistor (H formulation, external circuit)',
        domain=DomainSpec(size_x=2 * _CIRCUIT_HALF, size_y=2 * _CIRCUIT_HALF),
        geometry=[GeometrySpec('wire', 'rectangle', {'x0': low, 'y0': low, 'x1': high, 'y1': high})],
        materials=[MaterialSpec('metal', properties={'sigma_dc': _CIRCUIT_SIGMA}, selection=['wire'])],
        physics=[PhysicsSpec(_PHYSICS, H_TYPE_NAME, settings={'time_step': _CIRCUIT_STEP, 'thickness': 1.0},
                             features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='nonuniform', dx=_CIRCUIT_COARSE,
                         refinements=[RefinementSpec('wire', _CIRCUIT_FINE)])],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _CIRCUIT_STEP * _CIRCUIT_STEPS}),
        derived_values=[_value('I_wire', 'wire_c_current'), _value('V_wire', 'wire_c_voltage'),
                        _value('E_in', 'input_energy'), _value('E_loss', 'loss_energy'),
                        _value('balance_error', 'energy_balance_error')])


def _check_circuit_wire(results_by_name):
    """DC end state I = V / (R + R_wire), V_wire = R_wire I (the conductor scalars and the circuit's last samples);
    the field's input_energy against the circuit's backward-Euler sum dt_k V_k I_k; the field's energy balance."""
    import numpy as np
    results = results_by_name['run']
    derived = results.summary()['derived']
    wire_resistance = 1.0 / (_CIRCUIT_SIGMA * _CIRCUIT_SIDE ** 2)
    current = _CIRCUIT_SOURCE / (_CIRCUIT_RESISTANCE + wire_resistance)
    voltage = results.result(_PHYSICS, 'v_wire')
    circuit_current = results.result(_PHYSICS, 'i_wire')
    times = np.asarray(voltage['t'], dtype=np.float64)
    volts = np.asarray(voltage['values'], dtype=np.float64)
    amps = np.asarray(circuit_current['values'], dtype=np.float64)
    delivered = float(np.sum(np.diff(np.concatenate(([0.0], times))) * volts * amps))
    checks = SubChecks()
    checks.add_relative('dc_current', float(derived['I_wire']), current, _CIRCUIT_TOLERANCE)
    checks.add_relative('dc_voltage', float(derived['V_wire']), wire_resistance * current, _CIRCUIT_TOLERANCE)
    checks.add_relative('circuit_dc_current', float(amps[-1]), current, _CIRCUIT_TOLERANCE)
    checks.add_relative('circuit_dc_voltage', float(volts[-1]), wire_resistance * current, _CIRCUIT_TOLERANCE)
    checks.add_relative('input_energy_vs_circuit', float(derived['E_in']), delivered, _CIRCUIT_ENERGY_TOLERANCE)
    checks.add_error('energy_balance', abs(float(derived['balance_error'])) / abs(float(derived['E_loss'])),
                     _CIRCUIT_ENERGY_TOLERANCE)
    return checks.result(dc_current_expected_A=current, wire_resistance_ohm=wire_resistance)


# ---- magnetic_h_periodic_slab_step ----
# The magnetic_transient_3d_slab_step slab in 2D: x across the strip (two triangles wide, periodic), y through the
# thickness d (the window), H_x = H0 stepped on at t = 0+ on y_lo / y_hi by a constant external field
_PERIODIC_SLAB_CELLS = 3                                  # copies along x the totals count
# m: half the 3D cell: the probe's element (Delaunay triangles) has its centroid within ~h / 2 of the centre, ~4e-3 of
# mu0 H0 on the slowest mode at this size
_PERIODIC_SLAB_TRIANGLE = 0.5 * _SLAB_CELL
_PERIODIC_SLAB_WIDTH = 2 * _PERIODIC_SLAB_TRIANGLE        # m: strip width (two element columns)
_PERIODIC_SLAB_THICKNESS = _SLAB_RANGE[1] - _SLAB_RANGE[0]   # m: d
_PERIODIC_SLAB_PROBE, _PERIODIC_SLAB_LOSS = _SLAB_RUNS['linear'][1:]   # backward-Euler tolerances of the 3D case
_PERIODIC_SLAB_BALANCE = 1e-6                             # |energy_balance_error| / loss_energy (direct solves)


def _periodic_slab_spec():
    """A copper strip filling a window 2 x 32 triangle sizes, x_lo -> x_hi periodic (_PERIODIC_SLAB_CELLS cells), the y
    faces holding a constant external field B_x = mu0 H0 (1D diffusion through y), a B_x probe near the centre."""
    features = [FeatureSpec('cell_x', 'periodic_condition', ['x_hi'],
                            {'source_face': 'x_lo', 'periodicity': 'periodic', 'transform': 'translation',
                             'cells': _PERIODIC_SLAB_CELLS}),
                FeatureSpec('applied', 'external_field', ['all'], {'B_x': MU0 * _SLAB_FIELD, 'B_y': 0.0,
                                                                   'waveform': 'constant'}),
                FeatureSpec('centre_B', 'probe', ['centre_point'], {'component': 'B_x'})]
    size = (_PERIODIC_SLAB_WIDTH, _PERIODIC_SLAB_THICKNESS)
    return ModelSpec(
        title='Field step on a periodic copper strip (H formulation, periodic condition)',
        domain=DomainSpec(size_x=size[0], size_y=size[1]),
        geometry=[GeometrySpec('strip', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': size[0], 'y1': size[1]}),
                  GeometrySpec('centre_point', 'point', {'x': 0.37 * size[0], 'y': 0.493 * size[1]})],
        materials=[MaterialSpec('copper', properties={'sigma_dc': _SLAB_SIGMA}, selection=['strip'])],
        physics=[PhysicsSpec(_PHYSICS, H_TYPE_NAME, settings={'time_step': _SLAB_STEP, 'time_scheme': 'backward_euler',
                                                              'thickness': 1.0},
                             features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_PERIODIC_SLAB_TRIANGLE)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _SLAB_STEP * _SLAB_STEPS}),
        derived_values=[_value('P_loss', 'loss_power'), _value('E_loss', 'loss_energy'),
                        _value('balance_error', 'energy_balance_error')])


def _check_periodic_slab(results_by_name):
    """The probed B_x (t >= _SLAB_SKIP dt) against the slab series (max error / mu0 H0), the final loss_power against
    cells x width x the series loss per unit area (selftests_transient3d's loss over its x y section / that area), the
    energy balance."""
    import numpy as np
    results = results_by_name['run']
    derived = results.summary()['derived']
    probe = results.result(_PHYSICS, 'centre_B')
    times = np.asarray(probe['t'], dtype=np.float64)
    values = np.asarray(probe['values'], dtype=np.float64)
    kept = times >= _SLAB_SKIP * _SLAB_STEP * (1.0 - 1e-9)
    error = float(np.abs(values[kept] - _slab_centre_flux(times[kept])).max()) / (MU0 * _SLAB_FIELD)
    per_area = _slab_eddy_loss(_SLAB_STEP * _SLAB_STEPS) / (_SLAB_SIZE[0] * _SLAB_SIZE[1])   # W/m^2 of slab face
    expected = _PERIODIC_SLAB_CELLS * _PERIODIC_SLAB_WIDTH * 1.0 * per_area   # thickness 1 m
    checks = SubChecks()
    checks.add_error('centre_B', error, _PERIODIC_SLAB_PROBE, samples=int(kept.sum()))
    checks.add_relative('loss_power', float(derived['P_loss']), expected, _PERIODIC_SLAB_LOSS)
    checks.add_error('energy_balance', abs(float(derived['balance_error'])) / abs(float(derived['E_loss'])),
                     _PERIODIC_SLAB_BALANCE)
    return checks.result(loss_power_expected_W=expected)


# ---- magnetic_h_infinite_elements ----
# selftests_infinite's transient layout (magnetic_transient_infinite_elements) in the H formulation: the steps are long
# against mu0 mu sigma a^2, so the last step holds the open-space magnetostatic field of the object.
# |energy_balance_error| / input_energy: the step solve's round-off (measured 2.7e-6 planar, 1.3e-6 axisymmetric; the
# lift's rho_air J(g) terms make a right-hand side ~1e15 x the residual left)
_LAYER_BALANCE_TOLERANCE = 1e-5
_LAYER_RUNS = ('cylindrical', 'truncated', 'half')


def _layer_spec(run):
    """'cylindrical' / 'truncated': the planar cylinder in B0 x with the ring layer, or the field held on the window
    edge; 'half': the axisymmetric sphere in B0 z on z >= 0 (symmetry on y_lo, the spherical layer centred on it). B_x,
    B_y probes inside the object, the energy balance and input as derived values."""
    half = run == 'half'
    probes = _TRANSIENT_AXIAL_PROBES if half else _TRANSIENT_PROBES
    size = (_LAYER_HALF, _LAYER_HALF) if half else (2.0 * _LAYER_HALF, 2.0 * _LAYER_HALF)
    centre = (0.0, 0.0) if half else (_LAYER_HALF, _LAYER_HALF)
    field = {'B_x': 0.0, 'B_y': _LAYER_FIELD} if half else {'B_x': _LAYER_FIELD, 'B_y': 0.0}
    geometry = [_circle('core', centre, _LAYER_RADIUS), *_points(probes, centre)]
    features = [FeatureSpec('applied', 'external_field', ['all'], {**field, 'waveform': 'constant'}),
                *(FeatureSpec(f'probe_{name}_{component}', 'probe', [f'p_{name}'], {'component': component})
                  for name in probes for component in ('B_x', 'B_y'))]
    if run != 'truncated':
        geometry += _ring(centre)
        features.append(_layer_feature('spherical' if half else 'cylindrical', centre))
    if half:
        features.append(FeatureSpec('mirror', 'symmetry', ['y_lo']))
    settings = {'time_step': _TRANSIENT_STEP, 'time_scheme': 'backward_euler', 'thickness': 1.0}
    if half:
        settings['geometry'] = 'axisymmetric'
    return ModelSpec(
        title=f"Self-test: conducting permeable {'sphere' if half else 'cylinder'} in a stepped field, {run} window "
              '(H formulation)',
        domain=DomainSpec(size_x=size[0], size_y=size[1]), geometry=geometry,
        materials=[MaterialSpec('air', properties={'mu_dc': 1.0}, selection=['all']),
                   MaterialSpec('core', properties={'mu_dc': _PERMEABILITY, 'sigma_dc': _TRANSIENT_SIGMA},
                                selection=['core'])],
        physics=[PhysicsSpec(_PHYSICS, H_TYPE_NAME, settings=settings, features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_LAYER_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _TRANSIENT_STEPS * _TRANSIENT_STEP}),
        derived_values=[_value('balance_error', 'energy_balance_error'), _value('E_in', 'input_energy')])


def _layer_errors(results, probes, expected_of):
    """{probe_component: |B - B_exact| / B0} of the last probe samples."""
    errors = {}
    for name, offset in probes.items():
        for component, value in zip(('B_x', 'B_y'), expected_of(offset)):
            samples = results.result(_PHYSICS, f'probe_{name}_{component}')['values']
            errors[f'{name}_{component}'] = abs(float(samples[-1]) - value) / _LAYER_FIELD
    return errors


def _check_layer(results_by_name):
    """The DC-limit fields of the layer runs against the closed forms, the improvement over the truncated window, the
    energy balance of the layer runs (the lift work and the reduced field in the layer)."""
    errors = {'cylindrical': _layer_errors(results_by_name['cylindrical'], _TRANSIENT_PROBES, _cylinder_field),
              'half': _layer_errors(results_by_name['half'], _TRANSIENT_AXIAL_PROBES, _axial_offset)}
    truncated = _layer_errors(results_by_name['truncated'], _TRANSIENT_PROBES, _cylinder_field)
    checks = SubChecks()
    for run, run_errors in errors.items():
        for name, error in run_errors.items():
            checks.add_error(f'{run}_{name}', error, _TRANSIENT_TOLERANCE)
    worst_truncated = max(truncated.values())
    checks.add_error('cylindrical_vs_truncated', max(errors['cylindrical'].values()) / worst_truncated
                     if worst_truncated > 0.0 else math.inf, _IMPROVEMENT)
    balances = {}
    for run in ('cylindrical', 'half'):
        derived = results_by_name[run].summary()['derived']
        balances[run] = abs(float(derived['balance_error'])) / abs(float(derived['E_in']))
        checks.add_error(f'{run}_energy_balance', balances[run], _LAYER_BALANCE_TOLERANCE)
    return checks.result(truncated_errors=truncated, balances=balances)


# ---- magnetic_h_periodic_applied_field and magnetic_h_permeability_history (scripted) ----
# Structured right triangles (legs c) and steps long against the eddy time, so dB/dt is uniform and E_z = B' (x - x_c)
# linear across the conductor. The constant element E of the lowest-order edge solution is then exactly the mean of that
# E over the element (curl W is constant), its value at the centroid: a conductor N cells thick loses sigma B'^2 d^3 /
# 12 (1 - 2 / (3 N^2)) per unit area, with no discretisation error left
_DRIVE_CELL = 1e-3                                 # m: c
_DRIVE_SIGMA, _DRIVE_AIR_RESISTIVITY = 1e6, 1e-3   # S/m, Ohm m (air: 1000 x the conductor's resistivity)
_DRIVE_THICKNESS = 4                               # cells across the conductor (N)
_DRIVE_ROW = (8, 2)                                # cells of the periodic window: the plate and 2 air cells either side
_DRIVE_COPIES = 3                                  # cells of the row the totals count
_DRIVE_FLUX = 0.01                                 # T: rise per step of B_y; B0 of the permeability case
_DRIVE_STEPS = 3
_DRIVE_SLOW = 1e4                                  # step / (mu0 mu sigma width^2)
_DRIVE_TOLERANCE = 1e-5                            # relative: what the steps leave of the eddy field (<= 3e-7)
_DRIVE_BALANCE = 1e-6                              # |energy_balance_error| / input_energy (direct solves)
_SEAM_CELLS, _SEAMS = (9, 4), ((1, 5), (1, 6))     # window cells; left cells of two 2 x 2 cell bodies, per cut
_SEAM_SLOW = 100.0                                 # step / (mu0 sigma (2 c)^2)
_SEAM_TOLERANCE = 1e-3                             # relative: the air currents (rho_air 1 Ohm m: ~1e-5)
_TURN_CELLS = (4, 2)                               # cells of the half-turn sector (y_lo onto itself about its midpoint)
_TURN_MU, _TURN_FLUX = 5.0, (2e-3, -1e-3)          # relative mu of the block at the cut, T
_TURN_STEP, _TURN_STEPS = 1e-6, 2                  # s (mu0 sigma c^2 ~ 1.3 steps), backward-Euler steps
_TURN_TOLERANCE = 1e-6                             # relative: sector vs full, two direct solves
_HISTORY_MU = (2.0, 2.0, 3.0, 5.0)                 # mu_dc per step (linear runs)
_HISTORY_KNEE_MU, _HISTORY_POLARIZATION = 5.0, (0.02, 0.02, 0.015, 0.01)   # mu_dc, J_s [T] per step (saturable run)
_HISTORY_RUNS = (('backward_euler', False), ('bdf2', False), ('bdf2', True))   # (time_scheme, saturable)
_HISTORY_TOLERANCE = 5e-4                          # relative: the eddy field's own dB/dt, ~1 / _DRIVE_SLOW
# magnetic_h_permanent_magnets: one cell of a stack of layers, (mu_dc, B_r [T] along the layers, sigma_dc) per cell row:
# a magnet, iron, copper, air. No flux leaves the stack, so the flux through its cross-section is 0: H along the
# layers is uniform, sum_i w_i (B_i(H) + B_r,i) = 0 (exact on Whitney elements)
_MAGNET_STACK = ((1.05, 0.6, 0.0), (1.05, 0.6, 0.0), (4.0, 0.0, 0.0), (1.0, 0.0, _DRIVE_SIGMA),
                 (1.0, 0.0, _DRIVE_SIGMA), (1.0, 0.0, 0.0))
_MAGNET_IRON, _MAGNET_IRON_MU, _MAGNET_IRON_POLARIZATION = 2, 1000.0, 1.5   # row, mu_dc, J_s [T] of the saturable run
_MAGNET_SLOW = 100.0                               # step / (mu0 sigma height^2): eddy currents decay by >1e2 a step
_MAGNET_STEPS, _MAGNET_RAMP_STEPS, _MAGNET_RAMP_RUN = 3, 4, 8   # steps of the rest runs; of the ramp, of the ramped run
_MAGNET_TOLERANCE = 1e-6                           # relative: direct solves, what a ramp leaves of the eddy field
# magnetic_h_hysteresis_loop: ja_ms, ja_a, ja_k [A/m], ja_c, ja_alpha (feedback alpha Ms / (3 a) = 0.53); H = H_m sin
_LOOP_LAW = dict(ja_ms=1.6e6, ja_a=100.0, ja_k=100.0, ja_c=0.1, ja_alpha=1e-4)
_LOOP_FIELD = 1000.0                               # A/m: H_m, 10 a and 10 k: the loop closes from the first peak on
_LOOP_QUARTER, _LOOP_STEP = 3, 1e-4                # steps per quarter period, s
# Ohm m: B' ~ 1 T / _LOOP_STEP over the 2 mm window drives eddy fields B' L^2 / (8 rho) ~ 0.05 A/m, x dB / dH ~ 1e-2
# T m/A: ~1e-4 of max |B| (_DRIVE_AIR_RESISTIVITY would leave ~1e-2)
_LOOP_AIR_RESISTIVITY = 0.1
_LOOP_REFERENCE = 4000                             # midpoint increments of the reference per H_m
_LOOP_FLUX_TOLERANCE = 1e-3                        # relative to max |B|: the law's increments (0.05 a, second order)
_LOOP_ENERGY_TOLERANCE = 2e-3                      # relative to the loop area: the same, and what the loop leaves open
_LOOP_REPEAT_TOLERANCE = 1e-7                      # a step repeated from its saved state (the Newton tolerance)
_LOOP_TURN = (300, 5.0)                            # steps per turn, amplitude / a of the rotating field (laws alone)
_LOOP_TURN_TOLERANCE = 2e-2                        # H of the B-driven law: its Euler sub-increments, chords of the turn


def _scripted_run(mesh, properties, condition, flux, waveform, step, steps, changes=None, conductors=(), pmc=(),
                  insulated=(), air_resistivity=_DRIVE_AIR_RESISTIVITY, model_check=None, **settings):
    """MagneticHTransientFEMPhysics on a TriangleMesh after `steps` steps: element arrays `properties`, a
    PeriodicCondition or None, an external field (flux None: none); changes(index): material arrays written before step
    `index`; conductors: element masks of conductor features with current 0; pmc, insulated: outer faces; model_check:
    the domain's core.model_check.ModelCheck."""
    from ...fem.diffusion import window_face_edges
    from ...fem.domain import TriangleDomain
    from .h_formulation import MagneticHTransientFEMPhysics
    from .selftests_periodic_symmetry import _assign
    domain = TriangleDomain(mesh, backend='cpu')
    domain.model_check = model_check
    physics = MagneticHTransientFEMPhysics(domain, step, air_resistivity=air_resistivity, **settings)
    _assign(domain, properties)
    if condition is not None:
        physics.add_periodic_condition(condition)
    for index, mask in enumerate(conductors):
        physics.add_conductor(f'body_{index}', mask, 0.0)
    for face in pmc:
        physics.set_perfect_magnetic_conductor(window_face_edges(mesh, face))
    for face in insulated:
        physics.set_insulation(window_face_edges(mesh, face))
    if flux is not None:
        physics.add_external_field('applied', *flux, waveform=waveform)
    physics.finalize()
    for index in range(steps):
        if changes is not None:
            arrays = changes(index)
            for name, values in arrays.items():
                domain.materials.assign(name, None, values)
            physics.materials_changed(frozenset(arrays))
        physics.step(index * step, step)
    return physics


def _cell(mesh, copies, axis='x'):
    from .periodic import periodic_condition
    return periodic_condition(f'cell_{axis}', [f'{axis}_hi'], {
        'source_face': f'{axis}_lo', 'periodicity': 'periodic', 'transform': 'translation', 'cells': copies},
        mesh.window)


def _seam_losses() -> list:
    """loss_energy of one array of isolated square bodies (each a conductor feature with current 0) in a B_y stepped on
    along the x cut, the periodic cell cut once in either of its two unequal gaps (_SEAMS)."""
    import numpy as np
    from .selftests_periodic_symmetry import _grid, _triangle_mesh
    nx, ny = _SEAM_CELLS
    mesh = _triangle_mesh(*_grid(0.0, 0.0, nx * _DRIVE_CELL, ny * _DRIVE_CELL, nx, ny))
    x, y = mesh.centroids().T / _DRIVE_CELL
    step = _SEAM_SLOW * MU0 * _DRIVE_SIGMA * (2 * _DRIVE_CELL) ** 2
    losses = []
    for starts in _SEAMS:
        bodies = [(x > start) & (x < start + 2) & (y > 1) & (y < 3) for start in starts]
        sigma = np.where(bodies[0] | bodies[1], _DRIVE_SIGMA, 0.0).astype(np.float32)
        physics = _scripted_run(mesh, _uniform_properties(np.ones(mesh.n_elements, dtype=np.float32), sigma),
                                _cell(mesh, 1), (0.0, _DRIVE_FLUX), 'constant', step, 1, conductors=bodies,
                                air_resistivity=1.0)
        losses.append(physics.scalars()['loss_energy'])
    return losses


def _uniform_properties(mu, sigma):
    return {'mu_dc_xx': mu, 'mu_dc_yy': mu, 'sigma_dc_xx': sigma, 'sigma_dc_yy': sigma}


def _half_turn_pair():
    """(sector, full model): the sector [0, 4 c] x [0, 2 c], half-turn antiperiodic about (2 c, 0) on y_lo, with a
    conducting permeable block against the cut, and its two copies (copy 0 first), under the constant _TURN_FLUX."""
    import numpy as np
    from ...fem.periodic_constraints import SymmetryMap
    from .periodic import periodic_condition
    from .selftests_periodic_symmetry import _grid, _merged, _tiled, _triangle_mesh
    nx, ny = _TURN_CELLS
    size, centre = _DRIVE_CELL, 0.5 * nx * _DRIVE_CELL
    points, triangles = _grid(0.0, 0.0, nx * size, ny * size, nx, ny)
    sector_mesh = _triangle_mesh(points, triangles)
    maps, signs = [None, SymmetryMap('rotation', angle=math.pi, centre=(centre, 0.0))], [1.0, -1.0]
    full_mesh = _triangle_mesh(*_merged(points, triangles, maps, size))
    x, y = sector_mesh.centroids().T
    block = (x > centre) & (x < centre + size) & (y < size)
    properties = {name: values.astype(np.float32) for name, values in _uniform_properties(
        np.where(block, _TURN_MU, 1.0), np.where(block, _DRIVE_SIGMA, 0.0)).items()}
    condition = periodic_condition('turn', ['y_lo'], {'source_face': 'y_lo', 'periodicity': 'antiperiodic',
                                                      'transform': 'rotation', 'sector_angle': 180.0,
                                                      'centre_x': centre, 'centre_y': 0.0}, sector_mesh.window)
    sector = _scripted_run(sector_mesh, properties, condition, _TURN_FLUX, 'constant', _TURN_STEP, _TURN_STEPS)
    full = _scripted_run(full_mesh, _tiled(properties, maps, signs), None, _TURN_FLUX, 'constant', _TURN_STEP,
                         _TURN_STEPS)
    return sector, full, maps, signs


def _check_periodic_drive(_):
    """A row of conducting plates in a field B_y rising by _DRIVE_FLUX per step, x periodic: loss, magnetic energy (B_y
    everywhere the applied value) and energy balance per scheme; the refusals and their overridden runs (the mean B_y
    of a cell driven across the cut is the applied one however the conductors lie); the loss of two isolated bodies
    per cell for two cuts of the array; the half-turn sector vs its full model."""
    import numpy as np
    from .selftests_periodic_symmetry import _error, _flux_error, _grid, _overridable, _triangle_mesh
    from .waveforms import Waveform
    nx, ny = _DRIVE_ROW
    width, height = nx * _DRIVE_CELL, ny * _DRIVE_CELL
    mesh = _triangle_mesh(*_grid(0.0, 0.0, width, height, nx, ny))
    distance = np.abs(mesh.centroids()[:, 0] - 0.5 * width)
    thickness = _DRIVE_THICKNESS * _DRIVE_CELL
    plate = distance < 0.5 * thickness
    step = _DRIVE_SLOW * MU0 * _DRIVE_SIGMA * width ** 2
    ramp = Waveform('expression', function=lambda time: time / step, text='t / step')
    rate = _DRIVE_FLUX / step                                                                    # T/s
    resistivity = np.where(plate, 1.0 / _DRIVE_SIGMA, _DRIVE_AIR_RESISTIVITY)
    loss = _DRIVE_COPIES * float(np.sum(mesh.areas() * (rate * distance) ** 2 / resistivity))    # W per metre
    energy = _DRIVE_COPIES * 0.5 * (_DRIVE_STEPS * _DRIVE_FLUX) ** 2 / MU0 * width * height      # J per metre
    checks = SubChecks()

    def run(conducting, axis='x', **faces):
        properties = _uniform_properties(np.ones(mesh.n_elements, dtype=np.float32),
                                         np.where(conducting, _DRIVE_SIGMA, 0.0).astype(np.float32))
        return lambda check=None, scheme='backward_euler': _scripted_run(
            mesh, properties, _cell(mesh, _DRIVE_COPIES, axis) if axis else None, (0.0, _DRIVE_FLUX), ramp, step,
            _DRIVE_STEPS, model_check=check, time_scheme=scheme, **faces)

    for scheme in ('backward_euler', 'bdf2'):
        scalars = run(plate)(scheme=scheme).scalars()
        checks.add_relative(f'{scheme}_loss_power', scalars['loss_power'], loss, _DRIVE_TOLERANCE)
        checks.add_relative(f'{scheme}_magnetic_energy', scalars['magnetic_energy'], energy, _DRIVE_TOLERANCE)
        checks.add_error(f'{scheme}_energy_balance', abs(scalars['energy_balance_error']) / energy, _DRIVE_BALANCE)
    driven = {name: _overridable(checks, name, run(conducting), fragment) for name, conducting, fragment in (
        ('conductor_across_the_cut', np.ones_like(plate), 'crosses the cut'),
        ('two_bodies', plate & (distance > 0.25 * thickness), 'separate conducting bodies'))}
    for name, physics in driven.items():
        mean = float(np.average(np.asarray(physics._element_values['B_y'], dtype=np.float64), weights=mesh.areas()))
        checks.add_relative(f'{name}_mean_B_y', mean, _DRIVE_STEPS * _DRIVE_FLUX, _DRIVE_TOLERANCE)
    _overridable(checks, 'one_sided_pmc', run(plate, 'y', pmc=['x_lo']), 'net current through the cell')
    _overridable(checks, 'field_without_effect', run(plate, None, insulated=['x_lo', 'x_hi']), 'no effect')
    checks.add_relative('loss_independent_of_the_seam', *_seam_losses(), _SEAM_TOLERANCE)
    sector, full, maps, signs = _half_turn_pair()
    flux = [np.stack([physics._element_values['B_x'], physics._element_values['B_y']], axis=1)
            for physics in (sector, full)]
    current = [physics._element_values['J_z'] for physics in (sector, full)]
    checks.add('turn_sector_factor', sector.window_mirror_factor == 2.0, sector.window_mirror_factor)
    checks.add_error('turn_B_elements', _flux_error(*flux, maps, signs), _TURN_TOLERANCE)
    checks.add_error('turn_J_elements', _error(current[1], np.concatenate([sign * current[0] for sign in signs])),
                     _TURN_TOLERANCE)
    sector_scalars, full_scalars = sector.scalars(), full.scalars()
    for name in ('magnetic_energy', 'loss_energy', 'input_energy'):
        checks.add_relative(f'turn_{name}', sector_scalars[name], full_scalars[name], _TURN_TOLERANCE)
    return checks.result(loss_power_expected_W=loss, turn_loss_energy_J=full_scalars['loss_energy'])


def _check_permeability_history(_):
    """A conducting slab between faces holding H0 whose permeability changes before each step: the last step's loss
    against B' = its BDF difference of B(H0) at the changed curves."""
    import numpy as np
    from .selftests_h_formulation3d import saturated_stored_energy
    from .selftests_periodic_symmetry import _grid, _triangle_mesh
    height = _DRIVE_THICKNESS * _DRIVE_CELL
    mesh = _triangle_mesh(*_grid(0.0, 0.0, 2 * _DRIVE_CELL, height, 2, _DRIVE_THICKNESS))
    ones = np.ones(mesh.n_elements, dtype=np.float32)
    step = _DRIVE_SLOW * MU0 * max(_HISTORY_MU) * _DRIVE_SIGMA * height ** 2
    field = _DRIVE_FLUX / MU0                                                                    # A/m: H0
    discrete = 1.0 - 2.0 / (3.0 * _DRIVE_THICKNESS ** 2)
    checks = SubChecks()
    for scheme, saturable in _HISTORY_RUNS:
        if saturable:
            flux = [saturated_stored_energy(field, _HISTORY_KNEE_MU, value)[0] for value in _HISTORY_POLARIZATION]
            properties = {**_uniform_properties(_HISTORY_KNEE_MU * ones, _DRIVE_SIGMA * ones),
                          'saturation_polarization': _HISTORY_POLARIZATION[0] * ones}

            def changes(index):
                return {'saturation_polarization': _HISTORY_POLARIZATION[index] * ones}
        else:
            flux = [value * _DRIVE_FLUX for value in _HISTORY_MU]
            properties = _uniform_properties(_HISTORY_MU[0] * ones, _DRIVE_SIGMA * ones)

            def changes(index):
                return {'mu_dc_xx': _HISTORY_MU[index] * ones, 'mu_dc_yy': _HISTORY_MU[index] * ones}
        physics = _scripted_run(mesh, properties, _cell(mesh, 1), (_DRIVE_FLUX, 0.0), 'constant', step, len(flux),
                                changes, time_scheme=scheme, nonlinear_tolerance=1e-10)
        rate = (1.5 * flux[-1] - 2.0 * flux[-2] + 0.5 * flux[-3] if scheme == 'bdf2' else flux[-1] - flux[-2]) / step
        expected = _DRIVE_SIGMA * rate ** 2 * height ** 3 / 12.0 * discrete * 2 * _DRIVE_CELL     # W per metre
        scalars = physics.scalars()
        name = f"{scheme}_{'saturable' if saturable else 'linear'}"
        checks.add_relative(f'{name}_loss_power', scalars['loss_power'], expected, _HISTORY_TOLERANCE)
        checks.add_error(f'{name}_energy_balance',
                         abs(scalars['energy_balance_error']) / abs(scalars['input_energy']), _DRIVE_BALANCE)
    return checks.result()


def _magnet_stack(axisymmetric=False, saturable=False) -> tuple:
    """(mesh, material arrays, H along the layers [A/m], magnetic energy [J]) of _MAGNET_STACK, two cells long: planar
    the rows along y (H along x, per metre), axisymmetric along r (H along z, whole rings); saturable: its iron row
    with the J_s curve, H by root finding."""
    import numpy as np
    from .selftests_h_formulation3d import saturated_stored_energy
    from .selftests_periodic_symmetry import _grid, _triangle_mesh
    rows = len(_MAGNET_STACK)
    counts = (rows, 2) if axisymmetric else (2, rows)
    mesh = _triangle_mesh(*_grid(0.0, 0.0, *(count * _DRIVE_CELL for count in counts), *counts))
    centres = mesh.centroids()
    row = np.floor(centres[:, 0 if axisymmetric else 1] / _DRIVE_CELL).astype(np.int64)
    mu, remanence, sigma = np.array(_MAGNET_STACK, dtype=np.float32)[row].T
    iron = (row == _MAGNET_IRON) & saturable
    mu = np.where(iron, np.float32(_MAGNET_IRON_MU), mu)
    properties = {**_uniform_properties(mu, sigma), f"remanence_{'y' if axisymmetric else 'x'}": remanence}
    if saturable:
        properties['saturation_polarization'] = np.where(iron, _MAGNET_IRON_POLARIZATION, 0.0).astype(np.float32)
    weights = mesh.areas() * (2.0 * math.pi * centres[:, 0] if axisymmetric else 1.0)
    reluctant = MU0 * float(weights[~iron] @ mu[~iron].astype(np.float64))
    source, core = float(weights @ remanence.astype(np.float64)), float(weights[iron].sum())
    field = -source / reluctant
    energy = 0.5 * reluctant * field ** 2
    if saturable:
        from scipy.optimize import brentq

        def curve(strength):
            return saturated_stored_energy(strength, _MAGNET_IRON_MU, _MAGNET_IRON_POLARIZATION)

        strength = brentq(lambda value: reluctant * value + core * curve(value)[0] - source, 0.0, -field, xtol=1e-9,
                          rtol=1e-14)
        field, energy = -strength, 0.5 * reluctant * strength ** 2 + core * curve(strength)[1]
    return mesh, properties, field, energy


def _check_magnets(_):
    """The rest state of _MAGNET_STACK after a few steps from the magnetized start (planar between perfect magnetic
    conductors, x periodic, axisymmetric, with saturating iron): H, B in the linear layers, the energies, no loss; the
    ramped remanence beside copper: the same end state, a loss, the energy balance; a saturating magnet refused."""
    import numpy as np
    from .selftests_periodic_symmetry import _raises
    checks = SubChecks()
    step = _MAGNET_SLOW * MU0 * _DRIVE_SIGMA * (len(_MAGNET_STACK) * _DRIVE_CELL) ** 2
    ends = dict(pmc=('x_lo', 'x_hi'), insulated=('y_lo', 'y_hi'))
    ring = dict(pmc=('y_lo', 'y_hi'), insulated=('x_hi',), axisymmetric=True)
    ramp = dict(magnet_start='ramped', magnet_ramp_time=_MAGNET_RAMP_STEPS * step)
    fields = {}
    for name, stack, periodic, options in (
            ('planar', {}, False, dict(ends, time_scheme='bdf2')),
            ('periodic', {}, True, dict(insulated=ends['insulated'])),
            ('axisymmetric', dict(axisymmetric=True), False, ring),
            ('saturable', dict(saturable=True), False, dict(ends, nonlinear_tolerance=1e-9)),
            ('ramped', {}, False, dict(ends, **ramp))):
        mesh, properties, field, energy = _magnet_stack(**stack)
        physics = _scripted_run(mesh, properties, _cell(mesh, 1) if periodic else None, None, None, step,
                                _MAGNET_RAMP_RUN if name == 'ramped' else _MAGNET_STEPS, **options)
        axis = 'y' if name == 'axisymmetric' else 'x'
        linear = properties.get('saturation_polarization', np.zeros(mesh.n_elements)) == 0.0
        flux = (MU0 * properties[f'mu_dc_{axis}{axis}'].astype(np.float64) * field
                + properties[f'remanence_{axis}'])[linear]
        fields[name] = field
        checks.add_error(f'{name}_H', float(np.abs(physics._element_values[f'H_{axis}'] - field).max()) / abs(field),
                         _MAGNET_TOLERANCE)
        checks.add_error(f'{name}_B', float(np.abs(physics._element_values[f'B_{axis}'][linear] - flux).max())
                         / float(np.abs(flux).max()), _MAGNET_TOLERANCE)
        scalars = physics.scalars()
        checks.add_relative(f'{name}_magnetic_energy', scalars['magnetic_energy'], energy, _MAGNET_TOLERANCE)
        checks.add_error(f'{name}_energy_balance', abs(scalars['energy_balance_error']) / energy, _DRIVE_BALANCE)
        if name == 'ramped':
            checks.add('ramped_loss', scalars['loss_energy'] > 1e-5 * energy, scalars['loss_energy'] / energy)
        else:   # the stored energy of the start is the only input
            checks.add_relative(f'{name}_input_energy', scalars['input_energy'], energy, _MAGNET_TOLERANCE)
            checks.add_error(f'{name}_loss', abs(scalars['loss_energy']) / energy, _MAGNET_TOLERANCE)
    mesh, properties, *_ = _magnet_stack()
    properties['saturation_polarization'] = np.ones(mesh.n_elements, dtype=np.float32)
    _raises(checks, 'saturating_magnet_refused',
            lambda: _scripted_run(mesh, properties, None, None, None, step, 0, **ends), 'is linear here')
    return checks.result(field_A_per_m=fields)


def _loop_reference(fields) -> tuple:
    """(B [T], int H dB [J/m^3]) at the `fields` H [A/m] visited in turn from the demagnetised state: the scalar
    Jiles-Atherton law dM / dH = X / (1 - alpha X) by fine explicit midpoint increments (no code of the solver)."""
    ms, a, k, c, alpha = _LOOP_LAW.values()

    def slopes(field, magnetisation, irreversible, sign):
        x = (field + alpha * magnetisation) / a
        if abs(x) < 1e-3:
            value, slope = x / 3.0, 1.0 / 3.0
        else:
            value, slope = 1.0 / math.tanh(x) - 1.0 / x, 1.0 / x ** 2 - 1.0 / math.sinh(x) ** 2
        pinned = max((ms * value - irreversible) * sign, 0.0) / k          # dMirr / dHe
        mixed = (1.0 - c) * pinned + c * ms * slope / a
        gain = 1.0 / (1.0 - alpha * mixed)                                 # dHe / dH
        return mixed * gain, pinned * gain

    field = magnetisation = irreversible = work = 0.0
    fluxes, works = [], []
    for target in fields:
        count = max(int(math.ceil(abs(target - field) / _LOOP_FIELD * _LOOP_REFERENCE)), 1)
        step = (target - field) / count
        sign = 1.0 if step >= 0.0 else -1.0
        for _ in range(count):
            slope, pinned = slopes(field, magnetisation, irreversible, sign)
            slope, pinned = slopes(field + 0.5 * step, magnetisation + 0.5 * step * slope,
                                   irreversible + 0.5 * step * pinned, sign)
            work += MU0 * (field + 0.5 * step) * step * (1.0 + slope)
            field, magnetisation = field + step, magnetisation + step * slope
            irreversible += step * pinned
        field = target
        fluxes.append(MU0 * (field + magnetisation))
        works.append(work)
    return fluxes, works


def _turning_field_error() -> tuple:
    """(max |H - H_inverse| / amplitude, smallest loss density of a step / the largest) of the vector law alone: a ramp
    along x and one turn of H driven through h_hysteresis, its B fed to the B-driven vector_hysteresis."""
    import numpy as np
    from .h_hysteresis import DirectJilesAtherton
    from .vector_hysteresis import VectorJilesAtherton
    parameters = [np.array([value]) for value in _LOOP_LAW.values()]
    direct = DirectJilesAtherton(*parameters, 2, 'direct')
    inverse = VectorJilesAtherton(*parameters, 'inverse')
    count, ratio = _LOOP_TURN
    amplitude = ratio * _LOOP_LAW['ja_a']
    ramp = [(value, 0.0) for value in np.linspace(0.0, 1.0, count // 6 + 1)[1:]]
    turn = [(math.cos(angle), math.sin(angle)) for angle in np.linspace(0.0, 2.0 * math.pi, count + 1)[1:]]
    error, losses = 0.0, []
    for point in ramp + turn:
        field = amplitude * np.array([point])
        trial = direct.evaluate(field)
        losses.append(float(direct.dissipated(trial)[0]))
        direct.accept(trial.state)
        inverted, _, state = inverse.evaluate(MU0 * (field + trial.magnetisation), tangent=False)
        inverse.accept(state)
        error = max(error, float(np.abs(inverted - field).max()) / amplitude)
    return error, min(losses) / max(losses)


def _check_hysteresis_loop(_):
    """H held on every face of a hysteretic window, H_m sin from rest over a quarter and a whole period: B after every
    step, the stored energy plus the hysteresis loss = int H dB, the loop area, the balance; a step repeated after
    restore_solution; the vector law in a rotating field against the B-driven one."""
    import numpy as np
    from .selftests_periodic_symmetry import _grid, _raises, _triangle_mesh
    from .waveforms import Waveform
    mesh = _triangle_mesh(*_grid(0.0, 0.0, 2 * _DRIVE_CELL, 2 * _DRIVE_CELL, 2, 2))
    ones = np.ones(mesh.n_elements, dtype=np.float32)
    properties = {**_uniform_properties(ones, 0.0 * ones), **{name: value * ones for name, value in _LOOP_LAW.items()}}
    period = 4 * _LOOP_QUARTER * _LOOP_STEP
    drive = Waveform('expression', function=lambda time: math.sin(2.0 * math.pi * time / period),
                     text='sin(2 pi t / period)')
    steps = 5 * _LOOP_QUARTER
    fluxes, works = _loop_reference([_LOOP_FIELD * math.sin(0.5 * math.pi * index / _LOOP_QUARTER)
                                     for index in range(1, steps + 1)])
    largest = max(abs(value) for value in fluxes)
    area = works[-1] - works[_LOOP_QUARTER - 1]
    side = 2 * _DRIVE_CELL
    checks = SubChecks()
    for name, direction, volume, options in (
            ('planar_vector', (0.8, 0.6), side * side, dict(hysteresis_model='vector')),
            ('axisymmetric_component', (0.0, 1.0), math.pi * side ** 3, dict(axisymmetric=True))):
        flux = tuple(MU0 * _LOOP_FIELD * part for part in direction)
        physics = _scripted_run(mesh, properties, None, flux, drive, _LOOP_STEP, 0, nonlinear_tolerance=1e-9,
                                air_resistivity=_LOOP_AIR_RESISTIVITY, **options)
        error, first = 0.0, 0.0
        for index in range(steps):
            if index == steps - 1:   # the last step twice: the rejected / restored attempt leaves no trace
                saved = physics.solution_state()
                physics.step(index * _LOOP_STEP, _LOOP_STEP)
                once = [physics._element_values[part].copy() for part in ('B_x', 'B_y')]
                physics.restore_solution(saved)
            physics.step(index * _LOOP_STEP, _LOOP_STEP)
            values = np.stack([physics._element_values[part] for part in ('B_x', 'B_y')])
            error = max(error, float(np.abs(values - fluxes[index] * np.array(direction)[:, None]).max()) / largest)
            if index == _LOOP_QUARTER - 1:
                first = physics.scalars()['hysteresis_energy']
        scalars = physics.scalars()
        checks.add_error(f'{name}_B', error, _LOOP_FLUX_TOLERANCE)
        checks.add_error(f'{name}_int_H_dB', abs(scalars['magnetic_energy'] + scalars['hysteresis_energy']
                                                 - works[-1] * volume) / (area * volume), _LOOP_ENERGY_TOLERANCE)
        checks.add_relative(f'{name}_loop_area', scalars['hysteresis_energy'] - first, area * volume,
                            _LOOP_ENERGY_TOLERANCE)
        checks.add_error(f'{name}_energy_balance', abs(scalars['energy_balance_error']) / (area * volume),
                         _DRIVE_BALANCE)
        checks.add_error(f'{name}_repeated_step', float(np.abs(values - np.stack(once)).max()) / largest,
                         _LOOP_REPEAT_TOLERANCE)
    error, smallest = _turning_field_error()
    checks.add_error('rotating_field_against_the_B_driven_law', error, _LOOP_TURN_TOLERANCE)
    checks.add_bound('rotating_field_loss_per_step', smallest, -1e-3, at_least=True)
    for name, extra, fragment in (
            ('curve_beside_hysteresis', {'saturation_polarization': ones}, 'saturates itself'),
            ('folded_anhysteretic_curve', {'ja_alpha': 2e-4 * ones}, 'folds back')):
        _raises(checks, name, lambda: _scripted_run(mesh, {**properties, **extra}, None, flux, drive, _LOOP_STEP, 0),
                fragment)
    return checks.result(loop_area_J_per_m3=area)


H_FORMULATION_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_h_norris_round_wire',
        label='Magnetic fields, H formulation: transport AC loss of a superconducting round wire (Norris)',
        description=(f'magnetic_fields_h_transient: a round wire of radius {_RADIUS * 1e3:g} mm centred in a '
                     f'{2 * _HALF * 1e3:g} mm square ({_FINE * 1e6:g} um triangles in it, {_COARSE * 1e3:g} mm '
                     f'outside, air_resistivity 1 Ohm m), superconductor (J_c {_CRITICAL:g} A/m^2, n {_INDEX:g}, '
                     f'E_c {_CRITICAL_FIELD:g} V/m: I_c = {_CRITICAL_CURRENT:.4g} A) and conductor features over it, '
                     f'I = {_FRACTION:g} I_c sin(2 pi {_FREQUENCY:g} t), {_PERIODS} periods of {_STEPS} '
                     "backward-Euler steps. The second period's tape_cycle_loss [J/m] against an independent 1D "
                     f'power-law solution of the wire ({_REFERENCE_CELLS} radial cells, adaptive steps; tolerance '
                     f"{_TOLERANCE:g}: the triangles and the steps) and Norris's mu0 I_c^2 / pi ((1 - F) ln(1 - F) + "
                     f'(2 - F) F / 2) (tolerance {_NORRIS_TOLERANCE:g}: a bracket; the power law with the surface E '
                     'above E_c carries J above J_c, so its loss lies above the critical state\'s), '
                     '|energy_balance_error| / loss_energy <= '
                     f'{_BALANCE_TOLERANCE:g}.'),
        specs=lambda: {'run': _wire_spec()}, check=_check_wire, heavy=True),
    SelfTestCase(
        name='magnetic_h_bean_cylinder_axial',
        label='Magnetic fields, H formulation: magnetisation AC loss of a superconducting cylinder in an axial field '
              '(axisymmetric, Bean)',
        description=(f'magnetic_fields_h_transient, geometry axisymmetric: a cylinder of radius {_ROD_RADIUS * 1e3:g} '
                     f'mm filling the window (x = r from the axis, {_ROD_CELL * 1e6:g} um triangles, two rows high '
                     'above a symmetry plane on y_lo, so the unfolded model is twice as high), superconductor '
                     f'(J_c {_CRITICAL:g} A/m^2, n {_INDEX:g}, E_c {_CRITICAL_FIELD:g} V/m: H_p = J_c R = '
                     f'{_CRITICAL * _ROD_RADIUS:g} A/m), an axial external_field mu0 H_m sin(2 pi '
                     f'{_ROD_FREQUENCY:g} t) with H_m = {_ROD_FIELD_FRACTION:g} H_p held on x_hi (y_hi holds H_r = 0: '
                     f'the infinite cylinder), {_ROD_PERIODS} periods of {_ROD_STEPS} backward-Euler steps. The second '
                     "period's rod_sc_cycle_loss [J] (counting the image) against an independent 1D power-law solution "
                     f'in r ({_REFERENCE_CELLS} radial cells, adaptive steps, x the unfolded height; tolerance '
                     f"{_ROD_TOLERANCE:g}: the triangles and the steps); Bean's (4 pi / 3) mu0 H_m^3 (R - H_m / 2 J_c) "
                     '/ J_c per length is only reported (below E_c the current creeps under J_c and the loss lies '
                     f'above it); |energy_balance_error| / loss_energy <= {_BALANCE_TOLERANCE:g}.'),
        specs=lambda: {'run': _rod_spec()}, check=_check_rod, heavy=True),
    SelfTestCase(
        name='magnetic_h_superconductor_winding',
        label='Magnetic fields, H formulation: turns of a homogenised tape winding at J_c(B, angle) with current '
              'sharing',
        description=(f'Two blocks of two turns ({_TAPE[2]} tapes of {_TAPE[0] * 1e3:g} mm x {_TAPE[1] * 1e6:g} um per '
                     f'turn, J_c {_TAPE_CRITICAL:g} A/m^2, n {_TAPE_INDEX:g}, elliptic Kim fields {_TAPE_KIM[0]:g} / '
                     f'{_TAPE_KIM[1]:g} T, exponent {_TAPE_KIM[2]:g}, normal_resistivity {_TAPE_NORMAL:g} Ohm m; '
                     f'critical_current_factor {_TAPE_WEAK:g} in the second block) in {_TAPE_FIELD:g} T at '
                     f'{_TAPE_ANGLE:g} deg with a constant {_TAPE_LOAD:g} I_c(B) per turn, {_TAPE_STEPS} steps of '
                     f'{_TAPE_STEP:g} s. Per turn the closed form I = factor I_c(B) (E / E_c)^(1/n) + S E / rho_n at '
                     f'the E of its voltage (relative {_TAPE_TOLERANCE:g}: screening currents left, self field); the '
                     'winding voltage is the sum of the turns.'),
        specs=lambda: {'run': _tape_winding_spec()}, check=_check_tape_winding),
    SelfTestCase(
        name='magnetic_h_saturable_uniform_field',
        label='Magnetic fields, H formulation: a saturating material in a uniform applied field (planar table, '
              'axisymmetric J_s curve)',
        description=('magnetic_fields_h_transient, two runs on uniform triangles, no conductor (air_resistivity '
                     f'only), a constant external_field held on every face, {_SAT_STEPS} backward-Euler steps of '
                     f"{_SAT_STEP:g} s, Newton tolerance 1e-9. 'planar': a {_SAT_SQUARE * 1e3:g} mm square "
                     f'({_SAT_CELL * 1e3:g} mm triangles) filled with a bh_curve material {list(_SAT_TABLE)}, H0 = '
                     f"{_SAT_FIELD} A/m (within a segment). 'axisymmetric': a cylinder r <= {_SAT_RADIUS * 1e3:g} mm, "
                     f'z in [0, {_SAT_HEIGHT * 1e3:g}] mm ({_SAT_AXIAL_CELL * 1e3:g} mm triangles, x_lo the axis) of '
                     f'mu_dc {_SAT_PERMEABILITY:g}, saturation_polarization {_SAT_POLARIZATION:g} T in an axial H0 = '
                     f'{_SAT_AXIAL:g} A/m (the knee). Each relaxes to the uniform B(H0): magnetic_energy = (H0 B(H0) '
                     f'- W(H0)) V, W the co-energy int_0^H0 B dH (relative {_SAT_TOLERANCE:g}: the saturable point '
                     'quadrature, planar and r-weighted, and the stored energy int H dB), the probed B_y = B(H0) '
                     f'H0_y / |H0| (relative {_SAT_FLUX_TOLERANCE:g}: float32), |energy_balance_error| / input_energy '
                     f'<= {_SAT_BALANCE_TOLERANCE:g}.'),
        specs=lambda: {'planar': _saturable_spec(False), 'axisymmetric': _saturable_spec(True)},
        check=_check_saturable),
    SelfTestCase(
        name='magnetic_h_circuit_wire_dc',
        label='Magnetic fields, H formulation: a wire driven by a voltage source through a resistor (external circuit)',
        description=(f'magnetic_fields_h_transient with an external_circuit: a square wire of side '
                     f'{_CIRCUIT_SIDE * 1e3:g} mm (sigma_dc {_CIRCUIT_SIGMA:g} S/m: R_wire = 1 / (sigma side^2) = '
                     f'{1.0 / (_CIRCUIT_SIGMA * _CIRCUIT_SIDE ** 2):g} Ohm per metre) centred in a '
                     f'{2 * _CIRCUIT_HALF * 1e3:g} mm square, a conductor feature over it with drive circuit, netlist '
                     f'V1 (DC {_CIRCUIT_SOURCE:g} V) - R1 ({_CIRCUIT_RESISTANCE:g} Ohm) - X1 (the wire) - ground, '
                     f'{_CIRCUIT_STEPS} backward-Euler steps of {_CIRCUIT_STEP:g} s (the internal inductance and the '
                     'wire diffusion time are ~0.3 us: the transient has decayed). DC end state I = V / (R + R_wire) '
                     'and V_wire = R_wire I, from the conductor scalars and the last circuit_probe samples (relative '
                     f'{_CIRCUIT_TOLERANCE:g}); the field input_energy against the backward-Euler sum dt V(a) I(X1) of '
                     'the circuit series (the port voltage is the field reaction; relative '
                     f'{_CIRCUIT_ENERGY_TOLERANCE:g}); |energy_balance_error| / loss_energy <= '
                     f'{_CIRCUIT_ENERGY_TOLERANCE:g}.'),
        specs=lambda: {'run': _circuit_wire_spec()}, check=_check_circuit_wire),
    SelfTestCase(
        name='magnetic_h_periodic_slab_step',
        label='Magnetic fields, H formulation: field step on a periodic copper strip (periodic condition)',
        description=(f'magnetic_fields_h_transient: the slab of magnetic_transient_3d_slab_step in 2D, a copper strip '
                     f'(sigma_dc {_SLAB_SIGMA:g} S/m) filling a {_PERIODIC_SLAB_WIDTH * 1e3:g} x '
                     f'{_PERIODIC_SLAB_THICKNESS * 1e3:g} mm window of {_PERIODIC_SLAB_TRIANGLE * 1e3:g} mm uniform '
                     'triangles, a '
                     f'periodic_condition x_lo -> x_hi ({_PERIODIC_SLAB_CELLS} cells: the Whitney edge circulations of '
                     'the x faces tied, nothing held there) and a constant external_field B_x = mu0 H0 (H0 = '
                     f'{_SLAB_FIELD:g} A/m) held on the y faces from t = 0+, {_SLAB_STEPS} backward-Euler steps of '
                     f'{_SLAB_STEP:g} s (tau = mu0 sigma d^2 / pi^2 = 118 us). The probed B_x near the centre (t >= '
                     f'{_SLAB_SKIP} dt) against mu0 H0 [1 - (4 / pi) sum (-1)^n exp(-(2n+1)^2 t / tau) / (2n+1)] (max '
                     f'error / mu0 H0 <= {_PERIODIC_SLAB_PROBE:g}), the final loss_power against '
                     f'{_PERIODIC_SLAB_CELLS} x width x 8 H0^2 / (sigma d) sum_k odd exp(-2 k^2 t / tau) per metre '
                     f'(relative {_PERIODIC_SLAB_LOSS:g}: the backward-Euler damping of the slowest mode, as the 3D '
                     f'case), |energy_balance_error| / loss_energy <= {_PERIODIC_SLAB_BALANCE:g} (P^T r = 0 on the '
                     'tied edges).'),
        specs=lambda: {'run': _periodic_slab_spec()}, check=_check_periodic_slab),
    SelfTestCase(
        name='magnetic_h_infinite_elements',
        label='Magnetic fields, H formulation: infinite elements, conducting permeable objects in a stepped field',
        description=(f'magnetic_fields_h_transient on uniform {_LAYER_ELEMENT / _LAYER_RADIUS:g} a triangles: the '
                     'layout of magnetic_transient_infinite_elements (object radius a = '
                     f'{_LAYER_RADIUS * 1e3:g} mm, mu_dc {_PERMEABILITY:g}, sigma_dc {_TRANSIENT_SIGMA:g} S/m, window '
                     f'half-width {_LAYER_HALF / _LAYER_RADIUS:g} a, the layer 1.6 a to 2.2 a), the field a step '
                     f"('constant' waveform from t = 0+) of {_LAYER_FIELD:g} T applied at infinity; "
                     f'{_TRANSIENT_STEPS} backward-Euler steps of {_TRANSIENT_STEP * 1e3:g} ms reach the DC limit. '
                     "Runs: planar cylinder in B0 x with the 'cylindrical' ring layer; axisymmetric half sphere in B0 "
                     'z (z >= 0, symmetry on y_lo crossed normally by the field, the spherical layer centred on it). '
                     'B_x, B_y probes inside the object against 2 mu / (mu + 1) B0 (cylinder) and 3 mu / (mu + 2) B0 '
                     f'(sphere), |B - B_exact| / B0 <= {_TRANSIENT_TOLERANCE:g}; the cylinder in the window without '
                     'the layer (the field held on its edge) must be clearly worse (worst error ratio <= '
                     f'{_IMPROVEMENT:g}); |energy_balance_error| / input_energy <= {_LAYER_BALANCE_TOLERANCE:g} in '
                     'the layer runs (the reduced field in the layer, the lift work and the interface load).'),
        specs=lambda: {run: _layer_spec(run) for run in _LAYER_RUNS}, check=_check_layer),
    SelfTestCase(
        name='magnetic_h_periodic_applied_field',
        label='Magnetic fields, H formulation: applied field along a periodic cut (eddy loss of a row of plates) and a '
              'half-turn sector',
        description=(f'CPU, scripted, structured {_DRIVE_CELL * 1e3:g} mm right triangles. A row of plates (sigma '
                     f'{_DRIVE_SIGMA:g} S/m, thickness d = {_DRIVE_THICKNESS * _DRIVE_CELL * 1e3:g} mm, N = '
                     f'{_DRIVE_THICKNESS} cells) with air between them, one {_DRIVE_ROW[0] * _DRIVE_CELL * 1e3:g} mm '
                     'cell with x_lo -> x_hi periodic, in an applied B_y along the cut rising linearly: no held face '
                     f"carries B_y, only the jump of E_z across the cut. {_DRIVE_STEPS} steps of {_DRIVE_SLOW:g} mu0 "
                     'sigma width^2, backward Euler and BDF2: loss_power against sigma dB/dt^2 d^3 / 12 (1 - 2 / (3 '
                     'N^2)) per plate face area plus the same sum over the air elements (the exact element means of '
                     'the linear E), magnetic_energy against B_y^2 / (2 mu0) of the applied field, both relative '
                     f'{_DRIVE_TOLERANCE:g} (the remaining eddy field); |energy_balance_error| / magnetic energy <= '
                     f'{_DRIVE_BALANCE:g} (the input through the cut). A conductor across the cut, two plates in one '
                     'cell, a one-sided perfect magnetic conductor along B_y and a B_y with every face along it '
                     'insulated (no periodic condition) must be refused, and run with one warning with model_check '
                     "'warning' (the first two: the mean B_y of the cell the applied one). Two isolated bodies per "
                     'cell (conductor '
                     'features, current 0): the same loss_energy whichever gap of the array the cell is cut in '
                     f'(relative {_SEAM_TOLERANCE:g}). A 180 deg antiperiodic sector (a conducting block of mu '
                     f'{_TURN_MU:g} at the cut, a stepped oblique field, {_TURN_STEPS} steps) against its full model: '
                     f'element B and J, energies within {_TURN_TOLERANCE:g}.'),
        specs=lambda: {}, check=_check_periodic_drive),
    SelfTestCase(
        name='magnetic_h_permeability_history',
        label='Magnetic fields, H formulation: eddy loss of a permeability that changes at constant H (flux history)',
        description=(f'CPU, scripted, structured {_DRIVE_CELL * 1e3:g} mm right triangles: a conducting slab (sigma '
                     f'{_DRIVE_SIGMA:g} S/m, d = {_DRIVE_THICKNESS * _DRIVE_CELL * 1e3:g} mm, N = {_DRIVE_THICKNESS} '
                     f'cells) between faces holding H0 = {_DRIVE_FLUX:g} T / mu0, x periodic, steps of {_DRIVE_SLOW:g} '
                     'mu sigma d^2. The permeability changes before each step: mu_dc '
                     f'{_HISTORY_MU} (backward Euler and BDF2) or J_s {_HISTORY_POLARIZATION} T at mu_dc '
                     f'{_HISTORY_KNEE_MU:g} (BDF2). H stays H0, so B(H0) changes and induces E: the last loss_power '
                     "against sigma B'^2 d^3 / 12 (1 - 2 / (3 N^2)) per slab face area with B' the scheme's difference "
                     f'of the three latest B(H0) (relative {_HISTORY_TOLERANCE:g}: the eddy field of the steps); a '
                     'history of H instead of B gives no loss. |energy_balance_error| / |input_energy| <= '
                     f'{_DRIVE_BALANCE:g}.'),
        specs=lambda: {}, check=_check_permeability_history),
    SelfTestCase(
        name='magnetic_h_permanent_magnets',
        label='Magnetic fields, H formulation: linear permanent magnets, the static start and a ramped remanence',
        description=(f'CPU, scripted, structured {_DRIVE_CELL * 1e3:g} mm right triangles: a stack of layers (mu_dc, '
                     f'B_r [T], sigma_dc per cell row {_MAGNET_STACK}) magnetised along the layers whose flux cannot '
                     'leave, so H along them is uniform and sum mu_i t_i H = -sum B_r t_i (exact on the elements; '
                     'axisymmetric t = the ring areas). Magnetized start: planar between perfect_magnetic_conductor '
                     'faces (BDF2), x periodic (the free mean H across the cell), axisymmetric with axial '
                     f'magnetisation, and with the iron row saturating (mu_dc {_MAGNET_IRON_MU:g}, J_s '
                     f'{_MAGNET_IRON_POLARIZATION:g} T: the circuit solved for H). After {_MAGNET_STEPS} steps of '
                     f'{_MAGNET_SLOW:g} mu0 sigma height^2 the field is unchanged: element H and B, magnetic_energy = '
                     f'input_energy = the closed form, loss_energy 0 (relative {_MAGNET_TOLERANCE:g}). Ramped start: '
                     f'{_MAGNET_RAMP_STEPS} steps of ramp, {_MAGNET_RAMP_RUN - _MAGNET_RAMP_STEPS} after it: the same '
                     'end state, a loss in the copper, |energy_balance_error| / magnetic_energy <= '
                     f'{_DRIVE_BALANCE:g} (the input: the work that magnetises the magnet). A magnet with '
                     'saturation_polarization is refused.'),
        specs=lambda: {}, check=_check_magnets),
    SelfTestCase(
        name='magnetic_h_hysteresis_loop',
        label='Magnetic fields, H formulation: Jiles-Atherton hysteresis in a cyclic uniform field',
        description=(f'CPU, scripted, 8 triangles of iron ({_LOOP_LAW}; no conductor) with H = {_LOOP_FIELD:g} A/m sin '
                     f'held on every face, {_LOOP_QUARTER} steps per quarter period, a quarter and a whole period from '
                     'rest. Runs: planar, hysteresis_model vector, H at an angle in the plane; axisymmetric, component '
                     'model, H axial. After every step B of every element against a separate fine midpoint '
                     f'integration of the scalar law (within {_LOOP_FLUX_TOLERANCE:g} of max |B|); at the end '
                     'magnetic_energy + hysteresis_energy = int H dB of the whole path and the gain of '
                     'hysteresis_energy from peak to peak = the loop area '
                     f'(both within {_LOOP_ENERGY_TOLERANCE:g} of the loop area), |energy_balance_error| / loop area '
                     f'<= {_DRIVE_BALANCE:g}; the last step repeated after restore_solution gives the same B (relative '
                     f'{_LOOP_REPEAT_TOLERANCE:g}). The vector law alone in a rotating field ({_LOOP_TURN[0]} steps a '
                     f'turn, {_LOOP_TURN[1]:g} ja_a): its B fed to the B-driven vector model of '
                     f'magnetic_fields_transient returns H within {_LOOP_TURN_TOLERANCE:g} of the amplitude, and no '
                     'step has a negative loss. ja_ms beside saturation_polarization and ja_alpha ja_ms / 3 >= ja_a '
                     'raise.'),
        specs=lambda: {}, check=_check_hysteresis_loop),
)
