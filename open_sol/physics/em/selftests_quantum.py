"""Model-run self-tests of the quantum-facing EM features against closed forms: loss_budget on em_fdfd_ez / _hz
(uniformly lossy closed cavity: all absorption; leaky Fabry-Perot slab: radiation, two plane-wave ports, uniform loss
tangent), em_fdfd_bor (microdisk: budget identity) and em_modes (ring form of a lossy strip), and stored_photons (a
plane wave: photons per watt); no physics imports."""
import cmath
import math

import numpy as np

from ...core.constants import C0, EPS0, HBAR
from ...model.schema import EIGENFREQUENCY_STUDY, FREQUENCY_DOMAIN_STUDY, SelfTestCase
from ...model.selftest_helpers import PERIODIC_Y, float_list, tolerance_units_result, vertical_line
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from .selftests_bor import microdisk_bor_eigenmodes_spec
from .selftests_em_modes import strip_waveguide_modes_spec
from .selftests_fdfd import cpu_specs

_PHYSICS = 'em'
_BUDGET = 'budget'
_TARGET_WAVELENGTH = 1.55e-6   # m
_TARGET_OMEGA = 2.0 * math.pi * C0 / _TARGET_WAVELENGTH


def _rows(results, physics=_PHYSICS, feature=_BUDGET):
    """[{column: value}] of a table result."""
    table = results.result(physics, feature)
    return [dict(zip(table['columns'], row)) for row in table['rows']]


# ---- em_fdfd_loss_budget_closed_cavity: PEC box filled with eps_r (1 - j rho), no PML ----
# The pencil of a uniformly filled box is L u = -k^2 eps_t u with L the real lossless Laplacian (ez: E_z rows; hz: the
# face weights 1 / eps_t scale it), so omega = C0 K / sqrt(eps_t) and Q = Re(eps_t^-1/2) / (2 Im(eps_t^-1/2)) for every
# mode, independent of the mesh. Every bit of the decay is absorption: ez in the cell mass (kappa_mass), hz in the
# face weights (kappa_operator); no row couples to a non-window row, so the out-flow is exactly 0.
_CAVITY_CELL = 40e-9                          # m
_CAVITY_RUNS = {'ez_lossy': ('ez', (51, 31)), 'hz_lossy': ('hz', (52, 32))}
_CAVITY_EPS_R = 2.0
_CAVITY_SIGMA_E = 10.0                        # S/m: Q ~ 2 omega_t eps0 eps_r / sigma_e ~ 2e3
_CAVITY_MATERIAL = 'lossy_fill'
_N_RESONANCES = 3
_CAVITY_TOLERANCES = {
    # ARPACK to machine precision (a requested budget skips the E2 polish): residual ~1e-14 x 2 Q plus the round-off of
    # ~1.5e3-row sums; 1e-8 leaves four decades of margin while a factor-2 or sign error in any term is O(1)
    'budget_residual': 1e-8,
    'absorption share': 1e-8,                 # |linewidth_absorption / linewidth - 1|
    'out-flow share': 1e-12,                  # |linewidth_out| / linewidth: exactly 0 (no out-going face)
    'material share': 1e-8,                   # |absorption:<fill> / linewidth - 1|
    'unpainted share': 1e-12,                 # |absorption:'(no material)'| / linewidth: no cell
    'Q closed form': 1e-6,                    # the eigenfrequency case's Q tolerance
}


def _cavity_spec(polarization, cells):
    settings = {f'bc_{face}': 'pec' for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')}
    settings['wavelength'] = _TARGET_WAVELENGTH
    return ModelSpec(
        title=f'em_fdfd_{polarization} loss budget: uniformly lossy PEC cavity',
        domain=DomainSpec(size_x=cells[0] * _CAVITY_CELL, size_y=cells[1] * _CAVITY_CELL),
        materials=[MaterialSpec(_CAVITY_MATERIAL, properties={'eps_r': _CAVITY_EPS_R, 'sigma_e': _CAVITY_SIGMA_E},
                                selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, f'em_fdfd_{polarization}', settings=settings,
                             features=[FeatureSpec(_BUDGET, 'loss_budget')])],
        mesh=MeshSpec(mode='uniform', dx=_CAVITY_CELL),
        study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': _N_RESONANCES}))


def _cavity_specs():
    return cpu_specs({run: _cavity_spec(*arguments) for run, arguments in _CAVITY_RUNS.items()})


def _cavity_q():
    """Q of every mode of the uniformly filled box at the frozen eps_t."""
    root = 1.0 / cmath.sqrt(_CAVITY_EPS_R - 1j * _CAVITY_SIGMA_E / (_TARGET_OMEGA * EPS0))
    return root.real / (2.0 * root.imag)


def _check_cavity(results_by_name):
    errors, tolerances, details = {}, {}, {}
    expected_q = _cavity_q()

    def add(item, value):
        errors[item] = max(errors.get(item, 0.0), float(value))
        tolerances[item] = _CAVITY_TOLERANCES[item.split(': ', 1)[1]]

    for run, results in results_by_name.items():
        rows = _rows(results)
        if len(rows) < _N_RESONANCES:
            raise ValueError(f'{run}: expected {_N_RESONANCES} loss budget rows, got {len(rows)}')
        for row in rows[:_N_RESONANCES]:
            linewidth = float(row['linewidth'])
            add(f'{run}: budget_residual', row['budget_residual'])
            add(f'{run}: absorption share', abs(float(row['linewidth_absorption']) / linewidth - 1.0))
            add(f'{run}: out-flow share', abs(float(row['linewidth_out'])) / linewidth)
            add(f'{run}: material share', abs(float(row[f'absorption:{_CAVITY_MATERIAL}']) / linewidth - 1.0))
            add(f'{run}: unpainted share', abs(float(row["absorption:(no material)"])) / linewidth)
            add(f'{run}: Q closed form', abs(float(row['q_factor']) / expected_q - 1.0))
        details[run] = {'q_factor': float_list(row['q_factor'] for row in rows),
                        'linewidth': float_list(row['linewidth'] for row in rows),
                        'escape_efficiency': float_list(row['escape_efficiency'] for row in rows)}
    details['q_expected'] = expected_q
    return tolerance_units_result(errors, tolerances, details)


# ---- em_fdfd_loss_budget_leaky_slab: y-periodic (normal incidence) dielectric slab in air between x CPMLs ----
# Fabry-Perot slab of index n, thickness d (continuum, exp(+j omega t)): r^2 exp(-2 j n k d) = 1, r = (n - 1) / (n + 1),
# so k = (pi m - j ln r) / (n d) and kappa = 2 Im(omega) = (2 c / (n d)) ln((n + 1) / (n - 1)) for EVERY order m
# (Q ~ 80 here). Lossless run: all of it leaves the window (kappa_out), split between two plane-wave mode monitors one
# cell inside the window's interior rows, which see the outgoing wave one cell later: sum of the escapes = exp(-kappa h
# / c) ~ 1 - 1e-3, half each. Lossy run: eps -> eps (1 - j rho) in every material (uniform loss tangent, the CPML cells
# too), so r is unchanged and the identity's mass term is exactly kappa_absorption = rho (Re(omega)^2 - Im(omega)^2) /
# Re(omega) of the solved omega; the remainder is radiation, the lossless rate to O(rho).
_SLAB_CELL = 20e-9                            # m
_SLAB_INDEX = 3.5
_SLAB_CELLS = 332                             # d = 6.64 um: order 30 at 1549.3 nm (target offset 4e-4)
_AIR_CELLS = 40                               # each side
_SLAB_HEIGHT_CELLS = 6                        # y period (normal incidence: the y-uniform plane wave)
_SLAB_RHO = 1e-3                              # loss tangent of the lossy run
_SLAB_PORTS = ('port_left', 'port_right')
_SLAB_TOLERANCES = {
    'budget_residual': 1e-6,                  # identity residual at Q ~ 80 (machine-precision vectors: ~1e-12)
    'linewidth closed form': 1e-2,            # continuum Fabry-Perot vs 22 cells per wavelength in the slab:
                                              # discrete dispersion (k h)^2 / 24 ~ 3.4e-3 and the CPML reflection
    'lossless absorption': 1e-9,              # |linewidth_absorption| / linewidth with eps real (round-off)
    'out-flow share': 1e-6,                   # |linewidth_out / linewidth - 1| of the lossless run (= its residual)
    'escape sum': 5e-3,                       # |escape_efficiency - 1|: one cell of leaky-wave growth ~1e-3 and the
                                              # port projection of the complex-k wave at the target-omega mode
    'escape split': 5e-3,                     # |escape:<port> - 0.5| (symmetric slab)
    'loss tangent absorption': 1e-9,          # kappa_absorption vs rho Re(omega^2) / Re(omega): round-off
    'lossy radiation': 1e-2,                  # lossy linewidth_radiation vs the lossless closed form (O(rho) + mesh)
}


def _slab_size():
    return (2 * _AIR_CELLS + _SLAB_CELLS) * _SLAB_CELL, _SLAB_HEIGHT_CELLS * _SLAB_CELL


def _slab_spec(lossy):
    size_x, size_y = _slab_size()
    x0 = _AIR_CELLS * _SLAB_CELL
    geometry = [GeometrySpec('slab', 'rectangle', {'x0': x0, 'y0': 0.0, 'x1': x0 + _SLAB_CELLS * _SLAB_CELL,
                                                   'y1': size_y})]
    eps_slab = _SLAB_INDEX ** 2
    features = [FeatureSpec(_BUDGET, 'loss_budget')]
    if lossy:
        sigma = _SLAB_RHO * _TARGET_OMEGA * EPS0   # sigma_e / (omega_t eps0 eps_r) = rho in both materials
        materials = [MaterialSpec('air', properties={'eps_r': 1.0, 'sigma_e': sigma}, selection=['all']),
                     MaterialSpec('slab', properties={'eps_r': eps_slab, 'sigma_e': eps_slab * sigma},
                                  selection=['slab'])]
    else:
        materials = [MaterialSpec('slab', properties={'eps_r': eps_slab}, selection=['slab'])]
        # plane-wave ports: the left line in window cell 1, the right one in cell n - 3 (each measures on the hi face
        # of its line cell, one cell inside the interior-window boundary)
        for name, x in zip(_SLAB_PORTS, (1.5 * _SLAB_CELL, size_x - 2.5 * _SLAB_CELL)):
            geometry.append(vertical_line(f'{name}_line', x, 0.0, size_y))
            features.append(FeatureSpec(name, 'mode_monitor', params={'mode_number': 1}, selection=[f'{name}_line']))
    settings = dict(PERIODIC_Y)
    settings['wavelength'] = _TARGET_WAVELENGTH
    return ModelSpec(
        title='em_fdfd_ez loss budget: leaky Fabry-Perot slab' + (' (uniform loss tangent)' if lossy else ''),
        domain=DomainSpec(size_x=size_x, size_y=size_y),
        geometry=geometry,
        materials=materials,
        physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_ez', settings=settings, features=features)],
        mesh=MeshSpec(mode='uniform', dx=_SLAB_CELL),
        study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': _N_RESONANCES}))


def _slab_specs():
    return cpu_specs({'lossless': _slab_spec(False), 'lossy': _slab_spec(True)})


def _slab_linewidth():
    """Continuum Fabry-Perot energy decay rate / (2 pi) [Hz] of the lossless slab (every order)."""
    thickness = _SLAB_CELLS * _SLAB_CELL
    kappa = 2.0 * C0 / (_SLAB_INDEX * thickness) * math.log((_SLAB_INDEX + 1.0) / (_SLAB_INDEX - 1.0))
    return kappa / (2.0 * math.pi)


def _check_slab(results_by_name):
    errors, tolerances, details = {}, {}, {}
    reference = _slab_linewidth()

    def add(item, value):
        errors[item] = max(errors.get(item, 0.0), float(value))
        tolerances[item] = _SLAB_TOLERANCES[item.split(': ', 1)[1]]

    for run, results in results_by_name.items():
        rows = _rows(results)
        if len(rows) < _N_RESONANCES:
            raise ValueError(f'{run}: expected {_N_RESONANCES} loss budget rows, got {len(rows)}')
        for row in rows[:_N_RESONANCES]:
            linewidth, frequency = float(row['linewidth']), float(row['frequency'])
            add(f'{run}: budget_residual', row['budget_residual'])
            if run == 'lossless':
                add(f'{run}: linewidth closed form', abs(linewidth / reference - 1.0))
                add(f'{run}: lossless absorption', abs(float(row['linewidth_absorption'])) / linewidth)
                add(f'{run}: out-flow share', abs(float(row['linewidth_out']) / linewidth - 1.0))
                add(f'{run}: escape sum', abs(float(row['escape_efficiency']) - 1.0))
                for port in _SLAB_PORTS:
                    add(f'{run}: escape split', abs(float(row[f'escape:{port}']) - 0.5))
            else:
                # Hz: kappa_abs / (2 pi) = rho (f - linewidth^2 / (4 f)) (Re omega = 2 pi f, Im omega = pi linewidth)
                expected = _SLAB_RHO * (frequency - linewidth ** 2 / (4.0 * frequency))
                add(f'{run}: loss tangent absorption', abs(float(row['linewidth_absorption']) / expected - 1.0))
                add(f'{run}: lossy radiation', abs(float(row['linewidth_radiation']) / reference - 1.0))
        details[run] = {column: float_list(row[column] for row in rows[:_N_RESONANCES])
                        for column in ('frequency', 'linewidth', 'linewidth_absorption', 'linewidth_radiation',
                                       'escape_efficiency', 'budget_residual')}
    details['linewidth_closed_form'] = reference
    return tolerance_units_result(errors, tolerances, details)


# ---- em_fdfd_stored_photons_plane_wave: a y-periodic vacuum strip driven by a plane-wave mode source ----
# A travelling plane wave of power P [W/m] through the line of length L_y has the intensity P / L_y and the energy
# density P / (L_y c), so the stored energy of a region L_x long downstream of the source is U = P L_x / c [J/m] and
# photons_per_watt = U / (hbar omega P) = L_x / (c hbar omega), for E_z and H_z alike.
_WAVE_CELL = 20e-9                            # m
_WAVE_CELLS = (200, 6)                        # window cells
_WAVE_SOURCE_X = 20.5 * _WAVE_CELL            # m, source line in cell 20 (one-sided toward +x)
_WAVE_REGION_CELLS = (60, 160)                # x cells of the selected region [start, stop)
_WAVE_POWER = 2.0                             # W/m
_WAVE_WAVELENGTHS = (1.5e-6, 1.55e-6, 1.6e-6)
# (k h)^2 / 24 ~ 2.7e-4 of the discrete wave impedance and group velocity, the CPML reflection ~1e-4 (standing-wave
# ripple of the energy): 3e-3
_WAVE_TOLERANCE = 3e-3


def _wave_spec(polarization):
    size_x, size_y = (count * _WAVE_CELL for count in _WAVE_CELLS)
    start, stop = (count * _WAVE_CELL for count in _WAVE_REGION_CELLS)
    settings = dict(PERIODIC_Y)
    settings['wavelength'] = _WAVE_WAVELENGTHS[1]
    return ModelSpec(
        title=f'em_fdfd_{polarization} stored photons: plane wave',
        domain=DomainSpec(size_x=size_x, size_y=size_y),
        geometry=[vertical_line('source_line', _WAVE_SOURCE_X, 0.0, size_y),
                  GeometrySpec('region', 'rectangle', {'x0': start, 'y0': 0.0, 'x1': stop, 'y1': size_y})],
        physics=[PhysicsSpec(_PHYSICS, f'em_fdfd_{polarization}', settings=settings, features=[
            FeatureSpec('source', 'mode_source', params={'power': _WAVE_POWER, 'mode_number': 1,
                                                         'direction': 'positive'}, selection=['source_line']),
            FeatureSpec('photons', 'stored_photons', selection=['region'])])],
        mesh=MeshSpec(mode='uniform', dx=_WAVE_CELL),
        study=StudySpec(type=FREQUENCY_DOMAIN_STUDY, settings={'wavelengths': list(_WAVE_WAVELENGTHS)}))


def _wave_specs():
    return cpu_specs({polarization: _wave_spec(polarization) for polarization in ('ez', 'hz')})


def _check_wave(results_by_name):
    errors, tolerances, details = {}, {}, {}
    length = (_WAVE_REGION_CELLS[1] - _WAVE_REGION_CELLS[0]) * _WAVE_CELL
    for run, results in results_by_name.items():
        result = results.result(_PHYSICS, 'photons')
        wavelengths = np.asarray(result['x'], dtype=np.float64)
        omegas = 2.0 * math.pi * C0 / wavelengths
        expected_photons = length / (C0 * HBAR * omegas)
        photons = np.asarray(result['series']['photons_per_watt'], dtype=np.float64)
        energy = np.asarray(result['series']['stored_energy'], dtype=np.float64)
        errors[f'{run} photons_per_watt'] = float(np.max(np.abs(photons / expected_photons - 1.0)))
        errors[f'{run} stored_energy'] = float(np.max(np.abs(energy / (_WAVE_POWER * length / C0) - 1.0)))
        tolerances[f'{run} photons_per_watt'] = tolerances[f'{run} stored_energy'] = _WAVE_TOLERANCE
        details[run] = {'wavelength': float_list(wavelengths), 'photons_per_watt': float_list(photons),
                        'expected': float_list(expected_photons), 'stored_energy': float_list(energy)}
    return tolerance_units_result(errors, tolerances, details)


# ---- em_fdfd_bor_loss_budget_microdisk: the microdisk_bor_eigenmodes template with a loss_budget ----
# Lossless silicon: the identity's absorption is round-off and the whole decay is out-flow (radiation, no ports on
# em_fdfd_bor); the budget's linewidth is 2 frequency_imag of the resonance table of the same solve.
_BOR_PHYSICS, _BOR_TABLE = 'em', 'resonances'   # = selftests_bor _PHYSICS / _TABLE (the template's names)
_BOR_TOLERANCES = {
    'budget_residual': 1e-3,                  # the conservation tolerance: ARPACK vectors x 2 Q of a WGM (Q up to ~1e6)
    'linewidth wiring': 1e-12,                # the same solved omega
    'lossless absorption': 1e-6,              # round-off of u^H K' u relative to kappa ~ 1e-16 x Q
}


def _bor_specs():
    spec = microdisk_bor_eigenmodes_spec()
    spec.physics_by_name(_BOR_PHYSICS).features.append(FeatureSpec(_BUDGET, 'loss_budget'))
    return cpu_specs({'microdisk': spec})


def _check_bor(results_by_name):
    results = results_by_name['microdisk']
    rows = _rows(results, _BOR_PHYSICS)
    table = _rows(results, _BOR_PHYSICS, _BOR_TABLE)
    if not rows or len(rows) != len(table):
        raise ValueError(f'microdisk: {len(rows)} loss budget rows against {len(table)} resonance table rows')
    errors = {'budget_residual': 0.0, 'linewidth wiring': 0.0, 'lossless absorption': 0.0}
    for row, resonance in zip(rows, table):
        linewidth = float(row['linewidth'])
        errors['budget_residual'] = max(errors['budget_residual'], float(row['budget_residual']))
        errors['linewidth wiring'] = max(errors['linewidth wiring'],
                                         abs(linewidth / (2.0 * float(resonance['frequency_imag'])) - 1.0))
        errors['lossless absorption'] = max(errors['lossless absorption'],
                                            abs(float(row['linewidth_absorption'])) / linewidth)
    details = {'q_factor': float_list(row['q_factor'] for row in rows),
               'azimuthal_order': [int(row['azimuthal_order']) for row in rows],
               'budget_residual': float_list(row['budget_residual'] for row in rows)}
    return tolerance_units_result(errors, dict(_BOR_TOLERANCES), details)


# ---- em_modes_ring_loss_budget: the strip_waveguide_modes template, lossy core, ring form ----
# A guided mode loses only by absorption (bend-free: no radiation into the PML beyond its ~1e-8 leakage): the power
# theorem's absorption must match kappa_0 = -2 Im(beta) c / n_group of the eigenvalue; the external_linewidth is
# added as port 'external'.
_MODES_PHYSICS, _MODES_TABLE = 'modes', 'mode_table'   # = selftests_em_modes _PHYSICS and the template's table
_MODES_SIGMA_E = 10.0                         # S/m in the silicon core: Im n_eff ~ -1e-4
_MODES_EXTERNAL = 1e9                         # Hz, external_linewidth
_MODES_TOLERANCES = {
    'intrinsic wiring': 1e-9,                 # linewidth - external vs -2 n_eff_imag f / n_group of the mode table
    'external port': 1e-12,                   # linewidth_ports = external_linewidth
    # power theorem on the solve's E points vs Im(beta) of the eigenvalue: the face eps / fields are the solve's own,
    # the discrete Poynting identity is not exact on the projected Yee cell (first order at interfaces): 2e-2
    'radiation share': 2e-2,
}


def _modes_specs():
    spec = strip_waveguide_modes_spec()
    physics = spec.physics_by_name(_MODES_PHYSICS)
    physics.settings['group_index'] = True
    physics.features.append(FeatureSpec(_BUDGET, 'loss_budget', params={'external_linewidth': _MODES_EXTERNAL,
                                                                        'max_resonances': 1}))
    next(material for material in spec.materials if material.name == 'silicon').properties['sigma_e'] = _MODES_SIGMA_E
    return cpu_specs({'strip': spec})


def _check_modes(results_by_name):
    results = results_by_name['strip']
    row = _rows(results, _MODES_PHYSICS)[0]
    table = results.result(_MODES_PHYSICS, _MODES_TABLE)
    mode = dict(zip(table['columns'], table['rows'][0]))
    frequency, linewidth = float(row['frequency']), float(row['linewidth'])
    intrinsic = -2.0 * float(mode['n_eff_imag']) * frequency / float(mode['n_group'])
    errors = {'intrinsic wiring': abs((linewidth - _MODES_EXTERNAL) / intrinsic - 1.0),
              'external port': abs(float(row['linewidth_ports']) / _MODES_EXTERNAL - 1.0),
              'radiation share': abs(float(row['linewidth_radiation'])) / intrinsic}
    details = {'linewidth': linewidth, 'intrinsic': intrinsic, 'absorption': float(row['linewidth_absorption']),
               'radiation': float(row['linewidth_radiation']), 'q_factor': float(row['q_factor'])}
    return tolerance_units_result(errors, dict(_MODES_TOLERANCES), details)


QUANTUM_EM_SELFTEST_CASES = (
    SelfTestCase(
        name='em_fdfd_loss_budget_closed_cavity',
        label='EM FDFD: loss budget of a uniformly lossy closed cavity',
        description='eigenfrequency study with a loss_budget feature (region_breakdown on) of a PEC box (no PML) '
                    f'filled with eps_r {_CAVITY_EPS_R:g}, sigma_e {_CAVITY_SIGMA_E:g} S/m (material '
                    f"'{_CAVITY_MATERIAL}' on 'all'), {_CAVITY_CELL * 1e9:g} nm cells: runs ez_lossy (em_fdfd_ez, "
                    '51 x 31 cells: absorption in the cell mass eps) and hz_lossy (em_fdfd_hz, 52 x 32: absorption in '
                    'the face weights 1 / eps, the operator term), 3 resonances each. Closed form: omega = C0 K / '
                    'sqrt(eps_t) with eps_t frozen at the target, so every resonance has Q = Re(eps_t^-1/2) / (2 '
                    'Im(eps_t^-1/2)) and all of its decay is absorption (no face leaves the window). Per row: '
                    'budget_residual <= 1e-8 (machine-precision ARPACK vectors, ~1e-14 x 2 Q, plus sum round-off; a '
                    'factor or sign error is O(1)), |linewidth_absorption / linewidth - 1| <= 1e-8, |linewidth_out| / '
                    "linewidth <= 1e-12 (exactly 0), absorption:<fill> / linewidth - 1 and absorption:'(no material)' "
                    'likewise, q_factor vs the closed form 1e-6 (the eigenfrequency case tolerance). measured = error '
                    '= the worst item in tolerance units, tolerance 1. Written, not run.',
        specs=_cavity_specs,
        check=_check_cavity),
    SelfTestCase(
        name='em_fdfd_loss_budget_leaky_slab',
        label='EM FDFD: loss budget of a leaky Fabry-Perot slab',
        description='eigenfrequency study (3 resonances near 1.55 um) of a y-periodic em_fdfd_ez strip (normal '
                    f'incidence): a slab of index {_SLAB_INDEX:g}, {_SLAB_CELLS} cells of {_SLAB_CELL * 1e9:g} nm '
                    f'(d = 6.64 um, order 30 at 1549.3 nm, Q ~ 80) between {_AIR_CELLS}-cell air gaps and x CPMLs. '
                    "Run 'lossless' with two mode_monitor ports (plane waves) one cell inside the interior window "
                    'rows: linewidth vs the continuum closed form (2 c / (n d)) ln((n + 1) / (n - 1)) / (2 pi), the '
                    'same for every order, within 1e-2 (22 cells per wavelength in the slab: (k h)^2 / 24 ~ 3.4e-3, '
                    'and the CPML), |linewidth_absorption| / linewidth <= 1e-9, |linewidth_out / linewidth - 1| <= '
                    '1e-6, |escape_efficiency - 1| <= 5e-3 and |escape:<port> - 0.5| <= 5e-3 (the ports see the '
                    'outgoing leaky wave one cell after the window boundary: exp(-kappa h / c) ~ 1 - 1e-3, plus the '
                    "port projection of the complex-k wave on the target-omega mode). Run 'lossy': eps_r (1 - j "
                    f'rho), rho = {_SLAB_RHO:g}, in every material (CPML cells too: r is unchanged), no ports: '
                    'linewidth_absorption = rho (f - linewidth^2 / (4 f)) to 1e-9 (the exact mass term of a uniform '
                    'loss tangent for the solved omega) and linewidth_radiation vs the lossless closed form within '
                    '1e-2 (O(rho) plus the mesh); budget_residual <= 1e-6 in both runs. measured = error = the '
                    'worst item in tolerance units, tolerance 1. Written, not run.',
        specs=_slab_specs,
        check=_check_slab),
    SelfTestCase(
        name='em_fdfd_stored_photons_plane_wave',
        label='EM FDFD: stored photons of a plane wave',
        description='frequency_domain study (1.5, 1.55, 1.6 um) of a y-periodic vacuum strip (200 x 6 cells of '
                    f'{_WAVE_CELL * 1e9:g} nm, x CPMLs) driven by a one-sided mode_source of {_WAVE_POWER:g} W/m '
                    'toward +x (mode 1: the plane wave); stored_photons on a rectangle of '
                    f'{_WAVE_REGION_CELLS[1] - _WAVE_REGION_CELLS[0]} cells along x downstream of it, full height. '
                    'Closed form: U = P L_x / c [J/m] and photons_per_watt = L_x / (c hbar omega), for em_fdfd_ez and '
                    f'em_fdfd_hz; relative tolerance {_WAVE_TOLERANCE:g} ((k h)^2 / 24 ~ 2.7e-4 of the discrete wave '
                    'impedance and velocity, CPML reflection ripple). measured = error = the worst item in tolerance '
                    'units, tolerance 1. Written, not run.',
        specs=_wave_specs,
        check=_check_wave),
    SelfTestCase(
        name='em_fdfd_bor_loss_budget_microdisk',
        label='EM BOR: loss budget of the microdisk whispering-gallery modes',
        description='The microdisk_bor_eigenmodes template (em_fdfd_bor, m = 15, 4 resonances) with a loss_budget, '
                    'cpu: per row budget_residual <= 1e-3 (the conservation tolerance; ~ ARPACK vector error x 2 Q), '
                    'linewidth = 2 frequency_imag of the resonance_table row of the same solve to 1e-12 (wiring and '
                    'the merged numbering), |linewidth_absorption| / linewidth <= 1e-6 (lossless silicon: the '
                    'identity gives round-off; all decay is radiation into the PML). measured = error = the worst '
                    'item in tolerance units, tolerance 1. Written, not run.',
        specs=_bor_specs,
        check=_check_bor),
    SelfTestCase(
        name='em_modes_ring_loss_budget',
        label='EM modes: ring loss budget of a lossy strip',
        description='The strip_waveguide_modes template (em_modes, mode_analysis) with group_index on, sigma_e '
                    f'{_MODES_SIGMA_E:g} S/m in the silicon core and a loss_budget (external_linewidth '
                    f'{_MODES_EXTERNAL:g} Hz, first mode): linewidth - external = -2 n_eff_imag f / n_group of the '
                    'mode_table row to 1e-9 (kappa_0 = -2 Im(beta) c / n_group, wiring), linewidth_ports = '
                    'external_linewidth to 1e-12, and |linewidth_radiation| / (linewidth - external) <= 2e-2: a '
                    'straight guided mode loses by absorption only, so the power-theorem absorption omega eps0 sum '
                    'Im(eps) |E|^2 dA / (4 P) over the solve\'s E points must carry the eigenvalue\'s Im(beta) (the '
                    'discrete Poynting identity of the projected Yee cell holds to first order at interfaces). '
                    'measured = error = the worst item in tolerance units, tolerance 1. Written, not run.',
        specs=_modes_specs,
        check=_check_modes),
)
