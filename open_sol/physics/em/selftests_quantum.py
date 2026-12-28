"""Model-run self-tests of the quantum-facing EM features against closed forms: loss_budget on em_fdfd_ez / _hz
(uniformly lossy closed cavity: all absorption; leaky Fabry-Perot slab: radiation, two plane-wave ports, uniform loss
tangent), em_fdfd_bor (microdisk: budget identity; a lossy cavity on triangles) and em_modes (ring form of a lossy strip), stored_photons (a
plane wave: photons per watt), nonlinear_mode_coupling (Kerr and chi2 rates of PEC box modes, the threshold / SHG
identity), squeezing_transfer (a lossy section: eta V + 1 - eta) and parametric_source (degenerate squeezing of the
slab resonance and of the chi2 box from a pump power, against the closed form; its validation); no physics imports."""
import cmath
import math

import numpy as np

from ...core.constants import C0, EPS0, HBAR, TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, FREQUENCY_DOMAIN_STUDY, QUANTUM_NOISE_STUDY, SelfTestCase
from ...model.selftest_helpers import PERIODIC_Y, float_list, no_runs, tolerance_units_result, vertical_line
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
# (Q ~ 80 here). The reference is its exact discrete twin on the uniform Yee line (_slab_linewidth): per medium
# 2 sin(K / 2) = n omega h / c (K per cell, complex at a complex omega), the interface between centre nodes N and N + 1
# reflects rho = (e^{-jK} - e^{-jK_1}) / (e^{-jK_1} - e^{jK}) (K_1 air), and the N slab cells resonate at e^{2 j K (N -
# 1)} = rho^2. At 22 cells per wavelength in the slab it differs from the continuum by ~-1.7 % (cos(K / 2) of the group
# velocity -1.0 %, |rho| vs r -1.0 %, N - 1 vs N +0.3 %), beyond a 1e-2 check of the continuum form; the discrete twin
# leaves only the CPML reflection. Lossless run: all of it leaves the window (kappa_out), split between two plane-wave mode monitors one
# cell inside the window's interior rows, which see the outgoing wave one cell later: sum of the escapes = exp(-kappa h
# / c) ~ 1 - 1e-3, half each. Lossy run: eps -> eps (1 - j rho) in every material (uniform loss tangent, the CPML cells
# too), so r is unchanged and the identity's mass term is exactly kappa_absorption = rho (Re(omega)^2 - Im(omega)^2) /
# Re(omega) of the solved omega; the remainder is radiation, the lossless rate to O(rho). The MaterialGrid holds sigma_e
# in float32 (rounding ~3e-8 per material, measured 2.4e-8 of kappa_absorption at rho omega_t eps0): _slab_conductivity
# keeps 18 significant bits, so float32 holds sigma and 12.25 sigma exactly and rho is uniform to float64.
_SLAB_CELL = 20e-9                            # m
_SLAB_INDEX = 3.5
_SLAB_CELLS = 332                             # d = 6.64 um: order 30 at 1549.3 nm (target offset 4e-4)
_AIR_CELLS = 40                               # each side
_SLAB_HEIGHT_CELLS = 6                        # y period (normal incidence: the y-uniform plane wave)
_SLAB_RHO = 1e-3                              # loss tangent of the lossy run
_SLAB_PORTS = ('port_left', 'port_right')
_SLAB_TOLERANCES = {
    'budget_residual': 1e-6,                  # identity residual at Q ~ 80 (machine-precision vectors: ~1e-12)
    'linewidth closed form': 5e-3,            # the discrete Fabry-Perot twin (header): the CPML reflection only
    'lossless absorption': 1e-9,              # |linewidth_absorption| / linewidth with eps real (round-off)
    'out-flow share': 1e-6,                   # |linewidth_out / linewidth - 1| of the lossless run (= its residual)
    'escape sum': 5e-3,                       # |escape_efficiency - 1|: one cell of leaky-wave growth ~1e-3 and the
                                              # port projection of the complex-k wave at the target-omega mode
    'escape split': 5e-3,                     # |escape:<port> - 0.5| (symmetric slab)
    'loss tangent absorption': 1e-9,          # kappa_absorption vs rho Re(omega^2) / Re(omega): round-off (header)
    # lossy linewidth_radiation vs the lossless discrete twin: the uniform loss tangent keeps the eigenvector, so
    # kappa_out changes only by Re(omega) (O(rho / Q)); plus the CPML reflection
    'lossy radiation': 5e-3,
}


def _slab_size():
    return (2 * _AIR_CELLS + _SLAB_CELLS) * _SLAB_CELL, _SLAB_HEIGHT_CELLS * _SLAB_CELL


def _slab_conductivity():
    """Air sigma_e [S/m] ~ rho omega_t eps0 with 18 significant bits: float32 holds it and 12.25 x it exactly."""
    mantissa, exponent = math.frexp(_SLAB_RHO * _TARGET_OMEGA * EPS0)
    return math.ldexp(round(mantissa * 2 ** 18), exponent - 18)


def _slab_loss_tangent():
    """rho of the lossy run as the FDFD assembles it: sigma_e / (omega_t eps0) in float64."""
    return _slab_conductivity() / (_TARGET_OMEGA * EPS0)


def _slab_spec(lossy):
    size_x, size_y = _slab_size()
    x0 = _AIR_CELLS * _SLAB_CELL
    geometry = [GeometrySpec('slab', 'rectangle', {'x0': x0, 'y0': 0.0, 'x1': x0 + _SLAB_CELLS * _SLAB_CELL,
                                                   'y1': size_y})]
    eps_slab = _SLAB_INDEX ** 2
    features = [FeatureSpec(_BUDGET, 'loss_budget')]
    if lossy:
        sigma = _slab_conductivity()   # sigma_e / (omega_t eps0 eps_r) = _slab_loss_tangent() in both materials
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


def _slab_linewidth(frequency):
    """Energy decay rate / (2 pi) [Hz] of the lossless slab's resonance at Re f ~ frequency [Hz] on its uniform Yee
    line (header: the discrete twin of the Fabry-Perot condition, secant iteration in the complex omega from the
    continuum rate)."""
    def condition(omega):
        k_air = 2.0 * cmath.asin(omega * _SLAB_CELL / (2.0 * C0))
        k_slab = 2.0 * cmath.asin(_SLAB_INDEX * omega * _SLAB_CELL / (2.0 * C0))
        reflection = ((cmath.exp(-1j * k_slab) - cmath.exp(-1j * k_air))
                      / (cmath.exp(-1j * k_air) - cmath.exp(1j * k_slab)))
        return 1.0 - reflection ** 2 * cmath.exp(-2j * k_slab * (_SLAB_CELLS - 1))

    thickness = _SLAB_CELLS * _SLAB_CELL
    continuum = 2.0 * C0 / (_SLAB_INDEX * thickness) * math.log((_SLAB_INDEX + 1.0) / (_SLAB_INDEX - 1.0))
    previous = complex(2.0 * math.pi * float(frequency), 0.5 * continuum)
    current = previous * (1.0 + 1e-4)
    previous_value = condition(previous)
    for _ in range(100):
        value = condition(current)
        if value == previous_value:
            break
        step = value * (current - previous) / (value - previous_value)
        previous, previous_value, current = current, value, current - step
        if abs(step) <= 1e-15 * abs(current):
            break
    else:
        raise ValueError(f'slab reference: the discrete Fabry-Perot condition did not converge near {frequency!r} Hz')
    return 2.0 * current.imag / (2.0 * math.pi)


def _check_slab(results_by_name):
    errors, tolerances, details = {}, {}, {}

    def add(item, value):
        errors[item] = max(errors.get(item, 0.0), float(value))
        tolerances[item] = _SLAB_TOLERANCES[item.split(': ', 1)[1]]

    for run, results in results_by_name.items():
        rows = _rows(results)
        if len(rows) < _N_RESONANCES:
            raise ValueError(f'{run}: expected {_N_RESONANCES} loss budget rows, got {len(rows)}')
        references = []
        for row in rows[:_N_RESONANCES]:
            linewidth, frequency = float(row['linewidth']), float(row['frequency'])
            reference = _slab_linewidth(frequency)
            references.append(reference)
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
                expected = _slab_loss_tangent() * (frequency - linewidth ** 2 / (4.0 * frequency))
                add(f'{run}: loss tangent absorption', abs(float(row['linewidth_absorption']) / expected - 1.0))
                add(f'{run}: lossy radiation', abs(float(row['linewidth_radiation']) / reference - 1.0))
        details[run] = {column: float_list(row[column] for row in rows[:_N_RESONANCES])
                        for column in ('frequency', 'linewidth', 'linewidth_absorption', 'linewidth_radiation',
                                       'escape_efficiency', 'budget_residual')}
        details[run]['linewidth_discrete_closed_form'] = float_list(references)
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
# Lighter than the template (20 nm, 3.0 x 1.2 um, 4 resonances): the items are identities of the solve on any mesh. The
# 120 nm half disk is 4 cells; 15 cells per wavelength in silicon.
_BOR_PHYSICS, _BOR_TABLE = 'em', 'resonances'   # = selftests_bor _PHYSICS / _TABLE (the template's names)
_BOR_CELL = 30e-9                             # m
_BOR_DOMAIN = (2.4e-6, 0.9e-6)                # m, (r, z)
_BOR_RESONANCES = 2
_BOR_TOLERANCES = {
    'budget_residual': 1e-3,                  # the conservation tolerance: ARPACK vectors x 2 Q of a WGM (Q up to ~1e6)
    'linewidth wiring': 1e-12,                # the same solved omega
    'lossless absorption': 1e-6,              # round-off of u^H K' u relative to kappa ~ 1e-16 x Q
    'which mode': 0.1,                        # light outside the silicon, share of E_z (0 on the equator); 1 more per
}                                             # wrong count of maxima: the fundamental mode, then two along r


def _bor_specs():
    spec = microdisk_bor_eigenmodes_spec()
    spec.mesh.dx = _BOR_CELL
    spec.domain.size_x, spec.domain.size_y = _BOR_DOMAIN
    spec.study.settings['n_resonances'] = _BOR_RESONANCES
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
    errors['which mode'] = max(1.0 - row['solid_energy_fraction'] + row['ez_fraction'] + (row['axial_maxima'] != 1)
                               + (row['radial_maxima'] != number) for number, row in enumerate(table, start=1))
    details = {'q_factor': float_list(row['q_factor'] for row in rows),
               'azimuthal_order': [int(row['azimuthal_order']) for row in rows],
               'budget_residual': float_list(row['budget_residual'] for row in rows)}
    return tolerance_units_result(errors, dict(_BOR_TOLERANCES), details)


# ---- em_fdfd_bor_loss_budget_triangles: PEC cylinder (radius = height = 1 um) filled with eps_r and sigma_e ----
# One constant complex eps scales the pencil, so omega = C0 K / sqrt(eps_t) and the whole decay is absorption; the
# absorption comes from field integrals with the quadrature of the mass matrix, so the sum is exact on any mesh.
_FILLED_SIZE, _FILLED_H, _FILLED_TARGET = 1.0e-6, 150e-9, 2.7e-6   # m: near the lowest m = 1 resonance (2.7 um)
_FILLED_EPS_R, _FILLED_SIGMA_E = 2.25, 15.0                        # 1, S/m: Q ~ 1e3
_FILLED_TOLERANCES = {
    'absorption share': 1e-6,                 # |linewidth_absorption / linewidth - 1|
    'radiation share': 1e-6,                  # |linewidth_radiation| / linewidth
    'budget_residual': 1e-6,
    'Q closed form': 1e-6,
}


def _filled_specs():
    settings = {'azimuthal_order': 1, 'wavelength': _FILLED_TARGET, 'discretization': 'quadratic', 'bc_x_hi': 'pec',
                'bc_y_lo': 'pec', 'bc_y_hi': 'pec'}
    return cpu_specs({'filled': ModelSpec(
        title='em_fdfd_bor loss budget on triangles: uniformly lossy PEC cylinder',
        domain=DomainSpec(size_x=_FILLED_SIZE, size_y=_FILLED_SIZE),
        materials=[MaterialSpec(_CAVITY_MATERIAL, properties={'eps_r': _FILLED_EPS_R, 'sigma_e': _FILLED_SIGMA_E},
                                selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_bor', settings=settings,
                             features=[FeatureSpec(_BUDGET, 'loss_budget')])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_FILLED_H)],
        study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 2}))})


def _check_filled(results_by_name):
    rows = _rows(results_by_name['filled'])
    if not rows:
        raise ValueError('filled: no loss budget rows')
    eps_t = complex(_FILLED_EPS_R, -_FILLED_SIGMA_E * _FILLED_TARGET / (2.0 * math.pi * C0 * EPS0))
    root = 1.0 / cmath.sqrt(eps_t)
    q_factor = root.real / (2.0 * abs(root.imag))
    errors = {'absorption share': max(abs(row['linewidth_absorption'] / row['linewidth'] - 1.0) for row in rows),
              'radiation share': max(abs(row['linewidth_radiation']) / row['linewidth'] for row in rows),
              'budget_residual': max(float(row['budget_residual']) for row in rows),
              'Q closed form': max(abs(row['q_factor'] / q_factor - 1.0) for row in rows)}
    details = {'q_factor': float_list(row['q_factor'] for row in rows), 'q_closed_form': q_factor}
    return tolerance_units_result(errors, dict(_FILLED_TOLERANCES), details)


# ---- em_modes_ring_loss_budget: the strip_waveguide_modes template, lossy core, ring form ----
# A guided mode loses only by absorption (bend-free: no radiation into the PML beyond its ~1e-8 leakage): the power
# theorem's absorption must match kappa_0 = -2 Im(beta) c / n_group of the eigenvalue; the external_linewidth is
# added as port 'external'. Only the first mode (group_index re-solves per mode) and a tighter window than the template:
# its cladding field has decayed by exp(-5) (y) / exp(-7) (x) at the CPML.
_MODES_DOMAIN = (2.3e-6, 1.5e-6)              # m
_MODES_CORE = {'x0': 0.90e-6, 'y0': 0.64e-6, 'x1': 1.40e-6, 'y1': 0.86e-6}   # m, the template's 500 x 220 nm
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
    spec.domain.size_x, spec.domain.size_y = _MODES_DOMAIN
    next(item for item in spec.geometry if item.name == 'core').params.update(_MODES_CORE)
    physics = spec.physics_by_name(_MODES_PHYSICS)
    physics.settings.update(group_index=True, n_modes=1)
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


# ---- nonlinear_mode_coupling in a PEC box (ez, no PML): sampled sine modes ----
# E_z = 0 in the outermost cells (the walls are their centres), so with uniform cells and a uniform fill every
# resonance is exactly the sampled sine E(i, j) = sin(pi m i / N) sin(pi n j / M) (N = nx - 1, M = ny - 1) at omega = C0
# K / sqrt(eps_r), K^2 = ((2 / h) sin(m pi / (2 N)))^2 + ((2 / h) sin(n pi / (2 M)))^2 (the eigenfrequency PEC cavity
# case). Over the interior rows sum sin^2 = N / 2 and sum sin^4 = 3 N / 8 exactly (m != N / 2), so V_Kerr = L (sum E^2
# dA)^2 / sum E^4 dA = (4 / 9) a b L with a = N h, b = M h, and the self-Kerr rate is K = -hbar omega^2 C0 n2 / (eps_r
# V_Kerr) for every mode (closed form, any mesh). The cross-Kerr and chi2 sums are checked against the same sampled
# sines built here (numpy, independent of the solver): K_12 = -(8 eps0^2 C0 / hbar) c_1^2 c_2^2 L eps_r n2 sum E_1^2
# E_2^2 dA, hbar g = -2 eps0 c_p c_s^2 L d33 sum E_p E_s^2 dA, c_m^2 = hbar omega_m / (4 U'_m L), U'_m = eps0 / 2 eps_r
# sum E_m^2 dA (the field scale cancels).
_BOX_CELL = 40e-9                              # m
_BOX_LENGTH = 1e-6                             # m, out-of-plane length L
_KERR_BOX_CELLS = (51, 31)                     # N = 50, M = 30: 2.0 x 1.2 um
_KERR_BOX_EPS_R = 2.0
_KERR_BOX_N2 = 1e-18                           # m^2/W
_KERR_BOX_TARGET = (2, 1)                      # (m, n) of the target wavelength
# N = 40, M = 28: 1.6 x 1.12 um, b / a = 0.7: (3, 1) is 5 % off 2 x (1, 1); its neighbours (1, 2) and (2, 2) (2 x (1, 1)
# in the continuum, but its overlap with (1, 1)^2 is 0 by parity) lie 9 % / 5 % away
_CHI2_BOX_CELLS = (41, 29)
_CHI2_BOX_D33 = 20e-12                         # m/V
_CHI2_SIGNAL, _CHI2_PUMP = (1, 1), (3, 1)
_NONLINEAR_BOX_RESONANCES = 3
_NONLINEAR_FEATURE = 'coupling'
_FUND, _PUMP = 'fund', 'pump'
_NONLINEAR_TOLERANCES = {
    # the eigenfrequency PEC cavity case's omega tolerance (ARPACK floor of the mode identification)
    'frequency closed form': 1e-8,
    # products of 3-4 eigenvectors converged to machine precision (kept mode fields skip the E2 polish) and O(1e3)-row
    # sums: round-off ~1e-13; a factor 2, a missing conjugate or a wrong energy is O(1)
    'self_kerr closed form': 1e-8,
    'cross_kerr sampled sines': 1e-8,
    'coupling_rate sampled sines': 1e-8,
    'coupling_phase real overlap': 1e-6,       # deg: both fields real up to round-off (0 or 180)
    'frequency_mismatch wiring': 1e-12,        # relative to the pump frequency: f_p - 2 f_s of the same table
}
# threshold identity: linewidth overrides (the lossless box has no decay of its own), in Hz
_THRESHOLD_LINEWIDTHS = {'linewidth': 1.0e9, 'external_linewidth': 0.6e9, 'partner_linewidth': 2.0e9,
                         'partner_external_linewidth': 1.5e9}
_THRESHOLD_TOLERANCE = 1e-12                   # arithmetic on the table's own numbers


def _box_omega(mode, cells, eps_r):
    """Discrete closed-form omega [rad/s] of sine mode (m, n) in an ez PEC box of `cells` cells of _BOX_CELL."""
    (m, n), (count_x, count_y) = mode, (cells[0] - 1, cells[1] - 1)
    k_x = 2.0 / _BOX_CELL * math.sin(m * math.pi / (2.0 * count_x))
    k_y = 2.0 / _BOX_CELL * math.sin(n * math.pi / (2.0 * count_y))
    return C0 * math.hypot(k_x, k_y) / math.sqrt(eps_r)


def _box_identify(omega, cells, eps_r):
    """((m, n), relative distance) of the sine mode whose closed-form omega is nearest omega."""
    modes = [(m, n) for m in range(1, cells[0] - 1) for n in range(1, cells[1] - 1)]
    mode = min(modes, key=lambda candidate: abs(_box_omega(candidate, cells, eps_r) - omega))
    return mode, abs(_box_omega(mode, cells, eps_r) / omega - 1.0)


def _box_field(mode, cells):
    """float64 (nx, ny) sampled sine of mode (m, n) on the cell centres (0 in the outermost cells)."""
    (m, n), (count_x, count_y) = mode, (cells[0] - 1, cells[1] - 1)
    return np.outer(np.sin(np.pi * m * np.arange(cells[0]) / count_x),
                    np.sin(np.pi * n * np.arange(cells[1]) / count_y))


def _box_scale(field, omega, eps_r):
    """c = sqrt(hbar omega / (4 U' L)) of a sampled field, U' = eps0 / 2 eps_r sum E^2 h^2."""
    energy = 0.5 * EPS0 * eps_r * float(np.sum(field ** 2)) * _BOX_CELL ** 2
    return math.sqrt(HBAR * omega / (4.0 * energy * _BOX_LENGTH))


def _box_spec(title, cells, eps_r, physics):
    """ez PEC box (no PML) of `cells` uniform cells, eps_r on 'all', with `physics` [(name, wavelength, features)]."""
    settings = {f'bc_{face}': 'pec' for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')}
    materials = ([MaterialSpec('fill', properties={'eps_r': eps_r}, selection=['all'])] if eps_r != 1.0 else [])
    return ModelSpec(
        title=title,
        domain=DomainSpec(size_x=cells[0] * _BOX_CELL, size_y=cells[1] * _BOX_CELL),
        materials=materials,
        physics=[PhysicsSpec(name, 'em_fdfd_ez', settings=dict(settings, wavelength=wavelength), features=features)
                 for name, wavelength, features in physics],
        mesh=MeshSpec(mode='uniform', dx=_BOX_CELL),
        study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': _NONLINEAR_BOX_RESONANCES}))


def _box_wavelength(mode, cells, eps_r):
    return 2.0 * math.pi * C0 / _box_omega(mode, cells, eps_r)


def _kerr_box_specs():
    feature = FeatureSpec(_NONLINEAR_FEATURE, 'nonlinear_mode_coupling', selection=['all'], params={
        'process': 'kerr', 'optical_mode': 1, 'partner_mode': 2, 'n2': _KERR_BOX_N2, 'length': _BOX_LENGTH})
    wavelength = _box_wavelength(_KERR_BOX_TARGET, _KERR_BOX_CELLS, _KERR_BOX_EPS_R)
    return cpu_specs({'kerr': _box_spec('em_fdfd_ez nonlinear coupling: Kerr rates of a PEC box', _KERR_BOX_CELLS,
                                        _KERR_BOX_EPS_R, [(_FUND, wavelength, [feature])])})


def _check_kerr_box(results_by_name):
    row = _rows(results_by_name['kerr'], _FUND, _NONLINEAR_FEATURE)[0]
    cells, eps_r = _KERR_BOX_CELLS, _KERR_BOX_EPS_R
    volume = 4.0 / 9.0 * (cells[0] - 1) * (cells[1] - 1) * _BOX_CELL ** 2 * _BOX_LENGTH
    errors, modes, omegas = {'frequency closed form': 0.0}, [], []
    for column in ('frequency', 'partner_frequency'):
        omega = 2.0 * math.pi * float(row[column])
        mode, distance = _box_identify(omega, cells, eps_r)
        errors['frequency closed form'] = max(errors['frequency closed form'], distance)
        modes.append(mode)
        omegas.append(omega)
    errors['self_kerr closed form'] = max(
        abs(float(row[column]) / (-HBAR * omega ** 2 * C0 * _KERR_BOX_N2 / (eps_r * volume) / (2.0 * math.pi)) - 1.0)
        for column, omega in zip(('self_kerr', 'partner_self_kerr'), omegas))
    first, second = (_box_field(mode, cells) for mode in modes)
    scales = [_box_scale(field, omega, eps_r) for field, omega in zip((first, second), omegas)]
    cross = (-8.0 * EPS0 ** 2 * C0 / HBAR * scales[0] ** 2 * scales[1] ** 2 * _BOX_LENGTH * eps_r * _KERR_BOX_N2
             * float(np.sum(first ** 2 * second ** 2)) * _BOX_CELL ** 2)
    errors['cross_kerr sampled sines'] = abs(float(row['cross_kerr']) / (cross / (2.0 * math.pi)) - 1.0)
    details = {'modes': [list(mode) for mode in modes], 'self_kerr': float(row['self_kerr']),
               'partner_self_kerr': float(row['partner_self_kerr']), 'cross_kerr': float(row['cross_kerr']),
               'cross_kerr_expected': cross / (2.0 * math.pi), 'kerr_volume': volume}
    return tolerance_units_result(errors, {item: _NONLINEAR_TOLERANCES[item] for item in errors}, details)


def _chi2_box_spec():
    """The chi2 box with the linewidth overrides of the threshold identity."""
    params = {'process': 'chi2_degenerate', 'optical_mode': 1, 'partner_physics': _PUMP, 'partner_mode': 1,
              'd33': _CHI2_BOX_D33, 'length': _BOX_LENGTH, **_THRESHOLD_LINEWIDTHS}
    feature = FeatureSpec(_NONLINEAR_FEATURE, 'nonlinear_mode_coupling', selection=['all'], params=params)
    cells = _CHI2_BOX_CELLS
    return _box_spec('em_fdfd_ez nonlinear coupling: chi2 rate of two PEC box modes', cells, 1.0,
                     [(_FUND, _box_wavelength(_CHI2_SIGNAL, cells, 1.0), [feature]),
                      (_PUMP, _box_wavelength(_CHI2_PUMP, cells, 1.0), [])])


def _check_chi2_box(results_by_name):
    row = _rows(results_by_name['chi2'], _FUND, _NONLINEAR_FEATURE)[0]
    cells = _CHI2_BOX_CELLS
    omega_s, omega_p = (2.0 * math.pi * float(row[column]) for column in ('frequency', 'partner_frequency'))
    errors = {'frequency closed form': max(abs(omega / _box_omega(mode, cells, 1.0) - 1.0) for omega, mode in
                                           ((omega_s, _CHI2_SIGNAL), (omega_p, _CHI2_PUMP)))}
    signal, pump = _box_field(_CHI2_SIGNAL, cells), _box_field(_CHI2_PUMP, cells)
    overlap = float(np.sum(pump * signal ** 2)) * _BOX_CELL ** 2
    coupling = (2.0 * EPS0 * _box_scale(pump, omega_p, 1.0) * _box_scale(signal, omega_s, 1.0) ** 2 * _BOX_LENGTH
                * _CHI2_BOX_D33 * abs(overlap) / HBAR)
    errors['coupling_rate sampled sines'] = abs(float(row['coupling_rate']) / (coupling / (2.0 * math.pi)) - 1.0)
    phase = abs(float(row['coupling_phase']))
    errors['coupling_phase real overlap'] = min(phase, abs(180.0 - phase))
    errors['frequency_mismatch wiring'] = (abs(float(row['frequency_mismatch']) - (float(row['partner_frequency'])
                                                                                   - 2.0 * float(row['frequency'])))
                                           / float(row['partner_frequency']))
    tolerances = {item: _NONLINEAR_TOLERANCES[item] for item in errors}
    details = {'coupling_rate': float(row['coupling_rate']), 'expected': coupling / (2.0 * math.pi),
               'coupling_phase': float(row['coupling_phase']), 'frequency_mismatch': float(row['frequency_mismatch']),
               'columns': list(row)}
    threshold_errors, details['threshold'] = _threshold_errors(row)
    errors.update(threshold_errors)
    tolerances.update(dict.fromkeys(threshold_errors, _THRESHOLD_TOLERANCE))
    return tolerance_units_result(errors, tolerances, details)


def _threshold_errors(row):
    """(errors, details) of threshold_power and shg_efficiency of a coupling table row vs their formulas."""
    for column in ('threshold_power', 'shg_efficiency'):
        if column not in row:
            raise ValueError(f"threshold: column '{column}' missing from the table (columns {list(row)})")
    kappa = {name: 2.0 * math.pi * value for name, value in _THRESHOLD_LINEWIDTHS.items()}
    coupling = 2.0 * math.pi * float(row['coupling_rate'])
    omega_s, omega_p = (2.0 * math.pi * float(row[column]) for column in ('frequency', 'partner_frequency'))
    threshold = (HBAR * omega_p * kappa['partner_linewidth'] ** 2 * kappa['linewidth'] ** 2
                 / (64.0 * coupling ** 2 * kappa['partner_external_linewidth']))
    identity = (omega_p * kappa['external_linewidth'] / (omega_s * kappa['linewidth'])) ** 2
    product = float(row['shg_efficiency']) * float(row['threshold_power'])
    errors = {'threshold formula': abs(float(row['threshold_power']) / threshold - 1.0),
              'eta_SHG x P_th identity': abs(product / identity - 1.0)}
    details = {'threshold_power': float(row['threshold_power']), 'shg_efficiency': float(row['shg_efficiency']),
               'product': product, 'identity': identity}
    return errors, details


# ---- squeezing_transfer through a lossy section of a y-periodic strip (plane wave, ez) ----
# A one-sided plane-wave mode_source (cell 20) launches through a lossy section (cells 60-160: eps_r 1, sigma_e) to a
# mode_monitor (cell 180); the section's continuum transmission is the Airy slab T = |(1 - r^2) e^{-j delta} / (1 - r^2
# e^{-2 j delta})|^2, r = (1 - n) / (1 + n), delta = k0 n d, n = sqrt(1 - j sigma_e / (omega eps0)) (T ~ 0.5 at 1.55
# um). The output variances must be eta V + (1 - eta) (eta = the reported transmission x detector_efficiency) for both
# quadratures, a pure state's antisqueezing taken = its squeezing.
_TRANSFER_SIGMA_E = 900.0                      # S/m
_TRANSFER_SECTION = (60, 160)                  # x cells [start, stop)
_TRANSFER_MONITOR_X = 180.5 * _WAVE_CELL       # m, monitor line in cell 180
_TRANSFER_INPUTS = {'mixed': {'squeezing_db': 10.0, 'antisqueezing_db': 13.0, 'detector_efficiency': 0.9},
                    'pure': {'source': 'source', 'monitor': 'detector', 'squeezing_db': 6.0,
                             'detector_efficiency': 1.0}}
_TRANSFER_TOLERANCES = {
    'transmission closed form': 3e-3,          # the stored_photons plane-wave grid: (k h)^2 / 24 and the CPML
    'efficiency wiring': 1e-12,
    'output dB': 1e-9,                         # dB, the loss channel on the reported transmission (round-off)
}


def _transfer_specs():
    size_x, size_y = (count * _WAVE_CELL for count in _WAVE_CELLS)
    start, stop = (count * _WAVE_CELL for count in _TRANSFER_SECTION)
    settings = dict(PERIODIC_Y)
    settings['wavelength'] = _WAVE_WAVELENGTHS[1]
    features = [FeatureSpec('source', 'mode_source', params={'power': _WAVE_POWER, 'mode_number': 1,
                                                             'direction': 'positive'}, selection=['source_line']),
                FeatureSpec('detector', 'mode_monitor', params={'mode_number': 1}, selection=['monitor_line'])]
    features += [FeatureSpec(name, 'squeezing_transfer', params=dict(params))
                 for name, params in _TRANSFER_INPUTS.items()]
    spec = ModelSpec(
        title='em_fdfd_ez squeezing transfer: lossy section',
        domain=DomainSpec(size_x=size_x, size_y=size_y),
        geometry=[vertical_line('source_line', _WAVE_SOURCE_X, 0.0, size_y),
                  vertical_line('monitor_line', _TRANSFER_MONITOR_X, 0.0, size_y),
                  GeometrySpec('section', 'rectangle', {'x0': start, 'y0': 0.0, 'x1': stop, 'y1': size_y})],
        materials=[MaterialSpec('absorber', properties={'eps_r': 1.0, 'sigma_e': _TRANSFER_SIGMA_E},
                                selection=['section'])],
        physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_ez', settings=settings, features=features)],
        mesh=MeshSpec(mode='uniform', dx=_WAVE_CELL),
        study=StudySpec(type=FREQUENCY_DOMAIN_STUDY, settings={'wavelengths': list(_WAVE_WAVELENGTHS)}))
    return cpu_specs({'section': spec})


def _section_transmission(wavelength):
    """Airy power transmission of the lossy section at a vacuum wavelength [m] (header)."""
    omega = 2.0 * math.pi * C0 / wavelength
    index = cmath.sqrt(1.0 - 1j * _TRANSFER_SIGMA_E / (omega * EPS0))
    reflection = (1.0 - index) / (1.0 + index)
    delta = omega / C0 * index * (_TRANSFER_SECTION[1] - _TRANSFER_SECTION[0]) * _WAVE_CELL
    return abs((1.0 - reflection ** 2) * cmath.exp(-1j * delta) / (1.0 - reflection ** 2 * cmath.exp(-2j * delta))) ** 2


def _check_transfer(results_by_name):
    results = results_by_name['section']
    errors = dict.fromkeys(_TRANSFER_TOLERANCES, 0.0)
    details = {}
    for name, inputs in _TRANSFER_INPUTS.items():
        result = results.result(_PHYSICS, name)
        series = result['series']
        wavelengths = np.asarray(result['x'], dtype=np.float64)
        transmission = np.asarray(series['transmission'], dtype=np.float64)
        expected = np.array([_section_transmission(wavelength) for wavelength in wavelengths])
        errors['transmission closed form'] = max(errors['transmission closed form'],
                                                 float(np.max(np.abs(transmission / expected - 1.0))))
        eta = transmission * inputs['detector_efficiency']
        errors['efficiency wiring'] = max(errors['efficiency wiring'],
                                          float(np.max(np.abs(np.asarray(series['efficiency']) / eta - 1.0))))
        squeezing = inputs['squeezing_db']
        antisqueezing = inputs.get('antisqueezing_db') or squeezing
        for column, input_db in (('squeezing_db', -squeezing), ('antisqueezing_db', antisqueezing)):
            output = 10.0 * np.log10(eta * 10.0 ** (input_db / 10.0) + 1.0 - eta)
            errors['output dB'] = max(errors['output dB'],
                                      float(np.max(np.abs(np.asarray(series[column], dtype=np.float64) - output))))
        details[name] = {'wavelength': float_list(wavelengths), 'transmission': float_list(transmission),
                         'expected_transmission': float_list(expected),
                         'squeezing_db': float_list(series['squeezing_db']),
                         'antisqueezing_db': float_list(series['antisqueezing_db'])}
    return tolerance_units_result(errors, dict(_TRANSFER_TOLERANCES), details)


# ---- parametric_source (quantum_noise study): the leaky slab and the chi2 box ----
# A degenerate source below threshold at pump parameter sigma, detected with efficiency eta_det through a port of
# escape efficiency eta_esc = kappa_port / kappa: S_min(f) = 1 - eta 4 sigma / ((1 + sigma)^2 + (2 f / linewidth)^2)
# and S_max(f) = 1 + eta 4 sigma / ((1 - sigma)^2 + (2 f / linewidth)^2), eta = eta_esc eta_det
# (quantum.dpo_spectrum_reference, exact for the linear model); S_min(0) = 1 - 4 eta sigma / (1 + sigma)^2. With
# pump_power on the chi2 box: sigma = sqrt(P / P_th), P_th the coupling table's threshold for the same rates (the
# source's linewidth overrides equal the coupling's).
_SOURCE = 'squeezer'
_SOURCE_READOUT = 'detector'
_SOURCE_SIGMA = 0.5
_SOURCE_DETECTION = 0.9
_SOURCE_PORT = 'port_right'
_SOURCE_FREQUENCIES = [1e6, 1e11, 1e12, 2.5e12, 5e12, 2e13]   # Hz, around the slab linewidth (~2.4 THz)
# W: below the chi2 box threshold at _THRESHOLD_LINEWIDTHS (~1e-8 W from the continuum overlap: sigma ~ 0.2)
_SOURCE_PUMP_POWER = 5e-10
_SOURCE_TOLERANCES = {
    'spectrum closed form': 1e-9,       # the one-mode linear model vs its closed form: round-off of a 2 x 2 solve
    'zero frequency': 1e-9,             # S_min at 1 MHz vs S_min(0): (2 f / linewidth)^2 ~ 1e-12 plus round-off
    'squeezed angle': 1e-6,             # deg, | |optimal_angle| - 90 |: the P quadrature of the gain frame
    'threshold identity': 1e-12,        # source threshold_power vs the table's: the same formula on the same rates
    'pump parameter': 1e-12,            # sigma vs sqrt(P / P_th): arithmetic
}


def _source_spec(base, features, physics=_PHYSICS):
    """base (a ModelSpec) under the quantum_noise study at _SOURCE_FREQUENCIES with `features` added to `physics`."""
    spec = base
    spec.study = StudySpec(type=QUANTUM_NOISE_STUDY, settings={'n_optical_resonances': _N_RESONANCES,
                                                               'frequencies': list(_SOURCE_FREQUENCIES)})
    owner = next(item for item in spec.physics if item.name == physics)
    owner.features = list(owner.features) + list(features)
    return spec


def _slab_source_spec():
    """The lossless leaky slab with a degenerate parametric_source (pump parameter, port_right) and its readout."""
    return _source_spec(_slab_spec(False), [
        FeatureSpec(_SOURCE, 'parametric_source', params={
            'process': 'degenerate', 'pump': 'pump_parameter', 'pump_parameter': _SOURCE_SIGMA, 'optical_mode': 1,
            'port': _SOURCE_PORT, 'readout': _SOURCE_READOUT}),
        FeatureSpec(_SOURCE_READOUT, 'quantum_readout', params={
            'port': _SOURCE_PORT, 'detection_efficiency': _SOURCE_DETECTION, 'quadrature': 'optimal',
            'quadrature_angle': 90.0})])


def _box_source_spec():
    """The chi2 box (threshold linewidths) with a degenerate pump_power source on its coupling (external port)."""
    spec = _source_spec(_chi2_box_spec(), [FeatureSpec(_SOURCE, 'parametric_source', params={
        'process': 'degenerate', 'pump': 'pump_power', 'coupling': _NONLINEAR_FEATURE,
        'pump_power': _SOURCE_PUMP_POWER, 'optical_mode': 1, 'port': '',
        'linewidth': _THRESHOLD_LINEWIDTHS['linewidth'],
        'external_linewidth': _THRESHOLD_LINEWIDTHS['external_linewidth']})], _FUND)
    spec.study.settings['n_optical_resonances'] = _NONLINEAR_BOX_RESONANCES
    return spec


def _source_specs():
    return cpu_specs({'slab': _slab_source_spec(), 'box': _box_source_spec()})


def _check_source(results_by_name):
    from ...quantum import dpo_spectrum_reference
    errors, details = {}, {}

    def add(item, value):
        errors[item] = max(errors.get(item, 0.0), float(value))

    def spectra(run, source, sigma, eta):
        frequencies = np.asarray(source['x'], dtype=np.float64)
        for key, quadrature in (('squeezed_noise', 'squeezed'), ('antisqueezed_noise', 'antisqueezed')):
            reference = dpo_spectrum_reference(frequencies, source['linewidth'], sigma, eta, quadrature)
            add('spectrum closed form', np.max(np.abs(np.asarray(source['series'][key]) / reference - 1.0)))
        angles = np.abs(np.asarray(source['series']['optimal_angle'], dtype=np.float64))
        add('squeezed angle', np.max(np.abs(angles - 90.0)))
        details[run] = {key: source[key] for key in ('pump_parameter', 'threshold_power', 'escape_efficiency',
                                                     'total_efficiency', 'linewidth', 'best_squeezing_db')}

    slab = results_by_name['slab']
    source, readout = slab.result(_PHYSICS, _SOURCE), slab.result(_PHYSICS, _SOURCE_READOUT)
    eta = source['escape_efficiency'] * _SOURCE_DETECTION
    spectra('slab', source, _SOURCE_SIGMA, eta)
    add('zero frequency', abs(float(np.asarray(source['series']['squeezed_noise'])[0])
                              - (1.0 - 4.0 * eta * _SOURCE_SIGMA / (1.0 + _SOURCE_SIGMA) ** 2)))
    wiring = {
        'readout is the source minimum': bool(np.array_equal(np.asarray(readout['series']['output_noise']),
                                                             np.asarray(source['series']['squeezed_noise']))),
        'readout names its source': readout.get('source') == _SOURCE,
        'total efficiency': source['total_efficiency'] == eta,
        'escape near one half': 0.3 < source['escape_efficiency'] < 0.7,
        'summary entry': any(entry.get('feature') == _SOURCE and entry.get('best_squeezing_db')
                             == source['best_squeezing_db'] for entry in slab.summary()['quantum']['parametric']),
        'conservation numbers': (source['uncertainty_margin'] >= -1e-9 and source['commutator_residual'] < 1e-9
                                 and source['output_commutator_error'] < 1e-9)}
    box = results_by_name['box'].result(_FUND, _SOURCE)
    table = _rows(results_by_name['box'], _FUND, _NONLINEAR_FEATURE)[0]
    sigma = math.sqrt(_SOURCE_PUMP_POWER / float(table['threshold_power']))
    add('threshold identity', abs(box['threshold_power'] / float(table['threshold_power']) - 1.0))
    add('pump parameter', abs(box['pump_parameter'] / sigma - 1.0))
    spectra('box', box, box['pump_parameter'], box['escape_efficiency'])
    wiring['box escape is the overrides'] = abs(box['escape_efficiency'] - 0.6) < 1e-12
    wiring['box below threshold'] = 0.0 < box['pump_parameter'] < 1.0
    errors.update({f'wiring: {name}': 0.0 if passed else math.inf for name, passed in wiring.items()})
    tolerances = {item: _SOURCE_TOLERANCES.get(item, 1.0) for item in errors}
    details['wiring'] = wiring
    return tolerance_units_result(errors, tolerances, details)


def _source_issue(issues, text, feature=_SOURCE):
    return any(issue.level == 'error' and tuple(issue.path) == ('feature', _PHYSICS, feature) and text in issue.message
               for issue in issues)


def _check_source_validation(results_by_name):
    """The slab source spec (optical only, the readout named by the source, no cavity_drive) validates without errors;
    kerr_pair, kerr with a pump parameter, a pump parameter at threshold, a port-less source without
    external_linewidth, an unknown readout, pump_power without a coupling, a cavity_drive on the source's resonance
    and two sources naming one readout are errors at the source."""
    import copy

    from ...model.schema import get_registry
    from ...model.selftest_helpers import SubChecks
    from ...model.validate import validate
    registry, checks = get_registry(), SubChecks()
    base = _slab_source_spec()
    errors = [issue.message for issue in validate(base, registry) if issue.level == 'error']
    checks.add('source_spec_valid', not errors, value=errors)

    def variant(params=None, extra=()):
        spec = copy.deepcopy(base)
        owner = next(item for item in spec.physics if item.name == _PHYSICS)
        next(item for item in owner.features if item.name == _SOURCE).params.update(params or {})
        owner.features = list(owner.features) + list(extra)
        return validate(spec, registry)

    for name, params, text in (
            ('kerr_pair_refused', {'process': 'kerr_pair'}, 'kerr_pair is not supported'),
            ('kerr_needs_pump_power', {'process': 'kerr'}, 'no oscillation threshold'),
            ('pump_parameter_at_threshold', {'pump_parameter': 1.0}, 'at or above the oscillation threshold'),
            ('portless_needs_external', {'port': ''}, 'no solved port'),
            ('unknown_readout', {'readout': 'nowhere'}, 'is no enabled quantum_readout'),
            ('pump_power_needs_coupling', {'pump': 'pump_power'}, 'needs one enabled chi2_degenerate')):
        checks.add(name, _source_issue(variant(params), text))
    drive = FeatureSpec('drive', 'cavity_drive', params={'port': 'port_left', 'optical_mode': 1, 'power': 1e-6})
    checks.add('drive_on_source_resonance', _source_issue(variant(extra=[drive]), 'drives the same resonance'))
    twin = FeatureSpec('twin', 'parametric_source', params={'process': 'degenerate', 'pump_parameter': 0.3,
                                                            'optical_mode': 2, 'port': _SOURCE_PORT,
                                                            'readout': _SOURCE_READOUT})
    checks.add('readout_named_twice', _source_issue(variant(extra=[twin]), 'also named by'))
    return checks.result()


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
                    '= the worst item in tolerance units, tolerance 1.',
        specs=_cavity_specs,
        check=_check_cavity),
    SelfTestCase(
        name='em_fdfd_loss_budget_leaky_slab',
        label='EM FDFD: loss budget of a leaky Fabry-Perot slab',
        description='eigenfrequency study (3 resonances near 1.55 um) of a y-periodic em_fdfd_ez strip (normal '
                    f'incidence): a slab of index {_SLAB_INDEX:g}, {_SLAB_CELLS} cells of {_SLAB_CELL * 1e9:g} nm '
                    f'(d = 6.64 um, order 30 at 1549.3 nm, Q ~ 80) between {_AIR_CELLS}-cell air gaps and x CPMLs. '
                    "Run 'lossless' with two mode_monitor ports (plane waves) one cell inside the interior window "
                    'rows: linewidth vs the closed form within 5e-3 (the CPML reflection): the discrete Yee twin of the '
                    'Fabry-Perot condition, e^{2 j K (N - 1)} = rho^2 with 2 sin(K / 2) = n omega h / c per medium and '
                    'the cell-interface reflection rho = (e^{-jK} - e^{-jK_air}) / (e^{-jK_air} - e^{jK}), solved in '
                    'the complex omega per row (the continuum (2 c / (n d)) ln((n + 1) / (n - 1)) lies ~1.7 % above '
                    'it at 22 cells per wavelength), |linewidth_absorption| / linewidth <= 1e-9, |linewidth_out / '
                    'linewidth - 1| <= '
                    '1e-6, |escape_efficiency - 1| <= 5e-3 and |escape:<port> - 0.5| <= 5e-3 (the ports see the '
                    'outgoing leaky wave one cell after the window boundary: exp(-kappa h / c) ~ 1 - 1e-3, plus the '
                    "port projection of the complex-k wave on the target-omega mode). Run 'lossy': eps_r (1 - j "
                    f'rho), rho ~ {_SLAB_RHO:g}, in every material (CPML cells too: r is unchanged; sigma_e kept to '
                    '18 significant bits so the float32 material arrays hold it exactly), no ports: '
                    'linewidth_absorption = rho (f - linewidth^2 / (4 f)) to 1e-9 (the exact mass term of a uniform '
                    'loss tangent for the solved omega) and linewidth_radiation vs the lossless discrete closed form '
                    'within 5e-3 (the eigenvector is the lossless one: O(rho / Q) plus the CPML); budget_residual <= '
                    '1e-6 in both runs. measured = error = the worst item in tolerance units, tolerance 1.',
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
                    'units, tolerance 1.',
        specs=_wave_specs,
        check=_check_wave),
    SelfTestCase(
        name='em_fdfd_bor_loss_budget_microdisk',
        label='EM BOR: loss budget of the microdisk whispering-gallery modes',
        description=f'The microdisk_bor_eigenmodes template (em_fdfd_bor, m = 15) at {_BOR_CELL * 1e9:g} nm cells on '
                    f'{_BOR_DOMAIN[0] * 1e6:g} x {_BOR_DOMAIN[1] * 1e6:g} um, {_BOR_RESONANCES} resonances, with a '
                    'loss_budget, cpu: per row budget_residual <= 1e-3 (the conservation tolerance; ~ ARPACK vector '
                    'error x 2 Q), linewidth = 2 frequency_imag of the resonance_table row of the same solve '
                    'to 1e-12 (wiring and '
                    'the merged numbering), |linewidth_absorption| / linewidth <= 1e-6 (lossless silicon: the '
                    'identity gives round-off; all decay is radiation into the PML). measured = error = the worst '
                    'item in tolerance units, tolerance 1.',
        specs=_bor_specs,
        check=_check_bor),
    SelfTestCase(
        name='em_fdfd_bor_loss_budget_triangles',
        label='EM BOR: loss budget of a lossy cavity on triangles',
        description='A PEC cylinder of 1 um radius and height filled with a lossy material (em_fdfd_bor, m = 1, quadratic '
                    f'triangles of {_FILLED_H * 1e9:g} nm), two resonances: the absorption of the loss_budget is the whole '
                    'linewidth, nothing is radiated, and Q = Re(eps^-1/2) / (2 Im(eps^-1/2)) at the target frequency, each '
                    'to 1e-6 (the same quadrature as the mass matrix: no mesh error). measured = error = the worst item in '
                    'tolerance units, tolerance 1.',
        specs=_filled_specs,
        check=_check_filled),
    SelfTestCase(
        name='em_modes_ring_loss_budget',
        label='EM modes: ring loss budget of a lossy strip',
        description='The strip_waveguide_modes template (em_modes, mode_analysis) with one mode on a '
                    f'{_MODES_DOMAIN[0] * 1e6:g} x {_MODES_DOMAIN[1] * 1e6:g} um window, group_index on, sigma_e '
                    f'{_MODES_SIGMA_E:g} S/m in the silicon core and a loss_budget (external_linewidth '
                    f'{_MODES_EXTERNAL:g} Hz, first mode): linewidth - external = -2 n_eff_imag f / n_group of the '
                    'mode_table row to 1e-9 (kappa_0 = -2 Im(beta) c / n_group, wiring), linewidth_ports = '
                    'external_linewidth to 1e-12, and |linewidth_radiation| / (linewidth - external) <= 2e-2: a '
                    'straight guided mode loses by absorption only, so the power-theorem absorption omega eps0 sum '
                    'Im(eps) |E|^2 dA / (4 P) over the solve\'s E points must carry the eigenvalue\'s Im(beta) (the '
                    'discrete Poynting identity of the projected Yee cell holds to first order at interfaces). '
                    'measured = error = the worst item in tolerance units, tolerance 1.',
        specs=_modes_specs,
        check=_check_modes),
    SelfTestCase(
        name='em_fdfd_nonlinear_kerr_box',
        label='EM FDFD: Kerr rates of PEC box modes',
        description='eigenfrequency study (3 resonances near the (2, 1) mode) of an em_fdfd_ez PEC box (no PML), '
                    f'{_KERR_BOX_CELLS[0]} x {_KERR_BOX_CELLS[1]} cells of {_BOX_CELL * 1e9:g} nm filled with eps_r '
                    f"{_KERR_BOX_EPS_R:g}, with a nonlinear_mode_coupling (process kerr on 'all', optical_mode 1, "
                    f'partner_mode 2, n2 {_KERR_BOX_N2:g} m^2/W, length {_BOX_LENGTH:g} m). Every mode is exactly '
                    'a sampled sine, so V_Kerr = (4 / 9) a b L (a = (nx - 1) h, b = (ny - 1) h) and self_kerr = '
                    '-hbar omega^2 C0 n2 / (eps_r V_Kerr) / (2 pi) in closed form for both modes (pins the photon '
                    'normalisation hbar omega / (4 U\' L) with U\' the eps-weighted energy, n0^2 = Re eps, the '
                    '(2 |E|^4 + |E.E|^2) / 3 tensor factor and the 1 / L scaling); cross_kerr against -(8 eps0^2 C0 '
                    '/ hbar) c_1^2 c_2^2 L eps_r n2 sum E_1^2 E_2^2 dA of the sampled sines identified by frequency '
                    '(their closed-form omega within 1e-8, the eigenfrequency case tolerance). Relative tolerance '
                    '1e-8 for the rates: kept mode fields are machine-precision eigenvectors (no E2 polish), '
                    'round-off of ~1e3-row sums is ~1e-13, while a factor-2 or normalisation error is O(1). '
                    'measured = error = the worst item in tolerance units, tolerance 1.',
        specs=_kerr_box_specs,
        check=_check_kerr_box),
    SelfTestCase(
        name='em_fdfd_nonlinear_chi2_box',
        label='EM FDFD: chi2 coupling, threshold and SHG efficiency of two PEC box modes',
        description='eigenfrequency study of two em_fdfd_ez physics on one vacuum PEC box (no PML), '
                    f'{_CHI2_BOX_CELLS[0]} x {_CHI2_BOX_CELLS[1]} cells of {_BOX_CELL * 1e9:g} nm (b / a = 0.7): '
                    "'fund' targets the (1, 1) sine mode, 'pump' the (3, 1) mode (5 % from 2 x (1, 1)); a "
                    "nonlinear_mode_coupling on 'fund' (chi2_degenerate on 'all', partner_physics 'pump', d33 "
                    f'{_CHI2_BOX_D33 * 1e12:g} pm/V, length {_BOX_LENGTH:g} m). Known overlap: both modes are sampled '
                    'sines, so |g| = 2 eps0 c_p c_s^2 L d33 |sum E_p E_s^2 dA| / hbar from the sines built in the '
                    'check (continuum: the x factor int sin(3 t) sin^2(t) dt = -4/15, the y factor int sin^3(t) dt = '
                    '4/3 over (0, pi), up to the discrete-sum corrections ~(pi / 2N)^4) to 1e-8 relative; '
                    'coupling_phase 0 or 180 deg (real overlap) to 1e-6 deg; both frequencies vs the closed form to '
                    '1e-8; frequency_mismatch = partner_frequency - 2 frequency to 1e-12 of the pump frequency. '
                    'With linewidth overrides (linewidth 1 GHz, external_linewidth 0.6 GHz, partner_linewidth 2 GHz, '
                    'partner_external_linewidth 1.5 GHz: the lossless box has no decay of its own) '
                    'threshold_power must equal hbar omega_p kappa_p^2 '
                    'kappa_s^2 / (64 |g|^2 kappa_pe) from the table\'s own coupling_rate and frequencies, and '
                    'shg_efficiency x threshold_power = (omega_p kappa_se / (omega_s kappa_s))^2 (doubly resonant SHG '
                    'with the same g, the quantum convention H = hbar g (a_p a_s^dag^2 + h.c.) seen from the '
                    f'classical side), both to {_THRESHOLD_TOLERANCE:g} relative (arithmetic on the table: any '
                    'factor-2, Hz / rad/s or '
                    'external / total mix-up is O(1)). measured = error = the worst item in tolerance units, '
                    'tolerance 1.',
        specs=lambda: cpu_specs({'chi2': _chi2_box_spec()}),
        check=_check_chi2_box),
    SelfTestCase(
        name='em_fdfd_squeezing_transfer_lossy_section',
        label='EM FDFD: squeezing transfer through a lossy section',
        description='frequency_domain study (1.5, 1.55, 1.6 um) of a y-periodic em_fdfd_ez strip (200 x 6 cells of '
                    f'{_WAVE_CELL * 1e9:g} nm, x CPMLs): a plane-wave mode_source (cell 20, +x) through a lossy '
                    f'section (cells {_TRANSFER_SECTION[0]}-{_TRANSFER_SECTION[1]}, eps_r 1, sigma_e '
                    f'{_TRANSFER_SIGMA_E:g} S/m, T ~ 0.5) to a mode_monitor (cell 180); two squeezing_transfer '
                    "features: 'mixed' (source / monitor '' = the only ones, 10 dB squeezing, 13 dB antisqueezing, "
                    "detector_efficiency 0.9) and 'pure' (named source / monitor, 6 dB, antisqueezing 0 = pure, "
                    'detector 1). transmission vs the continuum Airy slab |(1 - r^2) e^{-j delta} / (1 - r^2 '
                    'e^{-2 j delta})|^2 within 3e-3 ((k h)^2 / 24 and the CPML, as the stored_photons case); '
                    'efficiency = transmission x detector_efficiency to 1e-12; squeezing_db / antisqueezing_db = 10 '
                    'log10(eta V + 1 - eta) of V = 10^(-sq / 10) / 10^(anti / 10) on the reported transmission to '
                    '1e-9 dB. measured = error = the worst item in tolerance units, tolerance 1.',
        specs=_transfer_specs,
        check=_check_transfer),
    SelfTestCase(
        name='em_fdfd_parametric_source',
        label='EM FDFD: parametric source on the leaky slab and the chi2 box',
        description='quantum_noise study (analysis frequencies 1 MHz to 20 THz). Run slab: the lossless leaky slab of '
                    'em_fdfd_loss_budget_leaky_slab with a degenerate parametric_source (pump_parameter '
                    f"{_SOURCE_SIGMA:g}, resonance 1, port '{_SOURCE_PORT}') read by a quantum_readout (optimal "
                    f'quadrature, detection efficiency {_SOURCE_DETECTION:g}): squeezed / antisqueezed noise vs the '
                    'closed form 1 -+ eta 4 sigma / ((1 +- sigma)^2 + (2 f / linewidth)^2), eta = the reported escape '
                    'efficiency x the detection efficiency, linewidth the reported one (relative 1e-9: the one-mode '
                    'model is exact, round-off only), S_min at 1 MHz vs 1 - 4 eta sigma / (1 + sigma)^2 (1e-9: (2 f / '
                    'linewidth)^2 ~ 1e-12), optimal angle +-90 deg (the squeezed P quadrature of the gain frame, '
                    '1e-6 deg), the readout result equal to the source minimum and naming it, the summary entry, '
                    'conservation numbers. Run box: the chi2 box of em_fdfd_nonlinear_chi2_box (its '
                    f'linewidth overrides) with a pump_power source ({_SOURCE_PUMP_POWER:g} W, external port of '
                    'the same linewidths): threshold_power = the table threshold_power and pump_parameter = sqrt(P / '
                    'P_th) to 1e-12 (arithmetic on the same rates), the spectra vs the closed form at escape 0.6 '
                    '(1e-9). measured = error = the worst item in tolerance units (wiring items 0 or inf), '
                    'tolerance 1.',
        specs=_source_specs,
        check=_check_source),
    SelfTestCase(
        name='em_fdfd_parametric_source_validation',
        label='EM FDFD: parametric source validation',
        description='Validation only: the slab source spec of em_fdfd_parametric_source (optical only, no '
                    'cavity_drive, its readout named by the source) has no error; errors at the source for kerr_pair '
                    '(no pump-idler cross-Kerr), kerr with a pump parameter, pump_parameter 1 at zero detuning, port '
                    'empty without external_linewidth, an unknown readout, pump_power without a chi2_degenerate '
                    'coupling, a cavity_drive on the source resonance and a second source naming the same readout. '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_source_validation),
)


# ---- template: slab_parametric_squeezer (registered by physics.em.definition) ----
# The em_fdfd_parametric_source slab run (degenerate source at pump parameter 0.5 on resonance 1, homodyne readout of
# port_right at efficiency 0.9) with a log analysis band across the ~2.4 THz linewidth instead of the case's six
# frequencies; examples/em/analytic_quantum_noise_slab_parametric_squeezer.json checks it against the closed form.
SLAB_SQUEEZER_LABEL = 'Slab parametric squeezer'
SLAB_SQUEEZER_DESCRIPTION = (
    'Quantum noise study, optics only: a degenerate parametric_source (pump parameter 0.5, below the oscillation '
    'threshold 1) on the order-30 resonance of a 6.64 um slab of index 3.5 in air (em_fdfd_ez eigen-solve near 1.55 um, '
    'y-periodic strip, loss_budget with two plane-wave ports), its squeezed light detected by a homodyne '
    'quantum_readout at port_right (efficiency 0.9); squeezed and anti-squeezed spectra 100 MHz - 100 THz in '
    'shot-noise units.')


def slab_parametric_squeezer_spec():
    """Template 'slab_parametric_squeezer' (em_fdfd_ez, quantum_noise study)."""
    spec = _slab_source_spec()
    spec.title = SLAB_SQUEEZER_LABEL
    spec.materials[0].properties['sigma_e'] = 0.0
    spec.study.settings = {'n_optical_resonances': _N_RESONANCES, 'frequency_start': 1e8, 'frequency_stop': 1e14,
                           'n_frequencies': 61, 'log_spacing': True}
    return spec
