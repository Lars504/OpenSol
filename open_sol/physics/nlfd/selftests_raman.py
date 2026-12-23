"""Self-tests of the Raman response of the NLFD-chi media: the term values against the response in time, the selection
rules of silicon, stimulated Raman gain, loss and pump depletion along a strip, validation and library data (cpu)."""
import math
from dataclasses import replace

import numpy as np

from ...core.constants import C0, EPS0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import (max_relative_error, probe_phasor, random_complex, relative_error, single_value,
                                       tolerance_units_result)
from ...model.spec import DerivedValueSpec, FeatureSpec, GeometrySpec, MaterialSpec
from .selftests import (_PHYSICS, _SLAB_START, _STRIP_CELL, _STRIP_ROWS, _centre_fields,
                        _channel_strip_spec, _finite_derivative, _result, _solve_record, _strip_centre)

_THZ = 1e12


# ---- numbers only: term values, photon balance, selection rules, tangent and adjoint ----
_PUMP_LINE, _STOKES_LINE = 193, 180   # THz: whole numbers of the 1 THz raster of the time signal; idler 2 p - s = 206
_TIME_SAMPLES = 2 ** 14               # per period 1 ps
_MEMORY_PERIODS = 8                   # of the response in time (decay times 32 and 159 fs)
_TIME_TOLERANCE = 1e-5                # trapezoidal sum of the kinked h(t): (dt Omega_R)^2 / 12 ~ 3e-6 of the peak
_NUMBER_TOLERANCE = 1e-9              # round-off, x Omega / Gamma ~ 300 of the silicon line
_SILICON_LINE = {'gain': 1.0e-10, 'frequency': 15.6e12, 'linewidth': 105e9}


def _channels(*lines):
    """Resolved channels of (name, polarization, frequency [Hz] or combination)."""
    from .mixing import ChannelSpec, resolve_channels
    return resolve_channels([
        ChannelSpec(name, polarization, combination=line) if isinstance(line, str)
        else ChannelSpec(name, polarization, wavelength=C0 / line) for name, polarization, line in lines])[0]


def _raman_medium(tensor, response):
    from .mixing import MediumTensor
    return replace(MediumTensor.from_tensor('m', 3, tensor), raman=response)


def _time_domain_polarization(response, amplitudes):
    """{line [THz]: P_i / eps0} of P_i(t) = E_j(t) R_ijkl int h(s) E_k(t - s) E_l(t - s) ds for E(t) = Re sum_f
    amplitudes[f] exp(j 2 pi f t) (rotating wave: the slow part (1 / 2) Re(E_k conj E_l) of the product)."""
    tau1, tau2 = response.times
    a, b = 1.0 / tau2, 1.0 / tau1
    period = 1.0 / _THZ
    times = np.arange(_TIME_SAMPLES) * (period / _TIME_SAMPLES)
    signal = sum(np.outer(amplitude, np.exp(2j * math.pi * line * _THZ * times))
                 for line, amplitude in amplitudes.items())   # (3, n)
    delay = np.arange(_MEMORY_PERIODS * _TIME_SAMPLES) * (period / _TIME_SAMPLES)
    kernel = (a * a + b * b) / b * np.exp(-a * delay) * np.sin(b * delay)
    folded = kernel.reshape(_MEMORY_PERIODS, _TIME_SAMPLES).sum(axis=0) * (period / _TIME_SAMPLES)
    product = 0.5 * (signal[:, None, :] * np.conj(signal[None, :, :])).real
    slow = np.fft.irfft(np.fft.rfft(product, axis=-1) * np.fft.rfft(folded), n=_TIME_SAMPLES, axis=-1)
    polarization = np.einsum('ijkl,jt,klt->it', response.tensor, signal, slow, optimize=True)
    return {line: polarization @ np.exp(-2j * math.pi * line * _THZ * times) / _TIME_SAMPLES for line in amplitudes}


def _table_polarization(table, fields):
    """{channel index: (3,) P / eps0} of every term for fields {channel index: (3,) phasor}."""
    result = {index: np.zeros(3, dtype=np.complex128) for index in range(len(table.channels))}
    for term in table.terms:
        for component, source_components, value in term.components:
            product = term.factor * value
            for (index, conjugate), source_component in zip(term.sources, source_components):
                field = fields[index][source_component]
                product = product * (np.conj(field) if conjugate else field)
            result[term.target][component] += product
    return result


def _check_time_domain(rng, violations):
    """Term values vs the convolution in time, and the photon and energy balance of the same fields."""
    from ...core.raman import SILICA_RAMAN_TIMES
    from .mixing import build_mixing_table
    from .raman import crystal_raman, glass_raman
    from .tensors import euler_rotation
    lines = {'p': _PUMP_LINE, 's': _STOKES_LINE, 'i': 2 * _PUMP_LINE - _STOKES_LINE}
    channels = _channels(('p', 'both', _PUMP_LINE * _THZ), ('s', 'both', _STOKES_LINE * _THZ), ('i', 'both', '2 p - s'))
    crystal = crystal_raman(1.0, 1e15, 13.6e12, 2e12, euler_rotation(20.0, 50.0, 70.0))
    responses = {'glass': glass_raman(1.0, 1.0, SILICA_RAMAN_TIMES, 0.3),
                 'crystal': crystal.scaled(1.0 / np.max(np.abs(crystal.tensor)))}
    amplitudes = {line: random_complex(rng, 3) for line in lines.values()}
    fields = {index: np.where([component in channel.components for component in range(3)],
                              amplitudes[lines[channel.frequency_name]], 0.0)
              for index, channel in enumerate(channels)}
    details, worst = {}, 0.0
    for name, response in responses.items():
        table = build_mixing_table(channels, [_raman_medium(np.zeros((3, 3, 3, 3)), response)])
        measured = _table_polarization(table, fields)
        by_line = {line: sum(measured[index] for index, channel in enumerate(channels)
                             if lines[channel.frequency_name] == line) for line in lines.values()}
        expected = _time_domain_polarization(response, amplitudes)
        error = max(max_relative_error(by_line[line], expected[line]) for line in expected)
        photons = np.array([(np.conj(fields[index]) @ measured[index]).imag for index in range(len(channels))])
        balance = abs(photons.sum()) / np.abs(photons).sum()
        delivered = float(sum(channel.omega * rate for channel, rate in zip(channels, photons)))
        if not balance < 1e-12:
            violations.append(f'{name}: photon number changes by {balance:.2e} of the exchange')
        if not delivered < 0.0:
            violations.append(f'{name}: the light gains energy from the lattice')
        details.update({f'{name}_vs_time_domain': error, f'{name}_photon_balance': balance})
        worst = max(worst, error / _TIME_TOLERANCE)
    return worst, details


def _check_weights(violations):
    """SPM and XPM values of a glass against 1 and 1 - f + f (1 + H) / 2; only the instantaneous part makes carriers."""
    from ...core.raman import SILICA_RAMAN_FRACTION as fraction, SILICA_RAMAN_TIMES, raman_spectrum
    from .absorption import photon_pair_terms
    from .definition_raman import instantaneous_chi3
    from .mixing import build_mixing_table
    from .raman import glass_raman
    from .tensors import chi3_isotropic
    channels = _channels(('p', 'ez', 193.4e12), ('s', 'ez', 180.2e12))
    response = glass_raman(1.0, fraction, SILICA_RAMAN_TIMES)
    prompt = chi3_isotropic(1.0 - fraction - 0.05j)
    table = build_mixing_table(channels, [_raman_medium(prompt, response)])
    worst = 0.0
    for term in table.terms:
        (_, _, value), = term.components
        other = next(index for index, conjugate in term.sources if conjugate)
        delayed = raman_spectrum(channels[term.target].omega - channels[other].omega)
        worst = max(worst, abs(value - (1.0 - 0.05j + 0.5 * fraction * (delayed - 1.0))))
    if len(table.terms) != 4:
        violations.append(f'{len(table.terms)} SPM / XPM terms of two channels, expected 4')
    plain = build_mixing_table(channels, [_raman_medium(prompt, None)])
    if photon_pair_terms(table.terms) != photon_pair_terms(plain.terms):
        violations.append('the Raman part changes the terms that make carriers')
    chi = 2.5e-19 - 1e-21j
    off = {'raman': 'glass', 'raman_fraction': 0.0}
    if glass_raman(1.0, 0.0, SILICA_RAMAN_TIMES) is not None or instantaneous_chi3(off, chi) is not chi:
        violations.append('a zero Raman fraction changes the medium')
    return worst


def _check_selection_rules(violations):
    """Gain of silicon at line centre between a pump and a Stokes wave along model axes: 0 or g_R by orientation."""
    from .mixing import build_mixing_table
    from .raman import crystal_raman, pair_gains, raman_gain
    from .tensors import chi3_cubic, euler_rotation
    stokes, line = 193.0e12, _SILICON_LINE['frequency']
    x, y, z = range(3)
    cases = (   # rotation crystal -> model, {(pump, Stokes) field direction: share of g_R}
        (np.eye(3), {(x, x): 0.0, (z, z): 0.0, (x, y): 1.0, (x, z): 1.0, (z, y): 1.0}),
        (euler_rotation(45.0, 0.0, 0.0), {(x, x): 1.0, (y, y): 1.0, (z, z): 0.0, (x, y): 0.0, (x, z): 1.0}),
        (euler_rotation(0.0, 90.0, 45.0), {(z, z): 1.0}))   # crystal <110> along x and y; along z
    channels = _channels(('p', 'both', stokes + line), ('s', 'both', stokes))
    worst = 0.0
    for rotation, shares in cases:
        response = crystal_raman(_SILICON_LINE['gain'], 2.0 * math.pi * stokes, line, _SILICON_LINE['linewidth'],
                                 rotation)
        table = build_mixing_table(channels, [_raman_medium(chi3_cubic(1e-19, 1.27), response)])
        gains = dict.fromkeys(shares, 0.0)
        for term in table.terms:
            if term.process != 'XPM' or channels[term.target].frequency_name != 's' or term.parts is None:
                continue
            own = term.sources.index((term.target, False))
            for component, sources, value in term.parts[1]:
                pair = (sources[1 - own], component)
                if channels[term.sources[2][0]].frequency_name == 'p' and pair in shares and (
                        sources[own], sources[2]) == (component, pair[0]):
                    gains[pair] += raman_gain(value.imag, channels[term.target].omega) / _SILICON_LINE['gain']
        worst = max(worst, *(abs(gains[pair] - share) for pair, share in shares.items()))
        largest = max(gain for *_, gain in pair_gains(table)) / _SILICON_LINE['gain']
        if not abs(largest - 1.0) < _NUMBER_TOLERANCE:
            violations.append(f'pair_gains: the largest gain is {largest!r} g_R, expected 1')
    return worst


def _check_transposes(rng):
    """Tangent of the polarisation with a Raman part vs its derivative, and the adjoint's cotangents vs the tangent."""
    from ...core.raman import SILICA_RAMAN_TIMES
    from .adjoint import polarization_cotangents
    from .media import bulk_medium
    from .mixing import build_mixing_table
    from .raman import glass_raman
    from .sources import polarization_density, polarization_tangent
    from .tensors import chi3_isotropic
    channels = _channels(('p', 'both', 193e12), ('s', 'both', 180e12), ('i', 'ez', '2 p - s'))
    shape, tensor = (2, 2), chi3_isotropic(0.8)
    media = {'m': bulk_medium('m', 3, tensor, np.ones(shape, dtype=bool), xp=np)}
    table = build_mixing_table(channels, [_raman_medium(tensor, glass_raman(1.0, 0.2, SILICA_RAMAN_TIMES, 0.3))])
    fields, tangents = _centre_fields(rng, channels, shape), _centre_fields(rng, channels, shape)
    worst = 0.0
    for target, channel in enumerate(channels):
        terms = table.terms_for(target)
        tangent = polarization_tangent(terms, fields, tangents, media, channel.components, shape, np)
        derivative = _finite_derivative(
            lambda at: polarization_density(terms, at, media, channel.components, shape, np), fields, tangents, 1e-3)
        scale = max(float(np.max(np.abs(values))) for values in tangent.values())
        worst = max(worst, *(float(np.max(np.abs(tangent[c] - derivative[c]))) / scale for c in tangent))
        cotangent = {component: random_complex(rng, shape) for component in channel.components}
        forward = 2.0 * sum(np.sum(cotangent[c] * tangent[c]).real for c in tangent)
        backward = 2.0 * sum(np.sum(values * tangents[index][component]).real for index, parts
                             in polarization_cotangents(terms, fields, cotangent, media, shape, np).items()
                             for component, values in enumerate(parts) if values is not None)
        worst = max(worst, abs(forward - backward) / abs(forward))
    return worst


def _check_raman_terms(results):
    rng = np.random.default_rng(7)
    violations = []
    time_domain, details = _check_time_domain(rng, violations)
    details['glass_weights'] = _check_weights(violations)
    details['selection_rules'] = _check_selection_rules(violations)
    details['tangent_and_adjoint'] = _check_transposes(rng)
    worst = max(time_domain, *(details[name] / _NUMBER_TOLERANCE
                               for name in ('glass_weights', 'selection_rules', 'tangent_and_adjoint')))
    return _result(violations, details, worst, 1.0)


# ---- stimulated Raman scattering along a strip ----
# Vacuum strip of selftests._channel_strip_spec (4 equal rows: the 1D 3-point problem), a slab of a glass with f_R = 0.5
# and the silica times, three driven E_z channels p, s (13.2 THz below) and a (12 THz above: no mixing product lands on
# a channel), pump_depleted. For E_z waves the relative permittivity change of channel k in a cell is
#   delta_k = (3 / 4) chi (|E_k|^2 + sum_m 2 [1 - f + f (1 + H(omega_k - omega_m)) / 2] |E_m|^2),
# written here without the mixing table. The lattice equation E_(i-1) = (2 - k^2 h^2 (1 + delta_i)) E_i - E_(i+1)
# carries the phasors probed in the two cells behind the slab back to its first cell exactly, depletion, reflections and
# Kerr phase included. A weak signal also follows exp(+- g I_p L / 2), g = 2 (omega / c) n2 f |Im H|, but for the
# reflections.
_RAMAN_FRACTION = 0.5
_RAMAN_SLAB_CELLS = 800
_RAMAN_PUMP = 1e7                       # V/m
_RAMAN_CHI3 = 0.02 / (0.75 * _RAMAN_PUMP ** 2)   # m^2/V^2: SPM delta eps 0.02 of the pump
_RAMAN_LINES = {'p': 193.4e12, 's': 193.4e12 - 13.2e12, 'a': 193.4e12 + 12.0e12}   # Hz
_RAMAN_RUNS = {'weak': ('picard', {'p': 1.0, 's': 1e-3, 'a': 1e-3}),   # run -> (method, amplitudes / _RAMAN_PUMP)
               'depleted': ('newton', {'p': 1.0, 's': 0.5, 'a': 0.3})}
_RAMAN_SCALARS = ('raman_absorption', 'nonlinear_absorption', 'raman_photon_imbalance', 'power_exchange_imbalance')
_FLUX_CELLS = {'before': 150, 'after': _SLAB_START + _RAMAN_SLAB_CELLS + 50}
_RECURSION_TOLERANCE = 1e-4   # relative phasor in the first slab cell (solve 1e-9; float32 cell widths 32 rad x 4e-8)
_EXPONENT_TOLERANCE = 0.15    # relative exponent ~0.2: reflections ~0.008 of the field at each slab end, pump ripple
_FLUX_TOLERANCE = 1e-3        # photon and energy balance of the fluxes, relative to the exchanged photons / the heat
_IDENTITY_TOLERANCE = 1e-9    # sums over cells of terms that cancel


def _raman_strip_spec(method, amplitudes):
    slab_end = _SLAB_START + _RAMAN_SLAB_CELLS
    cells = {'start': _SLAB_START, 'last': slab_end - 1, 'behind': slab_end, 'next': slab_end + 1}
    spec = _channel_strip_spec(
        f'stimulated Raman scattering ({method})',
        MaterialSpec('medium', properties={'eps_r': 1.0}, selection=['all']), _RAMAN_SLAB_CELLS,
        ('chi3_medium', {'tensor': 'isotropic', 'strength': 'chi3', 'chi3_real': _RAMAN_CHI3, 'raman': 'glass',
                         'raman_fraction': _RAMAN_FRACTION}),
        [(name, 'ez', {'definition': 'wavelength', 'wavelength': C0 / line}) for name, line in _RAMAN_LINES.items()],
        [(f'{name}_source', name, share * _RAMAN_PUMP) for name, share in amplitudes.items()],
        [(f'{name}_{place}', name, 'ez', cell) for name in _RAMAN_LINES for place, cell in cells.items()],
        settings={'coupling_mode': 'pump_depleted', 'iteration_method': method, 'tolerance': 1e-9,
                  'max_iterations': 100})
    for side, cell in _FLUX_CELLS.items():
        x = _strip_centre(cell)
        spec.geometry.append(GeometrySpec(f'{side}_line', 'line', {'x0': x, 'y0': 0.0, 'x1': x,
                                                                   'y1': _STRIP_ROWS * _STRIP_CELL}))
        spec.physics[0].features += [FeatureSpec(f'{name}_{side}', 'flux_monitor', [f'{side}_line'], {'channel': name})
                                     for name in _RAMAN_LINES]
    spec.derived_values = [DerivedValueSpec(name, f'{_PHYSICS}_{name}', [], 'mean') for name in _RAMAN_SCALARS]
    spec.solver_defaults.backend = 'cpu'
    return spec


def _back_through_slab(behind, following):
    """{channel: E in the first slab cell} by the lattice recursion from the phasors in the two cells behind it."""
    from ...core.raman import raman_spectrum
    omega = {name: 2.0 * math.pi * line for name, line in _RAMAN_LINES.items()}
    weight = {name: {other: 1.0 if other == name else 2.0 * (
        1.0 - _RAMAN_FRACTION + 0.5 * _RAMAN_FRACTION * (1.0 + complex(raman_spectrum(omega[name] - omega[other]))))
        for other in omega} for name in omega}
    current, upper = dict(behind), dict(following)
    for step in range(_RAMAN_SLAB_CELLS):   # from the vacuum cell behind the slab down to its second cell
        intensity = {name: abs(value) ** 2 if step > 0 else 0.0 for name, value in current.items()}
        lower = {}
        for name, value in current.items():
            delta = 0.75 * _RAMAN_CHI3 * sum(weight[name][other] * intensity[other] for other in intensity)
            lower[name] = (2.0 - (omega[name] * _STRIP_CELL / C0) ** 2 * (1.0 + delta)) * value - upper[name]
        current, upper = lower, current
    return current


def _check_raman_gain(results_by_name):
    from ...core.raman import raman_spectrum
    errors, tolerances, details = {}, {}, {}

    def compare(item, error, tolerance):
        errors[item], tolerances[item] = float(error), tolerance

    for run in _RAMAN_RUNS:
        results = results_by_name[run]
        probes = {place: {name: probe_phasor(results, _PHYSICS, f'{name}_{place}') for name in _RAMAN_LINES}
                  for place in ('start', 'last', 'behind', 'next')}
        start = _back_through_slab(probes['behind'], probes['next'])
        for name, value in start.items():
            compare(f'{run} {name} recursion', relative_error(probes['start'][name], value), _RECURSION_TOLERANCE)
            details[f'{run}_{name}_amplitude'] = [abs(probes['start'][name]), abs(probes['last'][name])]
        compare(f'{run} not converged', 0.0 if _solve_record(results).get('converged') else math.inf, 1.0)
        outflow = {name: single_value(results.result(_PHYSICS, f'{name}_after')['power'], f'{name} flux')
                   - single_value(results.result(_PHYSICS, f'{name}_before')['power'], f'{name} flux')
                   for name in _RAMAN_LINES}
        photons = {name: power / _RAMAN_LINES[name] for name, power in outflow.items()}
        scalars = {name: float(results.summary()['derived'][name]) for name in _RAMAN_SCALARS}
        details.update({f'{run}_outflow': outflow, f'{run}_scalars': scalars})
        if run == 'depleted':
            compare('photon number of the fluxes', abs(sum(photons.values())) / sum(map(abs, photons.values())),
                    _FLUX_TOLERANCE)
            compare('heat of the fluxes', relative_error(-sum(outflow.values()), scalars['raman_absorption']),
                    _FLUX_TOLERANCE)
            compare('heat > 0', 0.0 if scalars['raman_absorption'] > 0.0 else math.inf, 1.0)
        compare(f'{run} heat of the scalars', relative_error(scalars['nonlinear_absorption'],
                                                             scalars['raman_absorption']), _IDENTITY_TOLERANCE * 1e2)
        compare(f'{run} photon balance', scalars['raman_photon_imbalance'], _IDENTITY_TOLERANCE)
        compare(f'{run} power balance', scalars['power_exchange_imbalance'], _IDENTITY_TOLERANCE)

    weak = results_by_name['weak']
    pump = abs(probe_phasor(weak, _PHYSICS, 'p_start'))
    intensity = 0.5 * EPS0 * C0 * pump ** 2
    n2 = 3.0 * _RAMAN_CHI3 / (4.0 * EPS0 * C0)   # n0 = 1
    length = (_RAMAN_SLAB_CELLS - 1) * _STRIP_CELL
    for name in ('s', 'a'):
        omega = 2.0 * math.pi * _RAMAN_LINES[name]
        response = complex(raman_spectrum(omega - 2.0 * math.pi * _RAMAN_LINES['p'])).imag   # > 0: gain
        expected = 0.5 * length * 2.0 * omega / C0 * n2 * _RAMAN_FRACTION * response * intensity
        measured = math.log(abs(probe_phasor(weak, _PHYSICS, f'{name}_last'))
                            / abs(probe_phasor(weak, _PHYSICS, f'{name}_start')))
        compare(f'weak {name} exponent', relative_error(measured, expected), _EXPONENT_TOLERANCE)
        details[f'weak_{name}_exponent'] = [measured, expected]
    return tolerance_units_result(errors, tolerances, details)


# ---- model: library data, checks ----
_STOKES_WAVELENGTH = 1.55e-6
_LIBRARY_TOLERANCE = 1e-6   # relative gain of the build: detuning round-off, n0 = library index in both conversions


def _silicon_strip(medium, difference=_SILICON_LINE['frequency'], library='silicon', **settings):
    """Slab (20 cells) of a strip of one library material with a chi3_medium, two driven E_z channels p and s."""
    stokes = C0 / _STOKES_WAVELENGTH
    spec = _channel_strip_spec(
        'Raman data of the library', MaterialSpec('medium', library=library, selection=['all']), 20,
        ('chi3_medium', medium),
        [('p', 'ez', {'definition': 'wavelength', 'wavelength': C0 / (stokes + difference)}),
         ('s', 'ez', {'definition': 'wavelength', 'wavelength': _STOKES_WAVELENGTH})],
        [('pump', 'p', 1e7), ('signal', 's', 1e4)], [], settings={'coupling_mode': 'pump_depleted', **settings})
    spec.solver_defaults.backend = 'cpu'
    return spec


def _check_raman_model(results):
    from ...materials import REGISTRY
    from ...model.builder import build
    from ...model.schema import get_registry
    from ...model.validate import validate
    from .raman import raman_gain
    registry = get_registry()
    violations = []

    def messages(spec, level):
        return [issue.message for issue in validate(spec, registry) if issue.level == level]

    # <110> along z: E_z pump and Stokes wave couple with the full gain
    medium = {'strength': 'material', 'raman': 'material', 'tensor': 'cubic', 'anisotropy': 1.27,
              'orientation': 'euler', 'euler_beta': 90.0, 'euler_gamma': 45.0}
    valid = _silicon_strip(medium)
    found = messages(valid, 'error')
    if found:
        violations.append(f'the valid model has errors: {found}')
    if not any('linewidths from the Raman line' in text for text in messages(valid, 'info')):
        violations.append('no info on the detuning from the Raman line')
    session = build(valid, registry, log=lambda level, message: None)
    try:
        solver = session.sim.physics[_PHYSICS]
        term, = (term for term in solver.mixing.terms
                 if term.process == 'XPM' and solver.channels[term.target].name == 's')
        gain = raman_gain(term.parts[1][0][2].imag, solver.channels[term.target].omega)
    finally:
        session.close()
    deviation = relative_error(gain, REGISTRY['silicon'].nonlinear.raman.gain)

    glass = {'strength': 'material', 'raman': 'material', 'tensor': 'isotropic'}
    if messages(_silicon_strip(glass, library='silica'), 'error'):
        violations.append('silica with library data has errors')
    warned = {'line missed': (_silicon_strip(medium, difference=14.0e12), 'practically no Raman gain'),
              'forbidden polarisations': (_silicon_strip({**medium, 'orientation': 'z_cut'}), 'do not excite')}
    for what, (spec, text) in warned.items():
        if not any(text in message for message in messages(spec, 'warning')):
            violations.append(f'no warning: {what}')
    crystal = {**medium, 'raman': 'crystal'}
    refused = {   # what: (medium, text of the error, overridable)
        'crystal line with an isotropic tensor': ({**medium, 'tensor': 'isotropic'}, 'crystal axes', False),
        'glass with a cubic tensor': ({**medium, 'raman': 'glass'}, 'isotropic response', False),
        'no gain coefficient': (crystal, 'needs raman_gain', False),
        'chi3 without an index': ({**crystal, 'strength': 'chi3', 'chi3_real': 2e-19, 'raman_gain': 1e-10},
                                  'needs background_index', False),
        'negative Kerr index': ({'strength': 'n2_beta', 'n2': -1e-20, 'raman': 'glass'}, 'needs n2 > 0', False),
        "Miller's rule": ({**medium, 'miller_scaling': True}, "Miller's rule", True)}
    for what, (values, text, overridable) in refused.items():
        spec = _silicon_strip(values)
        if not any(text in message for message in messages(spec, 'error')):
            violations.append(f'accepted: {what}')
        spec.solver_defaults.model_check = 'warning'
        if overridable == any(text in message for message in messages(spec, 'error')):
            violations.append(f'{what}: overridable should be {overridable}')
    if not any('undepleted' in text for text in messages(_silicon_strip(medium, coupling_mode='undepleted'), 'error')):
        violations.append('two inputs in the undepleted mode are accepted')
    return _result(violations, {'gain': gain, 'gain_deviation': deviation}, deviation, _LIBRARY_TOLERANCE)


RAMAN_SELFTESTS = (
    SelfTestCase(
        name='nlfd_raman_terms',
        label='Nonlinear FDFD: Raman part of the mixing terms',
        description='CPU check of physics/nlfd/raman.py without a field solve. (1) The polarisation of a pump, a wave '
                    '13 THz below and the idler 2 p - s in both polarisations with random phasors, for a glass (30 % '
                    'depolarised) and a rotated crystal line of 2 THz, equals the convolution E_j(t) R_ijkl int h(s) '
                    'E_k E_l(t - s) ds sampled over the 1 ps period (every SPM, XPM and FWM term and its two frequency '
                    'differences), the photon number is kept (1e-12) and the light loses energy. (2) A glass: SPM '
                    'keeps the given value, XPM is 1 - f + f (1 + H) / 2 of it, the Raman part leaves the terms that '
                    'make carriers unchanged and f = 0 the medium. (3) Silicon: gain 0 or g_R by polarisation for cube '
                    'axes and <110> along the model axes. (4) Newton tangent vs the derivative, adjoint cotangents vs '
                    f'the tangent. error = the worst deviation / tolerance ({_TIME_TOLERANCE:g} for (1), the '
                    f'trapezoidal rule; {_NUMBER_TOLERANCE:g} else) + failed checks, tolerance 1.',
        specs=lambda: {}, check=_check_raman_terms),
    SelfTestCase(
        name='nlfd_raman_gain',
        label='Nonlinear FDFD: stimulated Raman gain, loss and pump depletion',
        description=f'y-periodic vacuum strip on the cpu backend with a glass slab of {_RAMAN_SLAB_CELLS} cells (f_R '
                    f'{_RAMAN_FRACTION:g}, silica times, fictitious chi3) and three driven E_z channels: pump, a wave '
                    '13.2 THz below and one 12 THz above. weak (picard, signals 1e-3 of the pump): the signals follow '
                    f'exp(+- g I_p L / 2), g = 2 (w / c) n2 f_R |Im H|, within {_EXPONENT_TOLERANCE:g} of the exponent '
                    '(reflections at the slab ends). weak and depleted (newton, signals 0.5 and 0.3 of the pump): the '
                    'phasors behind the slab, carried back through it by the 3-point equation with the scalar Raman '
                    'formula in each cell, give the probed ones in its first cell within '
                    f'{_RECURSION_TOLERANCE:g}; the net fluxes keep the photon number and leave raman_absorption in '
                    f'the slab ({_FLUX_TOLERANCE:g}), which is all of nonlinear_absorption; raman_photon_imbalance and '
                    f'power_exchange_imbalance vanish ({_IDENTITY_TOLERANCE:g}). measured = the worst error / '
                    'tolerance, tolerance 1.',
        specs=lambda: {run: _raman_strip_spec(*values) for run, values in _RAMAN_RUNS.items()},
        check=_check_raman_gain),
    SelfTestCase(
        name='nlfd_raman_model',
        label='Nonlinear FDFD: Raman data of the library, checks',
        description='CPU check without a solve: silicon with library Kerr and Raman data and <110> along z is valid '
                    'and its build holds the gain coefficient of the entry between E_z waves 15.6 THz apart; silica '
                    'with library data is valid; warnings for channels that miss the narrow line and for polarisations '
                    "that do not couple; refusals of a wrong tensor, missing gain or index, n2 < 0, two inputs in the "
                    "undepleted mode and, overridable, Miller's rule. error = relative gain deviation + failed checks; "
                    f'tolerance {_LIBRARY_TOLERANCE:g}.',
        specs=lambda: {}, check=_check_raman_model),
)
