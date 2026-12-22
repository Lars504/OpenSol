"""Shared S-parameter format of every port-based solver: SParameters (complex S[f, i, j] with port names, mode numbers,
reference planes, normalisation and measured columns stated), its feature-result entries and their reader, the
Touchstone export / import through core.touchstone, port-sweep column assembly, the power normalisation of modal
amplitudes, single columns from mode-monitor results, and passivity / reciprocity measures; CPU only (numpy)."""
# Convention: exp(+j omega t); S[f, i, j] = outgoing wave at port i / incident wave at port j at frequency f [Hz]
# (ascending, strictly). Normalisation:
#   'power'      modal amplitudes of power-normalised modes (each mode carries 1 W, or 1 W/m in 2D, per unit |a|^2),
#                so |S_ij|^2 is the power transfer j -> i (optical / mode-port solvers). A Touchstone file needs a
#                reference impedance: it is written as the nominal NOMINAL_REFERENCE for every port (no circuit
#                meaning; never renormalise such data) and the file says so in its comment lines.
#   'power_wave' Kurokawa power waves at real reference impedances `references` [ohm] (RF ports: em_fdfd_3d lumped /
#                wave ports); |S_ij|^2 is also the power transfer.
# A port is one mode at one reference plane: 'name' (unique), mode number (1-based; 1 for a single-mode or lumped
# port), reference plane text (where phase 0 is referred). Phases of mode-port solvers are referred to each port's
# own mode profile (its phase convention: the solver's help text) and, for a monitor column, to the source line: they
# are not de-embedded to a common plane unless the solver says so (`phase_reference`).
# Measured columns: a solver that excites one port per run (one mode_source) measures one column; the other columns
# are NaN and `measured` marks the excited one(s). A full matrix is a port sweep: one run per excited port, joined by
# merge_columns (same frequencies, ports and normalisation; every column measured by exactly one part), or one study
# that excites every port in turn and measures the incoming and outgoing waves at all ports (sparameters_from_waves).
# Result entries (sparameter_result; read back by sparameters_from_result, api Results.sparameters / network):
# 'frequency' (f,) [Hz], 'wavelength' (f,) [m], 's_re' / 's_im' (f, n, n), 'labels' (port names), 'port_modes',
# 'reference_planes', 'normalization', 'references' (n,) [ohm] (nominal for 'power'), 'measured_ports' (n,) bool,
# 'phase_reference', 'sparameter_source', 'sparameter_format' (SPARAMETER_FORMAT_VERSION); a 'table' of one row per
# frequency (frequency, S<i>_<j>_re / _im); with a complete matrix and an export name also 'export_file' /
# 'export_text' (the Touchstone file the run directory receives: io sub file "Exports").
import re
from dataclasses import dataclass

import numpy as np

from .constants import C0

NORMALIZATIONS = ('power', 'power_wave')
NOMINAL_REFERENCE = 50.0          # ohm: the Touchstone reference written for 'power' data (no circuit meaning)
SPARAMETER_FORMAT_VERSION = 1
FREQUENCY_MATCH_RTOL = 1e-12      # two frequency grids are one grid when they agree to this
_PORT_LINE = re.compile(r'^port (\d+): (.*?) \| mode (\d+) \| plane ?(.*)$')   # an empty plane: read stripped
_NORMALIZATION_LINE = re.compile(r'^normalization: (\w+)')


@dataclass(frozen=True, eq=False)
class SParameters:
    """S-parameter sweep in the shared format (module header): frequency (f,) [Hz] strictly ascending, s (f, n, n)
    complex128 (NaN in columns not measured), ports (n,) unique names, modes (n,) 1-based mode numbers,
    reference_planes (n,) texts, normalization 'power' / 'power_wave', references (n,) real [ohm] (required for
    'power_wave', ignored by 'power'), measured (n,) bool of the excited columns (None = every column), phase_reference
    and source texts. ValueError on inconsistent input or a non-finite entry in a measured column."""
    frequency: np.ndarray
    s: np.ndarray
    ports: tuple
    modes: tuple = None
    reference_planes: tuple = None
    normalization: str = 'power'
    references: np.ndarray = None
    measured: tuple = None
    phase_reference: str = ''
    source: str = ''

    def __post_init__(self):
        frequency = np.array(self.frequency, dtype=np.float64).reshape(-1)
        s = np.array(self.s, dtype=np.complex128)
        if s.ndim == 2:
            s = s[None]
        if s.ndim != 3 or s.shape[1] != s.shape[2] or s.shape[1] < 1 or s.shape[0] != frequency.size:
            raise ValueError(f'SParameters: s must be (f, n, n) with f = {frequency.size} frequencies, got {s.shape}')
        if frequency.size < 1 or not (np.all(np.isfinite(frequency)) and np.all(frequency > 0.0)
                                      and np.all(np.diff(frequency) > 0.0)):
            raise ValueError('SParameters: frequencies must be finite, > 0 and strictly ascending (sort first)')
        count = s.shape[1]
        ports = tuple(str(name) for name in self.ports)
        if len(ports) != count or len(set(ports)) != count or not all(ports):
            raise ValueError(f'SParameters: {count} unique non-empty port names needed, got {ports}')
        modes = tuple(int(mode) for mode in (self.modes if self.modes is not None else (1,) * count))
        planes = tuple(str(plane) for plane in (self.reference_planes if self.reference_planes is not None
                                                else ('',) * count))
        if len(modes) != count or len(planes) != count or any(mode < 1 for mode in modes):
            raise ValueError(f'SParameters: {count} mode numbers (>= 1) and reference planes needed, got {modes} / '
                             f'{planes}')
        if self.normalization not in NORMALIZATIONS:
            raise ValueError(f'SParameters: normalization must be one of {NORMALIZATIONS}, got {self.normalization!r}')
        references = None
        if self.normalization == 'power_wave':
            if self.references is None:
                raise ValueError("SParameters: 'power_wave' data need the real reference impedances [ohm]")
            references = np.broadcast_to(np.asarray(self.references, dtype=np.float64), (count,)).copy()
            if not (np.all(np.isfinite(references)) and np.all(references > 0.0)):
                raise ValueError(f'SParameters: references must be finite and > 0 ohm, got {references.tolist()}')
        measured = tuple(bool(flag) for flag in (self.measured if self.measured is not None else (True,) * count))
        if len(measured) != count or not any(measured):
            raise ValueError(f'SParameters: measured needs {count} flags with at least one True, got {measured}')
        columns = np.array(measured)
        if not np.all(np.isfinite(s[:, :, columns])):
            raise ValueError('SParameters: non-finite S entries in a measured column (drop or re-solve those '
                             'frequencies)')
        s[:, :, ~columns] = np.nan
        for name, value in (('frequency', frequency), ('s', s), ('ports', ports), ('modes', modes),
                            ('reference_planes', planes), ('references', references), ('measured', measured),
                            ('phase_reference', str(self.phase_reference)), ('source', str(self.source))):
            object.__setattr__(self, name, value)
        frequency.flags.writeable = False
        s.flags.writeable = False

    @property
    def n_ports(self) -> int:
        return len(self.ports)

    @property
    def wavelength(self) -> np.ndarray:
        """Vacuum wavelength C0 / f [m] per frequency (descending)."""
        return C0 / self.frequency

    @property
    def complete(self) -> bool:
        """True when every column is measured."""
        return all(self.measured)

    def port_index(self, name) -> int:
        if name not in self.ports:
            raise KeyError(f'no port {name!r}; ports: {", ".join(self.ports)}')
        return self.ports.index(name)

    def power_transfer(self) -> np.ndarray:
        """|S|^2 (f, n, n): power out of port i per power into port j (NaN in unmeasured columns)."""
        return np.abs(self.s) ** 2

    def touchstone_references(self) -> np.ndarray:
        """(n,) [ohm] the Touchstone file is written at: the references ('power_wave') or NOMINAL_REFERENCE."""
        if self.normalization == 'power_wave':
            return self.references.copy()
        return np.full(self.n_ports, NOMINAL_REFERENCE)

    def renamed(self, prefix) -> 'SParameters':
        """Copy with every port name prefixed by '<prefix>.' (netlists of several instances)."""
        return SParameters(self.frequency, self.s, tuple(f'{prefix}.{name}' for name in self.ports), self.modes,
                           self.reference_planes, self.normalization, self.references, self.measured,
                           self.phase_reference, self.source)

    def subset(self, ports) -> 'SParameters':
        """The S matrix restricted to (and ordered by) the named ports (the others terminated matched)."""
        index = [self.port_index(name) for name in ports]
        return SParameters(self.frequency, self.s[:, index][:, :, index], tuple(self.ports[i] for i in index),
                           tuple(self.modes[i] for i in index), tuple(self.reference_planes[i] for i in index),
                           self.normalization, None if self.references is None else self.references[index],
                           tuple(self.measured[i] for i in index), self.phase_reference, self.source)


# ---- measures ----
def reciprocity_defect(s) -> float:
    """max |S - S^T| / max |S| over frequencies of complete (f, n, n) or (n, n) matrices (0 for a reciprocal
    network; NaN entries refused)."""
    s = np.asarray(s, dtype=np.complex128)
    s = s[None] if s.ndim == 2 else s
    if not np.all(np.isfinite(s)):
        raise ValueError('reciprocity_defect needs complete matrices (no NaN)')
    largest = float(np.max(np.abs(s)))
    return float(np.max(np.abs(s - np.swapaxes(s, 1, 2)))) / largest if largest > 0.0 else 0.0


def passivity_excess(s) -> float:
    """max(0, largest singular value^2 - 1) over frequencies of complete matrices: the most power any input
    combination gains (0 for a passive network, exactly 0 up to round-off for a lossless one at sigma = 1)."""
    s = np.asarray(s, dtype=np.complex128)
    s = s[None] if s.ndim == 2 else s
    if not np.all(np.isfinite(s)):
        raise ValueError('passivity_excess needs complete matrices (no NaN)')
    return max(0.0, float(np.max(np.linalg.svd(s, compute_uv=False)[:, 0] ** 2)) - 1.0)


def unitarity_defect(s) -> float:
    """max |S^H S - I| over frequencies: 0 for a lossless network."""
    s = np.asarray(s, dtype=np.complex128)
    s = s[None] if s.ndim == 2 else s
    if not np.all(np.isfinite(s)):
        raise ValueError('unitarity_defect needs complete matrices (no NaN)')
    gram = np.conj(np.swapaxes(s, 1, 2)) @ s
    return float(np.max(np.abs(gram - np.eye(s.shape[1])[None])))


def column_power_excess(sp) -> float:
    """max(0, sum_i |S_ij|^2 - 1) over measured columns and frequencies (passivity of single columns)."""
    columns = np.array(sp.measured)
    return max(0.0, float(np.max(np.sum(np.abs(sp.s[:, :, columns]) ** 2, axis=1))) - 1.0)


# ---- normalisation and assembly ----
def power_normalized(s, powers) -> np.ndarray:
    """Power-normalised S of modal amplitudes whose modes carry `powers` (flux per unit |amplitude|^2, > 0; (n,) or
    (f, n)): S'_ij = S_ij sqrt(p_i / p_j), so |S'_ij|^2 is the power transfer. ValueError for a non-positive power
    (an evanescent or backward mode has no power normalisation: leave it out of the ports)."""
    s = np.asarray(s, dtype=np.complex128)
    powers = np.asarray(powers, dtype=np.float64)
    if not (np.all(np.isfinite(powers)) and np.all(powers > 0.0)):
        raise ValueError(f'power_normalized: mode powers must be finite and > 0, got {powers.tolist()}')
    root = np.sqrt(powers)
    return s * root[..., :, None] / root[..., None, :]


def _same_frequencies(first, second) -> bool:
    return first.shape == second.shape and bool(np.allclose(first, second, rtol=FREQUENCY_MATCH_RTOL, atol=0.0))


def merge_columns(parts) -> SParameters:
    """One SParameters from a port sweep: parts with the same frequencies, ports, modes, planes and normalisation,
    each measuring some columns; every column measured by exactly one part (ValueError otherwise, also for a column
    measured twice: that would hide a disagreement). The result may still be incomplete when a column is missing."""
    parts = list(parts)
    if not parts:
        raise ValueError('merge_columns: no parts')
    first = parts[0]
    s = np.full(first.s.shape, np.nan + 0j)
    owner = [None] * first.n_ports
    for index, part in enumerate(parts):
        if not _same_frequencies(part.frequency, first.frequency):
            raise ValueError(f'merge_columns: part {index} has other frequencies than part 0 (solve one grid)')
        if (part.ports, part.modes, part.reference_planes, part.normalization) != \
                (first.ports, first.modes, first.reference_planes, first.normalization):
            raise ValueError(f'merge_columns: part {index} differs from part 0 in ports, modes, planes or '
                             'normalisation')
        if part.normalization == 'power_wave' and not np.allclose(part.references, first.references, rtol=1e-12):
            raise ValueError(f'merge_columns: part {index} has other reference impedances')
        for column, flag in enumerate(part.measured):
            if not flag:
                continue
            if owner[column] is not None:
                raise ValueError(f"merge_columns: column '{first.ports[column]}' is measured by parts {owner[column]} "
                                 f'and {index}')
            owner[column] = index
            s[:, :, column] = part.s[:, :, column]
    return SParameters(first.frequency, s, first.ports, first.modes, first.reference_planes, first.normalization,
                       first.references, tuple(flag is not None for flag in owner), first.phase_reference,
                       '; '.join(sorted({part.source for part in parts if part.source})))


def mode_monitor_column(frequency, monitor_series, outward, source_port, ports, modes, reference_planes,
                        phase_reference='', source='') -> SParameters:
    """Single measured column of mode-monitor results (fraction_<direction> = |a / a_inc|^2, phase_<direction> =
    arg(a / a_inc) [rad] per frequency, the mode_power_series of physics.em.results): S_ij = sqrt(fraction) exp(j
    phase) of port i's outward direction ('positive' / 'negative'), j = source_port (index). frequency (f,) [Hz] in
    any order (sorted here); monitor_series: per port the series dict; frequencies where any entry is NaN (outside an
    FDTD source spectrum) are dropped (ValueError when none is left); the count dropped is in the returned
    SParameters.source text."""
    frequency = np.asarray(frequency, dtype=np.float64).reshape(-1)
    count = len(ports)
    if not (len(monitor_series) == len(outward) == len(modes) == len(reference_planes) == count):
        raise ValueError('mode_monitor_column: one series, direction, mode and plane per port')
    if not 0 <= int(source_port) < count:
        raise ValueError(f'mode_monitor_column: source port index {source_port} out of range for {count} ports')
    column = np.empty((frequency.size, count), dtype=np.complex128)
    for index, (series, direction) in enumerate(zip(monitor_series, outward)):
        if direction not in ('positive', 'negative'):
            raise ValueError(f"mode_monitor_column: outward direction must be 'positive' or 'negative', got "
                             f'{direction!r}')
        fraction, phase = series.get(f'fraction_{direction}'), series.get(f'phase_{direction}')
        if fraction is None or phase is None:
            raise ValueError(f"mode_monitor_column: port '{ports[index]}' has no fraction_{direction} / "
                             f'phase_{direction} (exactly one enabled mode_source must drive the physics)')
        fraction, phase = np.asarray(fraction, dtype=np.float64), np.asarray(phase, dtype=np.float64)
        if fraction.shape != frequency.shape or phase.shape != frequency.shape:
            raise ValueError(f"mode_monitor_column: port '{ports[index]}' has {fraction.size} values for "
                             f'{frequency.size} frequencies (give every mode monitor the same spectrum settings)')
        column[:, index] = np.sqrt(np.maximum(fraction, 0.0)) * np.exp(1j * phase)
    keep = np.all(np.isfinite(column), axis=1)
    if not np.any(keep):
        raise ValueError('mode_monitor_column: no frequency with finite fractions and phases at every port')
    order = np.argsort(frequency[keep])
    s = np.full((int(keep.sum()), count, count), np.nan + 0j)
    s[:, :, int(source_port)] = column[keep][order]
    dropped = int(frequency.size - keep.sum())
    text = source + (f' ({dropped} frequencies outside the source spectrum dropped)' if dropped else '')
    return SParameters(frequency[keep][order], s, tuple(ports), tuple(modes), tuple(reference_planes), 'power', None,
                       tuple(index == int(source_port) for index in range(count)), phase_reference, text)


def sparameters_from_waves(frequency, incoming, outgoing, valid, ports, modes, reference_planes, measured=None,
                           phase_reference='', source='') -> tuple:
    """(SParameters, diagnostics) of a port sweep that measured both waves at every port in every run: incoming /
    outgoing (f, n, n) = power-normalised a_i / b_i (port i, run j = excited port j), valid (f, n) bool (run j has
    signal at that frequency), measured (n,) bool of the runs done (None = all).
    Every run done: S solves B = S A per frequency, so what other ports send back in (an imperfect termination) is
    taken out; with a run missing A is not known: S_ij = b_ij / a_jj of the measured columns. Frequencies (any order)
    that are not valid or not finite in EVERY measured run are dropped from all columns (counted in `source`);
    ValueError when none is left or A is singular.
    diagnostics (numpy): 'power_sum' (f, n) = sum_i |S_ij|^2 (NaN column: not measured), 'reciprocity_residual' (f,)
    = max |S - S^T| / max |S| (complete matrices of > 1 port, else None), 'termination_residual' (f,) = the largest
    |a_ij / a_jj|, i != j, 'dropped' (k,) = the dropped frequencies [Hz]."""
    frequency = np.asarray(frequency, dtype=np.float64).reshape(-1)
    incoming, outgoing = (np.asarray(waves, dtype=np.complex128) for waves in (incoming, outgoing))
    count = len(ports)
    shape = (frequency.size, count, count)
    if incoming.shape != shape or outgoing.shape != shape:
        raise ValueError(f'sparameters_from_waves: waves must be {shape} (frequency, port, run), got {incoming.shape} '
                         f'and {outgoing.shape}')
    columns = np.array([True] * count if measured is None else [bool(flag) for flag in measured])
    if columns.shape != (count,) or not np.any(columns):
        raise ValueError(f'sparameters_from_waves: measured needs {count} flags with at least one True')
    valid = np.asarray(valid, dtype=bool)
    if valid.shape != (frequency.size, count):
        raise ValueError(f'sparameters_from_waves: valid must be {(frequency.size, count)}, got {valid.shape}')
    keep = (np.all(valid[:, columns], axis=1) & np.all(np.isfinite(incoming[:, :, columns]), axis=(1, 2))
            & np.all(np.isfinite(outgoing[:, :, columns]), axis=(1, 2)))
    if not np.any(keep):
        raise ValueError('sparameters_from_waves: no frequency where every excitation has signal (move the source '
                         'wavelength into the measured band or raise its bandwidth)')
    order = np.flatnonzero(keep)[np.argsort(frequency[keep], kind='stable')]
    a, b = incoming[order], outgoing[order]
    diagonal = np.einsum('fjj->fj', a)
    if np.any(diagonal[:, columns] == 0.0):
        raise ValueError('sparameters_from_waves: an excited port has no incoming wave at its own reference plane')
    s = np.full(a.shape, np.nan + 0j)
    if np.all(columns):
        try:   # B = S A  <=>  A^T S^T = B^T
            s = np.swapaxes(np.linalg.solve(np.swapaxes(a, 1, 2), np.swapaxes(b, 1, 2)), 1, 2)
        except np.linalg.LinAlgError as error:
            raise ValueError('sparameters_from_waves: the incoming waves of the excitations are linearly dependent '
                             '(two ports measure the same mode)') from error
    else:
        s[:, :, columns] = b[:, :, columns] / diagonal[:, None, columns]
    relative = np.abs(a[:, :, columns] / diagonal[:, None, columns])
    relative[:, np.flatnonzero(columns), np.arange(int(columns.sum()))] = 0.0
    reciprocity = None
    if np.all(columns) and count > 1:
        largest = np.max(np.abs(s), axis=(1, 2))
        difference = np.max(np.abs(s - np.swapaxes(s, 1, 2)), axis=(1, 2))
        reciprocity = np.divide(difference, largest, out=np.zeros_like(largest), where=largest > 0.0)
    dropped = np.sort(frequency[~keep])
    text = source + (f' ({dropped.size} frequencies outside the source spectrum dropped)' if dropped.size else '')
    result = SParameters(frequency[order], s, tuple(ports), tuple(modes), tuple(reference_planes), 'power', None,
                         tuple(columns.tolist()), phase_reference, text)
    return result, {'power_sum': np.sum(np.abs(s) ** 2, axis=1), 'reciprocity_residual': reciprocity,
                    'termination_residual': np.max(relative, axis=(1, 2)), 'dropped': dropped}


# ---- results ----
def sparameter_result(sp, export_name=None, version='2.0', data_format='RI', frequency_unit='GHz') -> dict:
    """Feature-result dict of an SParameters (module header 'Result entries'); export_name (a plain file stem, e.g.
    the feature name) adds the Touchstone 'export_file' '<name>.s<n>p' / 'export_text' when the matrix is complete
    (an incomplete one gets 'export_note' instead: a port sweep joins columns, merge_columns)."""
    count = sp.n_ports
    entries = [(i, j) for i in range(count) for j in range(count)]
    rows = [[float(frequency)] + [float(part) for i, j in entries for part in (matrix[i, j].real, matrix[i, j].imag)]
            for frequency, matrix in zip(sp.frequency, sp.s)]
    result = {'kind': 'table', 'columns': ['frequency'] + [f'S{i + 1}_{j + 1}_{part}' for i, j in entries
                                                           for part in ('re', 'im')],
              'units': ['Hz'] + ['1'] * (2 * len(entries)), 'rows': rows,
              'frequency': sp.frequency.copy(), 'wavelength': sp.wavelength, 's_re': sp.s.real.copy(),
              's_im': sp.s.imag.copy(), 'labels': list(sp.ports), 'port_modes': list(sp.modes),
              'reference_planes': list(sp.reference_planes), 'normalization': sp.normalization,
              'references': sp.touchstone_references(), 'measured_ports': list(sp.measured),
              'phase_reference': sp.phase_reference, 'sparameter_source': sp.source,
              'sparameter_format': SPARAMETER_FORMAT_VERSION}
    if export_name:
        if sp.complete:
            from .touchstone import touchstone_extension
            result['export_file'] = f'{export_name}{touchstone_extension(count)}'
            result['export_text'] = touchstone_of(sp, version, data_format, frequency_unit)
        else:
            missing = [name for name, flag in zip(sp.ports, sp.measured) if not flag]
            result['export_note'] = (f'no Touchstone file: columns {", ".join(missing)} are not measured (one run per '
                                     'excited port, joined by core.sparameters.merge_columns)')
    return result


def has_sparameters(result) -> bool:
    """True when a result dict carries the shared S-parameter entries (sparameter_result or the em_fdfd_3d
    touchstone feature)."""
    return isinstance(result, dict) and all(key in result for key in ('frequency', 's_re', 's_im', 'labels'))


def sparameters_from_result(result) -> SParameters:
    """SParameters of a result dict with the shared entries (sparameter_result); a result without the format keys
    (an older em_fdfd_3d touchstone result) reads as 'power_wave' at its references. ValueError otherwise."""
    if not has_sparameters(result):
        raise ValueError('not an S-parameter result (no frequency / s_re / s_im / labels: use an sparameters, '
                         'touchstone or eme ports feature)')
    s = np.asarray(result['s_re'], dtype=np.float64) + 1j * np.asarray(result['s_im'], dtype=np.float64)
    labels = [str(label) for label in result['labels']]
    normalization = str(result.get('normalization', 'power_wave'))
    measured = result.get('measured_ports')
    return SParameters(np.asarray(result['frequency'], dtype=np.float64), s, tuple(labels),
                       tuple(result.get('port_modes') or [label_mode_number(label) for label in labels]),
                       tuple(result.get('reference_planes') or [''] * len(labels)), normalization,
                       result.get('references') if normalization == 'power_wave' else None,
                       None if measured is None else tuple(bool(flag) for flag in measured),
                       str(result.get('phase_reference', '')), str(result.get('sparameter_source', '')))


def label_mode_number(label) -> int:
    """Mode number of a column label '<port>:<mode>' (em_fdfd_3d multi-mode ports; 'port' alone -> 1)."""
    head, _, tail = str(label).rpartition(':')
    return int(tail) if head and tail.isdigit() and int(tail) >= 1 else 1


# ---- Touchstone ----
def touchstone_comments(sp) -> list:
    """Comment lines naming the format, normalisation, ports (name | mode | plane) and phase reference; read back by
    from_touchstone."""
    lines = [f'open_sol S parameters{": " + sp.source if sp.source else ""} (exp(+j omega t), S_ij = out_i / in_j)']
    if sp.normalization == 'power':
        lines.append(f'normalization: power (power-normalised mode amplitudes, |S_ij|^2 = power transfer; reference '
                     f'{format(NOMINAL_REFERENCE, "g")} ohm is nominal: never renormalise)')
    else:
        lines.append('normalization: power_wave (power waves at the reference impedances)')
    for index, (name, mode, plane) in enumerate(zip(sp.ports, sp.modes, sp.reference_planes)):
        lines.append(f'port {index + 1}: {name} | mode {mode} | plane {plane}'.replace('\n', ' '))
    if sp.phase_reference:
        lines.append(f'phase reference: {sp.phase_reference}'.replace('\n', ' '))
    return lines


def touchstone_of(sp, version='2.0', data_format='RI', frequency_unit='GHz') -> str:
    """Touchstone text of a complete SParameters (ValueError otherwise) with touchstone_comments; 'power' data at
    the nominal reference (version 1.0 suffices), 'power_wave' at its references (differing ones need 2.0)."""
    from .touchstone import touchstone_text
    if not sp.complete:
        missing = [name for name, flag in zip(sp.ports, sp.measured) if not flag]
        raise ValueError(f'Touchstone needs every column; not measured: {", ".join(missing)} (merge_columns)')
    return touchstone_text(sp.frequency, sp.s, sp.touchstone_references(), version=version, data_format=data_format,
                           frequency_unit=frequency_unit, comments=touchstone_comments(sp))


def write_sparameters(path, sp, version='2.0', data_format='RI', frequency_unit='GHz'):
    """Write touchstone_of(sp) to path (extension '.s<n>p' recommended); returns the Path."""
    from pathlib import Path
    path = Path(path)
    path.write_text(touchstone_of(sp, version, data_format, frequency_unit), encoding='ascii', newline='\n')
    return path


def from_touchstone(data, normalization=None) -> SParameters:
    """SParameters of a core.touchstone.TouchstoneData: port names, modes, planes, normalisation and phase reference
    from touchstone_comments lines when present, else ports '1'.. 'n', modes 1 and normalization (default
    'power_wave' at the file references; pass 'power' for optical data written by another tool). Frequencies must be
    > 0 and ascending (a file with f = 0 is refused)."""
    count = data.s.shape[1]
    names, modes, planes, found, phase = [None] * count, [1] * count, [''] * count, None, ''
    for line in data.comments:
        port = _PORT_LINE.match(line)
        if port and 1 <= int(port.group(1)) <= count:
            index = int(port.group(1)) - 1
            names[index], modes[index], planes[index] = port.group(2), int(port.group(3)), port.group(4)
            continue
        norm = _NORMALIZATION_LINE.match(line)
        if norm and norm.group(1) in NORMALIZATIONS:
            found = norm.group(1)
        elif line.startswith('phase reference: '):
            phase = line[len('phase reference: '):]
    if any(name is None for name in names):
        names = [str(index + 1) for index in range(count)]
    chosen = normalization or found or 'power_wave'
    if normalization is not None and found is not None and normalization != found:
        raise ValueError(f'from_touchstone: the file says normalization {found!r}, {normalization!r} was asked')
    return SParameters(data.frequencies, data.s, tuple(names), tuple(modes), tuple(planes), chosen,
                       data.references if chosen == 'power_wave' else None, None, phase, 'touchstone file')


def read_sparameters(path, normalization=None) -> SParameters:
    """from_touchstone of a .sNp file (core.touchstone.read_touchstone)."""
    from .touchstone import read_touchstone
    return from_touchstone(read_touchstone(path), normalization)


def frequency_of_wavelength(wavelength) -> np.ndarray:
    """f = C0 / lambda [Hz] of vacuum wavelengths [m] (any shape)."""
    wavelength = np.asarray(wavelength, dtype=np.float64)
    if not (np.all(np.isfinite(wavelength)) and np.all(wavelength > 0.0)):
        raise ValueError('wavelengths must be finite and > 0 m')
    return C0 / wavelength


__all__ = ['SParameters', 'NORMALIZATIONS', 'NOMINAL_REFERENCE', 'SPARAMETER_FORMAT_VERSION', 'reciprocity_defect',
           'passivity_excess', 'unitarity_defect', 'column_power_excess', 'power_normalized', 'merge_columns',
           'mode_monitor_column', 'sparameters_from_waves', 'sparameter_result', 'has_sparameters',
           'sparameters_from_result', 'label_mode_number', 'touchstone_comments', 'touchstone_of', 'write_sparameters',
           'from_touchstone', 'read_sparameters', 'frequency_of_wavelength']
