"""Touchstone network files (.sNp, versions 1.0 and 2.0; RI / MA / DB data, frequency units, per-port real reference
impedances) of S-parameter sweeps, their reader, and the power-wave network conversions S -> Z / Y and the
renormalisation to other reference impedances; CPU only (numpy)."""
# S convention: power waves (Kurokawa) with reference impedances Z_r (real in a Touchstone file; complex allowed in the
# conversions): a = (V + Z_r I) / (2 sqrt(Re Z_r)), b = (V - Z_r* I) / (2 sqrt(Re Z_r)) (the peak-phasor factor sqrt(2)
# cancels in S), so Z = F^-1 (I - S)^-1 (S G + G*) F with F = diag(1 / (2 sqrt(Re Z_r))), G = diag(Z_r); for real
# references this is the pseudo-wave S of physics.em3d.fem_ports3d.renormalize_scattering. Data order per frequency:
# 1- and 2-port N11 [N21 N12 N22] on one line (2.0: [Two-Port Data Order] 21_12), 3 ports and more row by row, every
# matrix row starting a line, at most 4 pairs per line (valid in both versions). Version 1.0 has one reference for all
# ports: differing references need 2.0 ([Reference]) or a renormalisation first; complex references are refused.
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TOUCHSTONE_VERSIONS = ('1.0', '2.0')
DATA_FORMATS = ('RI', 'MA', 'DB')
FREQUENCY_UNITS = {'Hz': 1.0, 'kHz': 1e3, 'MHz': 1e6, 'GHz': 1e9}   # file unit -> Hz
_PAIRS_PER_LINE = 4
_REFERENCE_IMAG_RTOL = 1e-12     # |Im Z_r| / |Z_r| below this counts as real
_NUMBER_FORMAT = '.12e'
_FREQUENCY_FORMAT = '.16g'       # optical sweeps: ~193 THz with sub-MHz steps need >= 10 significant digits in Hz


def touchstone_extension(n_ports) -> str:
    """'.s<n>p' of an n-port file."""
    return f'.s{int(n_ports)}p'


def _check_s(s) -> np.ndarray:
    s = np.asarray(s, dtype=np.complex128)
    if s.ndim == 2:
        s = s[None]
    if s.ndim != 3 or s.shape[1] != s.shape[2] or s.shape[1] < 1:
        raise ValueError(f'S must be (n, n) or (f, n, n), got shape {s.shape}')
    if not np.all(np.isfinite(s)):
        raise ValueError('S has non-finite entries')
    return s


def _references(references, count) -> np.ndarray:
    values = np.broadcast_to(np.asarray(references, dtype=np.complex128), (count,)).copy()
    if not (np.all(np.isfinite(values)) and np.all(values.real > 0.0)):
        raise ValueError(f'reference impedances need finite values with Re > 0 ohm, got {values.tolist()}')
    return values


def s_to_z(s, references) -> np.ndarray:
    """Z [ohm] ((f, n, n) or (n, n) like s) of power-wave S at reference impedances (number or (n,); complex
    allowed)."""
    shaped = np.asarray(s).ndim == 2
    s = _check_s(s)
    count = s.shape[1]
    reference = _references(references, count)
    scale = 1.0 / (2.0 * np.sqrt(reference.real))                              # F diagonal
    identity = np.eye(count)
    right = s * reference[None, None, :] + np.diag(np.conj(reference))[None]   # S G + G*
    z = np.linalg.solve(identity[None] - s, right)                            # (I - S)^-1 (S G + G*)
    z = z * scale[None, None, :] / scale[None, :, None]                       # F^-1 (...) F
    return z[0] if shaped else z


def s_to_y(s, references) -> np.ndarray:
    """Y [S] = F^-1 (S G + G*)^-1 (I - S) F of power-wave S at reference impedances (finite at an open, S = I)."""
    shaped = np.asarray(s).ndim == 2
    s = _check_s(s)
    count = s.shape[1]
    reference = _references(references, count)
    scale = 1.0 / (2.0 * np.sqrt(reference.real))
    left = s * reference[None, None, :] + np.diag(np.conj(reference))[None]    # S G + G*
    y = np.linalg.solve(left, np.eye(count)[None] - s)                         # (S G + G*)^-1 (I - S)
    y = y * scale[None, None, :] / scale[None, :, None]
    return y[0] if shaped else y


def z_to_s(z, references) -> np.ndarray:
    """Power-wave S of Z [ohm] at reference impedances: S = F (Z - G*) (Z + G)^-1 F^-1."""
    z = np.asarray(z, dtype=np.complex128)
    shaped = z.ndim == 2
    z = z[None] if shaped else z
    count = z.shape[1]
    reference = _references(references, count)
    scale = 1.0 / (2.0 * np.sqrt(reference.real))
    left = z - np.diag(np.conj(reference))[None]
    right = z + np.diag(reference)[None]
    s = np.linalg.solve(np.swapaxes(right, 1, 2), np.swapaxes(left, 1, 2))    # (left right^-1)^T
    s = np.swapaxes(s, 1, 2) * scale[None, :, None] / scale[None, None, :]
    return s[0] if shaped else s


def renormalize(s, references, new_references) -> np.ndarray:
    """Power-wave S at new reference impedances, through the port voltages and currents per incident wave (finite
    at opens and shorts, where Z or Y is not): S' = Q P^-1 with P = F' (V + G' I), Q = F' (V - G'* I)."""
    shaped = np.asarray(s).ndim == 2
    s = _check_s(s)
    count = s.shape[1]
    reference = _references(references, count)
    new_reference = _references(new_references, count)
    new_scale = 1.0 / (2.0 * np.sqrt(new_reference.real))
    # a = F (V + G I), b = F (V - G* I): I = (I - S) a / sqrt(Re G) row-wise, V = a / F - G I
    current = (np.eye(count)[None] - s) / np.sqrt(reference.real)[None, :, None]
    voltage = np.diag(2.0 * np.sqrt(reference.real))[None] - reference[None, :, None] * current
    incident = new_scale[None, :, None] * (voltage + new_reference[None, :, None] * current)     # P
    reflected = new_scale[None, :, None] * (voltage - np.conj(new_reference)[None, :, None] * current)   # Q
    s_new = np.swapaxes(np.linalg.solve(np.swapaxes(incident, 1, 2), np.swapaxes(reflected, 1, 2)), 1, 2)
    return s_new[0] if shaped else s_new


def _real_references(references, count) -> np.ndarray:
    values = _references(references, count)
    if np.any(np.abs(values.imag) > _REFERENCE_IMAG_RTOL * np.abs(values)):
        raise ValueError(f'Touchstone reference impedances are real; got {values.tolist()}: renormalise to real '
                         'references first (core.touchstone.renormalize)')
    return values.real


def _pair_text(value, data_format) -> str:
    if data_format == 'RI':
        first, second = value.real, value.imag
    elif data_format == 'MA':
        first, second = abs(value), math.degrees(np.angle(value))
    else:
        first = 20.0 * math.log10(abs(value)) if abs(value) > 0.0 else -400.0
        second = math.degrees(np.angle(value))
    return f'{format(float(first), _NUMBER_FORMAT)} {format(float(second), _NUMBER_FORMAT)}'


def _frequency_rows(frequency_text, matrix, data_format) -> list:
    """Data lines of one frequency (module header order)."""
    count = matrix.shape[0]
    if count <= 2:
        values = [matrix[0, 0]] if count == 1 else [matrix[0, 0], matrix[1, 0], matrix[0, 1], matrix[1, 1]]
        return [' '.join([frequency_text] + [_pair_text(value, data_format) for value in values])]
    rows = []
    for row in range(count):
        pairs = [_pair_text(value, data_format) for value in matrix[row]]
        for start in range(0, count, _PAIRS_PER_LINE):
            head = frequency_text if row == 0 and start == 0 else ' ' * len(frequency_text)
            rows.append(' '.join([head] + pairs[start:start + _PAIRS_PER_LINE]))
    return rows


def touchstone_text(frequencies, s, references, version='1.0', data_format='RI', frequency_unit='GHz',
                    comments=()) -> str:
    """Touchstone text of S (f, n, n) at frequencies (f,) [Hz] ascending, real references (number or (n,)) [ohm];
    version '1.0' (one reference) / '2.0', data RI / MA / DB, frequency_unit Hz / kHz / MHz / GHz; comments = lines
    written as '! ...'. ValueError on bad input (module header)."""
    s = _check_s(s)
    frequencies = np.asarray(frequencies, dtype=np.float64).reshape(-1)
    count = s.shape[1]
    if frequencies.shape != (s.shape[0],):
        raise ValueError(f'{frequencies.size} frequencies for {s.shape[0]} S matrices')
    if not (np.all(np.isfinite(frequencies)) and np.all(frequencies >= 0.0) and np.all(np.diff(frequencies) > 0.0)):
        raise ValueError('Touchstone frequencies must be finite, >= 0 and strictly ascending')
    if version not in TOUCHSTONE_VERSIONS or data_format not in DATA_FORMATS or frequency_unit not in FREQUENCY_UNITS:
        raise ValueError(f'version {version!r} / format {data_format!r} / unit {frequency_unit!r}: valid '
                         f'{TOUCHSTONE_VERSIONS} / {DATA_FORMATS} / {tuple(FREQUENCY_UNITS)}')
    reference = _real_references(references, count)
    if version == '1.0' and not np.allclose(reference, reference[0], rtol=1e-12, atol=0.0):
        raise ValueError(f'Touchstone 1.0 has one reference impedance for every port, got {reference.tolist()}: use '
                         "version '2.0' or renormalise")
    lines = [f'! {line}' for comment in comments for line in str(comment).splitlines()]
    option = f'# {frequency_unit.upper()} S {data_format} R {format(float(reference[0]), ".16g")}'
    if version == '2.0':
        lines += ['[Version] 2.0', option, f'[Number of Ports] {count}']
        if count == 2:
            lines.append('[Two-Port Data Order] 21_12')
        lines += [f'[Number of Frequencies] {len(frequencies)}',
                  '[Reference] ' + ' '.join(format(float(value), '.16g') for value in reference), '[Network Data]']
    else:
        lines.append(option)
    scale = FREQUENCY_UNITS[frequency_unit]
    frequency_texts = [format(float(frequency) / scale, _FREQUENCY_FORMAT) for frequency in frequencies]
    if len(set(frequency_texts)) != len(frequency_texts):
        raise ValueError(f'Touchstone: frequencies closer than {_FREQUENCY_FORMAT} resolves in {frequency_unit}')
    for frequency_text, matrix in zip(frequency_texts, s):
        lines += _frequency_rows(frequency_text, matrix, data_format)
    if version == '2.0':
        lines.append('[End]')
    return '\n'.join(lines) + '\n'


def write_touchstone(path, frequencies, s, references, version='1.0', data_format='RI', frequency_unit='GHz',
                     comments=()) -> Path:
    """Write touchstone_text to path (its extension should be touchstone_extension(n)); returns the path."""
    path = Path(path)
    path.write_text(touchstone_text(frequencies, s, references, version, data_format, frequency_unit, comments),
                    encoding='ascii', newline='\n')
    return path


@dataclass(frozen=True, eq=False)
class TouchstoneData:
    """A parsed Touchstone file: frequencies (f,) [Hz], s (f, n, n) complex128, references (n,) [ohm], version, data
    format, comments (text after '!')."""
    frequencies: np.ndarray
    s: np.ndarray
    references: np.ndarray
    version: str
    data_format: str
    comments: tuple


def _pair_value(first, second, data_format) -> complex:
    if data_format == 'RI':
        return complex(first, second)
    magnitude = first if data_format == 'MA' else 10.0 ** (first / 20.0)
    return magnitude * complex(math.cos(math.radians(second)), math.sin(math.radians(second)))


def parse_touchstone(text, n_ports=None) -> TouchstoneData:
    """TouchstoneData of Touchstone text (S parameters; versions 1.0 / 2.0); n_ports default from [Number of Ports],
    else ValueError (1.0 files take it from the .sNp extension: read_touchstone)."""
    comments, numbers, references = [], [], None
    version, unit, data_format, reference_line = '1.0', 'GHz', 'MA', 50.0
    collecting_reference = False
    network_done = False       # past the network data: [Noise Data], [End] or 1.0 noise rows (frequency restarts)
    expected_frequencies = None
    for raw in text.splitlines():
        line, _, comment = raw.partition('!')
        if comment.strip() or raw.lstrip().startswith('!'):
            comments.append(comment.strip())
        line = line.strip()
        if not line or network_done:
            continue
        if line.startswith('#'):
            tokens = line[1:].upper().split()
            for index, token in enumerate(tokens):
                if token in (unit_name.upper() for unit_name in FREQUENCY_UNITS):
                    unit = next(name for name in FREQUENCY_UNITS if name.upper() == token)
                elif token in DATA_FORMATS:
                    data_format = token
                elif token == 'R' and index + 1 < len(tokens):
                    reference_line = float(tokens[index + 1])
                elif token in ('Y', 'Z', 'H', 'G'):
                    raise ValueError(f'Touchstone: only S-parameter files are read, got {token}')
            continue
        if line.startswith('['):
            keyword, _, rest = line.partition(']')
            keyword = keyword[1:].strip().lower()
            collecting_reference = False
            if keyword == 'version':
                version = rest.strip()
            elif keyword == 'number of ports':
                n_ports = int(rest.split()[0])
            elif keyword == 'reference':
                references = [float(value) for value in rest.split()]
                collecting_reference = True
            elif keyword == 'two-port data order' and rest.strip() != '21_12':
                raise ValueError(f'Touchstone: two-port data order {rest.strip()} is not read (21_12 only)')
            elif keyword == 'number of frequencies':
                expected_frequencies = int(rest.split()[0])
            elif keyword in ('noise data', 'end'):
                network_done = True
            continue
        if collecting_reference and n_ports is not None and len(references) < n_ports:
            references += [float(value) for value in line.split()]
            continue
        values = [float(value) for value in line.split()]
        if n_ports is not None and numbers:
            block = 1 + 2 * n_ports * n_ports
            if len(numbers) % block == 0 and values[0] <= numbers[-block]:   # 1.0 noise rows restart the frequency
                network_done = True
                continue
        numbers += values
    if n_ports is None:
        raise ValueError('Touchstone: the number of ports is unknown (no [Number of Ports]; pass n_ports)')
    block = 1 + 2 * n_ports * n_ports
    if len(numbers) % block:
        raise ValueError(f'Touchstone: {len(numbers)} numbers are no whole number of {block}-number frequency blocks')
    table = np.asarray(numbers, dtype=np.float64).reshape(-1, block)
    if expected_frequencies is not None and len(table) != expected_frequencies:
        raise ValueError(f'Touchstone: [Number of Frequencies] {expected_frequencies}, but {len(table)} frequency '
                         'blocks were read')
    s = np.empty((len(table), n_ports, n_ports), dtype=np.complex128)
    for row, values in enumerate(table):
        pairs = [_pair_value(values[1 + 2 * k], values[2 + 2 * k], data_format) for k in range(n_ports * n_ports)]
        if n_ports == 2:
            s[row] = [[pairs[0], pairs[2]], [pairs[1], pairs[3]]]
        else:
            s[row] = np.reshape(pairs, (n_ports, n_ports))
    reference = np.full(n_ports, reference_line) if references is None else np.asarray(references, dtype=np.float64)
    if reference.shape != (n_ports,):
        raise ValueError(f'Touchstone: {reference.size} reference impedances for {n_ports} ports')
    return TouchstoneData(frequencies=table[:, 0] * FREQUENCY_UNITS[unit], s=s, references=reference,
                          version=version, data_format=data_format, comments=tuple(comments))


def read_touchstone(path) -> TouchstoneData:
    """TouchstoneData of a .sNp file (the port count from [Number of Ports], else the extension)."""
    path = Path(path)
    suffix = path.suffix.lower()
    n_ports = int(suffix[2:-1]) if len(suffix) > 3 and suffix[1] == 's' and suffix[-1] == 'p' and \
        suffix[2:-1].isdigit() else None
    text = path.read_text(encoding='ascii', errors='replace')
    try:
        return parse_touchstone(text, n_ports)
    except ValueError as exc:
        raise ValueError(f'{path}: {exc}') from exc
