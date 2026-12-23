"""Parameters per length of a microwave line from solved cross-sections (plain result tables, host numpy): the terminal
matrices of the 2D field physics reduced to one mode of the line, and a TransmissionLine from them.

Quasi-TEM: the transverse electric field and the longitudinal current are solved apart, each at the same frequency,
    dV/dz = -Z I    Z = R + j omega L [ohm/m]   impedance_matrix of magnetic_fields_ac (planar): skin and proximity
                                                effect and eddy currents in a conducting substrate
    dI/dz = -Y V    Y = G + j omega C [S/m]     admittance_matrix of electric_currents_ac (planar): dielectric loss
                                                and conduction, or capacitance_matrix of electrostatics (no loss)
(or both from one line_parameters result of electric_currents_ac: line_from_parameters), which holds while the
cross-section is far smaller than the wavelength in it. Lossless metals of a line without magnetic media need one physics
only: L = 1 / (c^2 C_0) with C_0 of the same conductors in vacuum (inductance_from_vacuum); it leaves out the resistance
and the internal inductance.

One mode. Conductors carry potentials (or voltage drops per length) and charges (currents); those named together are
tied (equal potential: bond wires, bridges or symmetry). `signal` carries +1, `ground` -1, `neutral` 0 in total. With
the incidence matrix E of the groups and v = (1, -1, 0),
    Z = v^T (E^T Z_n^-1 E)^-1 v,    1 / Y = v^T (E^T Y_n E)^-1 v
Without `ground` the return is the reference of the solution: grounds and held faces of the electric physics, magnetic
insulation (A = 0, a perfectly conducting shield) of the magnetic one; both must then stand for the same metal. With
`ground` the reference carries no net charge or current, as for a shield that is not connected.
    coplanar line:       signal 's', ground ('g1', 'g2')
    differential pair:   signal 'p', ground 'n', neutral ('g1', 'g2')      (Z and Y of the voltage between p and n)
Name a conductor alike in both physics. Symmetry planes: every matrix counts the unfolded conductors, and a matrix with
conductors of different mirror factors is not symmetric: refused, draw the whole cross-section."""
import math

import numpy as np

from ..core.constants import C0
from ..core.model_check import SCRIPT_STRICT
from .signals import not_negative
from .travelling_wave import TransmissionLine

_RECIPROCITY = 1e-3                      # largest |M - M^T| over |M|: solver error stays far below
_NO_REFERENCE = 1e-9                     # row sums this small beside the entries: a matrix without a reference
_SAME_FREQUENCY = 1e-9


def _as_names(names) -> tuple:
    return (names,) if isinstance(names, str) else tuple(names)


def _groups(names, matrix, signal, ground, neutral) -> tuple:
    """(symmetric complex matrix (n, n), incidence E (n, k), v (k,)) of the module header."""
    names, groups = _as_names(names), [_as_names(group) for group in (signal, ground, neutral)]
    matrix = np.asarray(matrix, dtype=np.complex128)
    if matrix.shape != (len(names), len(names)) or not np.all(np.isfinite(matrix)):
        raise ValueError(f'line parameters: needs a finite matrix ({len(names)}, {len(names)}) of the conductors '
                         f'{", ".join(names)}, got shape {matrix.shape}')
    given = [name for group in groups for name in group]
    if not groups[0] or len(set(given)) != len(given) or set(given) != set(names):
        raise ValueError(f'line parameters: signal, ground and neutral must name every conductor once; the matrix '
                         f'holds {", ".join(names)}, given {", ".join(given) or "none"}')
    if np.max(np.abs(matrix - matrix.T)) > _RECIPROCITY * np.max(np.abs(matrix)):
        raise ValueError('line parameters: the matrix is not symmetric (conductors of different mirror factors at a '
                         'symmetry plane: draw the whole cross-section)')
    used = [(group, weight) for group, weight in zip(groups, (1.0, -1.0, 0.0)) if group]
    incidence = np.array([[float(name in group) for group, _ in used] for name in names])
    return 0.5 * (matrix + matrix.T), incidence, np.array([weight for _, weight in used])


def _between(grouped, weights) -> complex:
    """v^T M^-1 v of the grouped admittance-type matrix M (k, k)."""
    size = np.max(np.abs(grouped))
    if np.max(np.abs(grouped.sum(axis=1))) <= _NO_REFERENCE * size:      # no reference: only differences are defined
        if abs(np.sum(weights)) > 0.5:
            raise ValueError('line parameters: the solution has no reference (no ground): name the ground conductors')
        grouped = grouped + size                                         # fixes the common part, which v does not see
    return complex(weights @ np.linalg.solve(grouped, weights))


def loop_impedance(names, impedance, signal, ground=(), neutral=()) -> complex:
    """R + j omega L [ohm/m] of the mode (module header) from the impedance matrix (n, n) [ohm/m] of the conductors."""
    matrix, incidence, weights = _groups(names, impedance, signal, ground, neutral)
    return _between(incidence.T @ np.linalg.solve(matrix, incidence), weights)


def loop_admittance(names, admittance, signal, ground=(), neutral=()) -> complex:
    """G + j omega C [S/m] of the mode (module header) from the Maxwell admittance matrix (n, n) [S/m]; a capacitance
    matrix [F/m] gives the capacitance."""
    matrix, incidence, weights = _groups(names, admittance, signal, ground, neutral)
    return 1.0 / _between(incidence.T @ matrix @ incidence, weights)


def inductance_from_vacuum(vacuum_capacitance):
    """L = 1 / (c^2 C_0) [H/m] of a line of lossless metals and no magnetic media, C_0 [F/m] the capacitance of the same
    conductors with every permittivity 1. With a skin-effect resistance R add its internal inductance R / omega, else
    the line is not causal and its Verilog-A fit is refused."""
    return 1.0 / (C0 ** 2 * np.asarray(vacuum_capacitance, dtype=np.float64))


def _units(table, unit, owner) -> None:
    if unit not in table.get('units', ()):
        raise ValueError(f'line_from_fields: {owner} must be per metre of a planar cross-section ({unit}), its units '
                         f'are {table.get("units")}')


def _as_tables(tables, owner) -> list:
    tables = [tables] if isinstance(tables, dict) else list(tables)
    if not tables or not all(isinstance(table, dict) for table in tables):
        raise ValueError(f'line_from_fields: {owner} must be result tables, one per frequency (a failed sweep value '
                         'has none: leave it out in both lists)')
    return tables


def line_from_fields(impedances, admittances, signal, ground=(), neutral=(), loss_tangent=0.0,
                     model_check=SCRIPT_STRICT) -> TransmissionLine:
    """TransmissionLine from the results of a cross-section model, one per frequency of a sweep:

        impedances = results.sweep_result('magnetic', 'Z')        # impedance_matrix, planar magnetic_fields_ac
        admittances = results.sweep_result('currents', 'Y')       # admittance_matrix, planar electric_currents_ac
        line = line_from_fields(impedances, admittances, 's', ('g1', 'g2'))

    or admittances = one capacitance_matrix result of electrostatics, taken at every frequency with G = omega C
    loss_tangent. signal, ground, neutral: conductor names (module header), the same in both physics."""
    impedances, admittances = _as_tables(impedances, 'impedances'), _as_tables(admittances, 'admittances')
    loss_tangent = not_negative('loss_tangent', loss_tangent)
    impedances = sorted(impedances, key=lambda table: float(table['frequency']))
    frequency = np.array([float(table['frequency']) for table in impedances])
    omega = 2.0 * math.pi * frequency
    series = []
    for table, w in zip(impedances, omega):
        _units(table, 'Ohm/m', 'impedances')
        matrix = np.asarray(table['resistance']) + 1j * w * np.asarray(table['inductance'])
        series.append(loop_impedance(table['names'], matrix, signal, ground, neutral))
    if len(admittances) == 1 and 'frequency' not in admittances[0]:
        table = admittances[0]
        _units(table, 'F/m', 'admittances')
        farads = loop_admittance(table['names'], table['capacitance'], signal, ground, neutral).real
        shunt = omega * farads * (loss_tangent + 1j)
    else:
        if loss_tangent:
            raise ValueError('line_from_fields: loss_tangent goes with a capacitance_matrix; an admittance_matrix '
                             'holds the loss of its materials')
        admittances = sorted(admittances, key=lambda table: float(table['frequency']))
        second = np.array([float(table['frequency']) for table in admittances])
        if second.shape != frequency.shape or np.any(np.abs(second - frequency) > _SAME_FREQUENCY * frequency):
            raise ValueError(f'line_from_fields: impedances and admittances must hold the same frequencies, got '
                             f'{frequency.tolist()} and {second.tolist()}')
        shunt = []
        for table, w in zip(admittances, omega):
            if 'thickness' not in table:
                raise ValueError('line_from_fields: admittances must come from a planar electric_currents_ac (the '
                                 "result names its 'thickness')")
            matrix = (np.asarray(table['conductance']) + 1j * w * np.asarray(table['capacitance'])) / table['thickness']
            shunt.append(loop_admittance(table['names'], matrix, signal, ground, neutral))
    series, shunt = np.array(series), np.array(shunt)
    return TransmissionLine(frequency, series.real, series.imag / omega, shunt.real, shunt.imag / omega,
                            model_check=model_check)


def line_from_parameters(result, signal, ground=(), neutral=(), model_check=SCRIPT_STRICT) -> TransmissionLine:
    """TransmissionLine from one line_parameters result of a planar electric_currents_ac, which holds both matrices at
    all its frequencies:

        line = line_from_parameters(results.result('currents', 'line'), 's')

    signal, ground, neutral: names of its lines (module header; the grounds of the model are the reference)."""
    matrices = {}
    for name, unit in (('resistance', 'Ohm/m'), ('inductance', 'H/m'), ('conductance', 'S/m'), ('capacitance', 'F/m')):
        if name not in result or unit not in result.get('units', ()):
            raise ValueError('line_from_parameters: needs the result table of a line_parameters feature')
        matrices[name] = np.asarray(result[name], dtype=np.float64)
    frequency = np.asarray(result['frequency'], dtype=np.float64)
    omega, names = 2.0 * math.pi * frequency, result['names']
    series = np.array([loop_impedance(names, r + 1j * w * x, signal, ground, neutral)
                       for r, x, w in zip(matrices['resistance'], matrices['inductance'], omega)])
    shunt = np.array([loop_admittance(names, g + 1j * w * c, signal, ground, neutral)
                      for g, c, w in zip(matrices['conductance'], matrices['capacitance'], omega)])
    return TransmissionLine(frequency, series.real, series.imag / omega, shunt.real, shunt.imag / omega,
                            model_check=model_check)
