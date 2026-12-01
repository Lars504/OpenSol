"""Self-test of zero-thickness PEC sheets in the tetrahedral Nedelec path: a sheet splitting a PEC box cavity on a
builtin Kuhn mesh (no gmsh) resonates as the two half cavities (CPU, specs() empty, check({}))."""
import math

import numpy as np

from ...core.constants import C0, PEC_SHEET
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import failed_count_result

_LENGTH = 1e-6                        # L [m]: the box is L x L/2 x 2L, the sheet at z = L covers the whole section
_UNIT = (math.pi / _LENGTH) ** 2      # k^2 in units of (pi / L)^2
_CELLS = (4, 2, 8)                    # Kuhn cells (h = L / 4): z = L is a grid plane
_TARGET = 1.6                         # target k^2 / _UNIT, between the full box's TE101 (1.25) and the halves' (2.0)
_RESONANCES = 3
_HALF_TE101 = 2.0                     # halves L x L/2 x L: (pi / L)^2 (1 + 1), one per half (degenerate pair)
_FULL_TE101 = 1.25                    # the box without the sheet: (pi / L)^2 (1 + 1/4)
_K2_RTOL = 3e-2                       # degree 2 at k h ~ 1.1 (estimate: em3d_fem_pec_cube's coarse errors)
_ABSENT_BELOW = 1.7                   # with the sheet no resonance below this k^2 / _UNIT (TE101 of the full box gone)


def _cavity(with_sheet):
    """FEMPhysics3D (degree 2, PEC walls) of the L x L/2 x 2L Kuhn box, with the full-section PEC sheet at z = L."""
    from dataclasses import replace

    from ...fem.mesh3d import structured_box_mesh
    from ...fem.sheets3d import Sheet, sheet_faces
    from .boundaries3d import BoundaryConfig3D
    from .fem3d import FEMPhysics3D

    lengths = (_LENGTH, 0.5 * _LENGTH, 2.0 * _LENGTH)
    mesh = structured_box_mesh(*(np.linspace(0.0, length, count + 1) for length, count in zip(lengths, _CELLS)))
    if with_sheet:
        septum = Sheet('septum', PEC_SHEET, 2, _LENGTH, ((0.0, 0.0), (lengths[0], 0.0), (lengths[0], lengths[1]),
                                                        (0.0, lengths[1])))
        mesh = replace(mesh, sheets=sheet_faces(mesh, [septum]))
    config = BoundaryConfig3D({face: 'pec' for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi')})
    wavelength = 2.0 * math.pi / (math.sqrt(_TARGET * _UNIT))
    return FEMPhysics3D(mesh, config, element_order=2, wavelength=wavelength)


def _found_k2(physics):
    """Sorted k^2 / _UNIT of the resonances nearest the target."""
    solve = physics.solve_eigenfrequencies(_RESONANCES)
    return np.sort([(complex(resonance.omega).real / C0) ** 2 / _UNIT for resonance in solve.resonances])


def _check_sheet_cavity(_):
    """With the sheet: the two lowest resonances are the halves' TE101 (2.0), none below 1.7; without it the full
    box's TE101 (1.25) is found (the comparison sees the sheet); sheet dofs pinned."""
    split, whole = _cavity(True), _cavity(False)
    with_sheet, without_sheet = _found_k2(split), _found_k2(whole)
    halves = with_sheet[:2] if len(with_sheet) >= 2 else np.array([math.inf, math.inf])
    checks = {'found': (float(abs(len(with_sheet) - _RESONANCES) + abs(len(without_sheet) - _RESONANCES)), 0.0),
              'halves_te101': (float(np.max(np.abs(halves / _HALF_TE101 - 1.0))), _K2_RTOL),
              'nothing_below': (float(np.sum(with_sheet < _ABSENT_BELOW)), 0.0),
              'full_te101': (abs(float(without_sheet[0]) / _FULL_TE101 - 1.0) if len(without_sheet) else math.inf,
                             _K2_RTOL),
              'sheet_pins_dofs': (float(not split.n_unknowns < whole.n_unknowns), 0.0)}
    details = {'with_sheet_k2': with_sheet.tolist(), 'without_sheet_k2': without_sheet.tolist(),
               'unknowns': [split.n_unknowns, whole.n_unknowns]}
    return failed_count_result(checks, details)


SHEETS_3D_CASES = (
    SelfTestCase(
        name='em3d_fem_pec_sheet_cavity',
        label='PEC sheet splitting a tetrahedral cavity',
        description=(
            'FEMPhysics3D (Nedelec degree 2, builtin Kuhn mesh 4 x 2 x 8 cells, no gmsh) of a PEC box L x L/2 x 2L '
            'with a zero-thickness PEC sheet (fem.sheets3d, TetrahedronMesh.sheets) on z = L over the whole '
            f'section, {_RESONANCES} resonances near k^2 = {_TARGET:g} (pi / L)^2: the two lowest are the half '
            f'cavities\' TE101, k^2 = {_HALF_TE101:g} (pi / L)^2, within {_K2_RTOL:g}, none below {_ABSENT_BELOW:g}; '
            f'without the sheet the full box\'s TE101 ({_FULL_TE101:g}) is found within {_K2_RTOL:g}, and the sheet '
            'pins dofs. error = failed sub-checks, tolerance 0. Written, not run.'),
        specs=lambda: {},
        check=_check_sheet_cavity,
        max_wall_time=300.0),
)
