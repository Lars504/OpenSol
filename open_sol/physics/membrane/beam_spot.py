"""Beam-spot optomechanical coupling of membrane vibration modes (membrane in the middle of a Fabry-Perot cavity, beam
normal to the film): per resonance of the last eigen-solve the overlap of a Gaussian intensity spot with the mode, the
effective mass and zero-point motion of the spot-averaged displacement and the vacuum coupling g0; the runtime of the
beam_spot_coupling feature (triangle meshes)."""
# Unit-power spot I(r) = 2 / (pi w^2) exp(-2 |r - r0|^2 / w^2) (w the 1/e^2 intensity radius). Mode u (peak |u| 1):
# overlap O = |int I u dA| / max |u| (the displacement the beam reads per unit peak), m_eff = int rho_s |u|^2 dA / O^2
# (rho_s the areal density; the kinetic energy of the spot-averaged coordinate), x_zpf = sqrt(hbar / (2 m_eff Omega)).
# Optics (Thompson et al. 2008, membrane in the middle): field reflectivity of the film as a lossless dielectric slab,
# |r| = |(n^2 - 1) sin(n k d)| / |(n^2 + 1) sin(n k d) + 2 j n cos(n k d)| (k = 2 pi / lambda, d the thickness); the
# largest cavity frequency pull dw_c / dx = 2 |r| w_c / L (w_c = 2 pi c / lambda, L the cavity length), or a given pull
# [Hz/m]; g0 / (2 pi) = (dw_c / dx) x_zpf / (2 pi). Quadrature: the degree 6 triangle rule on the window elements that
# are no hole (spot_fraction is the share of the beam on the film; the light that misses it reads no motion, and its
# clipping at the frame is not modelled: below WARN_SPOT_FRACTION a warning).
import math

import numpy as np

from ...core.constants import C0, HBAR
from ...core.memory_estimate import FLOAT64_BYTES, INT64_BYTES

BEAM_SPOT_COLUMNS = ('mechanical_mode', 'frequency', 'spot_overlap', 'effective_mass', 'zero_point_motion',
                     'reflectivity', 'g0')
BEAM_SPOT_UNITS = ('1', 'Hz', '1', 'kg', 'm', '1', 'Hz')
_DEGREE = 6
WARN_SPOT_FRACTION = 0.5   # share of the beam power on the film below which the spot mostly misses it (warning)
# waist below this many element sizes (edge of the equilateral triangle of the element's area): the Gaussian is
# under-resolved by the mode interpolation and the quadrature (validation warning from the mesh estimate, run note)
SPOT_RESOLUTION_ELEMENTS = 2.0
_POINT_FLOATS = 8     # float64 per quadrature point held together in _quadrature: points 2, det 1, J^-1 4, weights 1
_ELEMENT_INTS = 5     # int64 per kept element: keep, elements, P1 element dofs (3; P2 adds 3)


def beam_spot_host_bytes(n_elements) -> int:
    """Host bytes of one table evaluation at its peak (inside _quadrature) over n_elements window elements: the degree
    6 rule's points, Jacobians and weights of every element plus its index rows."""
    from ...fem.quadrature import triangle_rule
    points = int(triangle_rule(_DEGREE).weights.size)
    return int(n_elements) * (_POINT_FLOATS * FLOAT64_BYTES * points + _ELEMENT_INTS * INT64_BYTES)


def equilateral_edge(area):
    """Edge [m] of the equilateral triangle of the given area(s) [m^2]: the element size the resolution rule uses."""
    return np.sqrt(4.0 * np.asarray(area, dtype=np.float64) / math.sqrt(3.0))


def slab_reflectivity(index, thickness, wavelength) -> float:
    """|r| of a lossless dielectric film (refractive index, thickness [m]) in vacuum at normal incidence."""
    phase = 2.0 * math.pi * float(index) * float(thickness) / float(wavelength)
    square = float(index) ** 2
    return abs((square - 1.0) * math.sin(phase)) / abs(complex((square + 1.0) * math.sin(phase),
                                                               2.0 * float(index) * math.cos(phase)))


def frequency_pull(values) -> tuple:
    """(dw_c / dx [rad/s/m], |r|): 2 pi x a given frequency_pull [Hz/m] (> 0), else 2 |r| w_c / L."""
    reflectivity = slab_reflectivity(values['membrane_index'], values['membrane_thickness'], values['wavelength'])
    if values['frequency_pull'] > 0.0:
        return 2.0 * math.pi * float(values['frequency_pull']), reflectivity
    omega_cavity = 2.0 * math.pi * C0 / float(values['wavelength'])
    return 2.0 * reflectivity * omega_cavity / float(values['cavity_length']), reflectivity


class BeamSpotCoupling:
    """Runtime of a beam_spot_coupling feature: its resolved values and the table of the last eigen-solve (computed on
    the first result read, kept while that solve is the solver's); film_warnings runs when the solver is finalized."""

    def __init__(self, name, values):
        self.name = name
        self.values = dict(values)
        self._kept = None   # (eigen_solve, table)

    def table(self, solver) -> dict:
        solve = getattr(solver, 'eigen_solve', None)
        if solve is None:
            raise ValueError(f"beam_spot_coupling '{self.name}': not solved yet (run an eigenfrequency study)")
        if self._kept is not None and self._kept[0] is solve:
            return self._kept[1]
        table = self._evaluate(solver, solve)
        self._kept = (solve, table)
        return table

    def _quadrature(self, solver, label):
        """(element dofs (m, n), basis (q, n), points (m, q, 2), weights (m, q), areal density (m,)) of the window
        elements that are no hole."""
        from ...fem.elements import element_geometry, lagrange_basis
        from ...fem.quadrature import triangle_rule
        dofs = solver.full_dofs
        coefficients = solver._read_coefficients()
        membrane = np.asarray(solver._window, dtype=bool) & ~np.asarray(coefficients.hole, dtype=bool)
        keep = np.flatnonzero(membrane[dofs.elements])
        if keep.size == 0:
            raise ValueError(f'{label}: no membrane element in the window')
        elements = dofs.elements[keep]
        rule = triangle_rule(_DEGREE)
        geometry = element_geometry(dofs.mesh, elements, rule.points, dofs.geometry_order)
        weights = rule.weights[None, :] * np.abs(geometry.determinant)
        basis = lagrange_basis(dofs.order, rule.points)[0]
        return (dofs.element_dofs[keep], basis, geometry.points, weights,
                np.asarray(coefficients.density, dtype=np.float64)[elements])

    def _spot(self, solver):
        """(x0, y0) [m]: the given spot, else the centre of the window's bounding box."""
        x_value, y_value = self.values.get('spot_x'), self.values.get('spot_y')
        if x_value is not None and y_value is not None:
            return float(x_value), float(y_value)
        mesh = solver.domain.mesh
        corners = np.asarray(mesh.points)[np.asarray(mesh.triangles)[np.asarray(solver._window, dtype=bool)]]
        low, high = corners.reshape(-1, 2).min(axis=0), corners.reshape(-1, 2).max(axis=0)
        centre = 0.5 * (low + high)
        return (float(centre[0]) if x_value is None else float(x_value),
                float(centre[1]) if y_value is None else float(y_value))

    def _on_film(self, solver, label):
        """_quadrature's tuple, the spot (x0, y0) [m], the squared distances to it [m^2] and the intensity [1/m^2] at
        the points, and the share of the beam power on the film."""
        quadrature = self._quadrature(solver, label)
        points, weights = quadrature[2], quadrature[3]
        x0, y0 = self._spot(solver)
        waist = float(self.values['waist'])
        squared_distance = (points[..., 0] - x0) ** 2 + (points[..., 1] - y0) ** 2
        intensity = (2.0 / (math.pi * waist * waist)) * np.exp(-2.0 * squared_distance / (waist * waist))
        return quadrature, (x0, y0), squared_distance, intensity, float(np.sum(weights * intensity))

    def _fraction_warning(self, spot, spot_fraction):
        """Warning text of a spot that mostly misses the film, else None."""
        if spot_fraction >= WARN_SPOT_FRACTION:
            return None
        return (f"only {spot_fraction:.3g} of the beam power falls on the membrane at spot ({spot[0]:.6g}, "
                f"{spot[1]:.6g}) m with waist {float(self.values['waist']):.3g} m: the rest reads no motion, so "
                'spot_overlap and g0 are small and effective_mass large, and the light clipped at the frame (cavity '
                'loss) is not modelled; move the spot onto the film or shrink the waist')

    def film_warnings(self, solver) -> list:
        """Build warnings (solver finalize): a spot that mostly misses the film."""
        label = f"beam_spot_coupling '{self.name}'"
        _, spot, _, _, spot_fraction = self._on_film(solver, label)
        text = self._fraction_warning(spot, spot_fraction)
        return [] if text is None else [f'{label}: {text}']

    def _evaluate(self, solver, solve) -> dict:
        label = f"beam_spot_coupling '{self.name}'"
        if getattr(solver, 'bloch_wavenumbers', None):
            raise ValueError(f'{label}: not available in a Bloch cell (periodic axes): a spot reads one film')
        if any(getattr(solver, name, None) for name in ('_face_symmetries', '_face_odd_mirrors',
                                                         '_symmetry_edge_sets')):
            raise ValueError(f'{label}: not available with symmetry / antisymmetry faces (the spot would read a '
                             'mirrored film)')
        quadrature, (x0, y0), squared_distance, intensity, spot_fraction = self._on_film(solver, label)
        local, basis, _, weights, density = quadrature
        waist = float(self.values['waist'])
        notes = ['g0 is the largest pull of the membrane-in-the-middle cavity (2 |r| w_c / L) unless frequency_pull '
                 'is given; the film is taken as a lossless dielectric slab']
        missed = self._fraction_warning((x0, y0), spot_fraction)
        if missed is not None:
            notes.append(missed)
        # element size at the spot: the largest element with a quadrature point inside the waist (else the nearest)
        within = (squared_distance <= waist * waist).any(axis=1)
        spot_elements = within if within.any() else squared_distance.min(axis=1) == squared_distance.min()
        size = float(equilateral_edge(weights[spot_elements].sum(axis=1)).max())
        if waist < SPOT_RESOLUTION_ELEMENTS * size:
            notes.append(f'under-resolved spot: waist {waist:.3g} m < {SPOT_RESOLUTION_ELEMENTS:g} x the element size '
                         f'{size:.3g} m at the spot (largest element there): spot_overlap, effective_mass and g0 carry '
                         'an interpolation and quadrature error; refine the mesh at the spot')
        pull, reflectivity = frequency_pull(self.values)
        n_dofs = int(solver.full_dofs.n_dofs)
        rows = []
        for number, resonance in enumerate(solve.resonances, start=1):
            field = np.asarray(resonance.field).reshape(-1)[:n_dofs]   # a stretched rest shape has unknowns behind
            if field.size != n_dofs:
                raise ValueError(f'{label}: resonance {number} has {field.size} values, not the {n_dofs} membrane '
                                 'dofs')
            peak = float(np.max(np.abs(field)))
            omega = float(np.real(resonance.omega))
            if not (peak > 0.0 and omega > 0.0):
                raise ValueError(f'{label}: resonance {number} has no displacement or omega <= 0')
            values = np.einsum('qn,mn->mq', basis, field[local]) / peak
            overlap = abs(complex(np.sum(weights * intensity * values)))
            modal_mass = float(np.sum(weights * density[:, None] * np.abs(values) ** 2))
            if overlap > 0.0:
                effective_mass = modal_mass / overlap / overlap   # overlap^2 underflows for a spot far off the film
                zero_point = math.sqrt(HBAR / (2.0 * effective_mass * omega))
            else:   # a node at the spot: the beam reads no motion
                effective_mass, zero_point = math.inf, 0.0
            rows.append([number, omega / (2.0 * math.pi), overlap, effective_mass, zero_point, reflectivity,
                         pull * zero_point / (2.0 * math.pi)])
        return {'kind': 'table', 'columns': list(BEAM_SPOT_COLUMNS), 'units': list(BEAM_SPOT_UNITS), 'rows': rows,
                'spot': [x0, y0], 'waist': waist, 'spot_fraction': spot_fraction,
                'frequency_pull': pull / (2.0 * math.pi), 'notes': notes}
