"""Cracks in the linear 2D solid on triangles (feature crack, definition_fracture.py): a slit along mesh edges whose two
faces move independently (the doubled dofs of fem.interface_layers), free of traction or under a pressure, with the
energy release rate J and the stress intensity factors K_I, K_II of every tip that ends inside the solid. Host numpy."""
# Axes and signs:
# - Tip axes: e1 along the last crack edge, out of the crack into the solid; e2 = e1 turned by +90 degrees (counter-
#   clockwise in the drawing plane). d = grad u . e1 is the derivative along e1.
# - J [J/m^2] per unit area of new crack straight ahead (planar: per unit thickness and length); J > 0 opens the crack.
# - K_I > 0: the faces open. K_II > 0: shear stress sigma_12 > 0 ahead of the tip, so the face on the +e2 side slides
#   along +e1 against the other one.
# - Pressure p on both faces pushes them apart (p > 0): traction -p m, m = outward normal of the material at the face.
# - Opening = (u of side 1 - u of side 0) . n, n out of side 0; negative: the faces overlap (no contact is modelled).
#
# J as a domain integral (Shih, Moran, Nakamura 1986, equivalent domain integral), q = 1 at the tip and 0 on the ring:
#   J = int [(sigma_ij d_i - W delta_1j) q_,j - q f . d] dA - int_faces q t . d ds + explicit terms,
# sigma the total stress, W = 1/2 sigma_el : eps_el + sigma_0 : eps, eps_el = eps - eps_0 (thermal and swelling strain).
# Explicit dependence of W on x_1: eps_0 and sigma_0 are constant per element, so their gradient sits on the element
# edges: + sum_edges int q ({sigma_el} : [[eps_0]] - [[sigma_0]] : {eps}) n_1 ds, [[.]] the jump along n, {.} the mean.
# With the means this is the exact term of piecewise data (the traction parts of [[W]] and t . [[d]] cancel). A
# stiffness that changes along e1 would need its own term: the rings stop at such a boundary; along a boundary parallel
# to the crack n_1 = 0. Generalized plane strain: - q sigma_zz d(eps_zz)/dx_1.
# Axisymmetric (r, z), a ring-shaped front of radius R_t, q e1 moved without change of direction:
#   J R_t = int {r (sigma_ij d_i - W delta_1j) q_,j - q [e1_r (W - sigma_hoop eps_hoop) + r f . d]} dA + (the others) r.
#
# K by the interaction integral with the near field (Williams 1957) of unit K_I or K_II, index 2, isotropic uniform
# solid: the cross term of J(1 + 2):
#   M = int [(sigma1_ij d2_i + sigma2_ij d1_i - sigma1 : eps2 delta_1j) q_,j - q f . d2 - q sigma2_zz eps1_zz,1] dA
#       + sum_edges int q (sigma2 : [[eps_0]] - [[sigma_0]] : eps2) n_1 ds - int_faces q t1 . d2 ds,   K = E' M / 2,
# E' = 8 mu / (kappa + 1) (E in plane stress, E / (1 - nu^2) in plane strain); eps_0 contracted in 3D (sigma2_zz = nu
# (sigma2_11 + sigma2_22) in plane strain). J = (K_I^2 + K_II^2) / E' is the independent check of the two.
#
# Everything is linear in the nodal values of q (P1), so one pass over the elements gives every ring.
import math
from dataclasses import dataclass, field

import numpy as np

from ...core.model_check import model_check_of
from ...core.solver_base import ResultNotSolved
from ...fem.elasticity import component_dofs
from ...fem.elements import element_geometry, lagrange_basis, physical_gradients
from ...fem.fixed_pattern import scatter_add
from ...fem.indicators import edge_sides
from ...fem.interface_layers import facet_trace_dofs
from ...fem.quadrature import gauss_line, triangle_rule
from .interface_terms import FacetRule
from .materials import SHEAR_COUPLING_ARRAYS, STIFFNESS_TENSOR_ARRAYS

STRESS_INTENSITY, ENERGY_RELEASE, SLIT = 'stress_intensity', 'energy_release_rate', 'none'
RESULTS = (STRESS_INTENSITY, ENERGY_RELEASE, SLIT)
SUMMARY, RINGS = 'summary', 'rings'
AUTOMATIC_SHARE = 0.9        # automatic outer ring / distance to the nearest obstacle
INNER_SHARE = 0.4            # smallest ring / largest ring
PLATEAU = 0.5                # q = 1 up to this share of its ring
SPREAD_LIMIT = 0.05          # (largest - smallest ring) / mean J above which the result warns
OVERLAP_LIMIT = 1e-2         # overlap / largest jump of the faces above which the result warns
_DEGREE = 6                  # triangle rule: sigma d of P2 is quadratic, the near fields are smooth on the rings
_LINE_DEGREE = 7
_SAME = 1e-6                 # relative difference below which two stiffnesses, or two directions, are the same
_ISOTROPIC = 1e-5            # float32 material arrays


@dataclass(eq=False)
class Tip:
    """One crack tip inside the solid (module header: axes)."""
    node: int
    point: np.ndarray            # (2,) [m]
    ahead: np.ndarray            # e1
    size: float                  # longest edge at the tip [m]
    radius: float = math.nan     # largest ring [m]
    faces: list = field(default_factory=list)   # [(Crack, its facets on the straight part of this crack)]

    @property
    def across(self) -> np.ndarray:
        return np.array([-self.ahead[1], self.ahead[0]])


class Crack:
    """One crack feature: `facets` interior mesh edges of the solid (split before), pressure [Pa] a number or a callable
    of points (n, 2). results: STRESS_INTENSITY (J and K), ENERGY_RELEASE (J), SLIT (no tip results). radius [m]: the
    largest ring, None = AUTOMATIC_SHARE of the distance to the nearest obstacle; critical [J/m^2]: G_c or None."""
    kind = 'crack'

    def __init__(self, name, facets, pressure=0.0, results=STRESS_INTENSITY, radius=None, rings=4, critical=None):
        if results not in RESULTS:
            raise ValueError(f"crack '{name}': results must be one of {', '.join(RESULTS)}, got {results!r}")
        if int(rings) < 2:
            raise ValueError(f"crack '{name}': the spread of J needs two rings or more, got {rings}")
        self.name = str(name)
        self.facets = np.unique(np.asarray(facets, dtype=np.int64))
        self.pressure = pressure
        self.results = results
        self.radius = None if radius is None else float(radius)
        self.rings = int(rings)
        self.critical = None if critical is None else float(critical)
        self.tips = []

    @property
    def loaded(self) -> bool:
        return callable(self.pressure) or self.pressure != 0.0

    def pressure_at(self, points) -> np.ndarray:
        """p [Pa] at points (..., 2); ValueError where it is not finite."""
        if not callable(self.pressure):
            return np.full(points.shape[:-1], float(self.pressure))
        flat = points.reshape(-1, 2)
        values = np.broadcast_to(np.asarray(self.pressure(flat), dtype=np.float64), (len(flat),))
        if not np.all(np.isfinite(values)):
            raise ValueError(f"crack '{self.name}': the pressure is not finite somewhere on the crack")
        return values.reshape(points.shape[:-1])

    def _sides(self, mesh) -> np.ndarray:
        """(k, 2) elements beside each facet: side 0, side 1."""
        return mesh.edge_elements[self.facets].astype(np.int64)

    def load(self, dofs, axisymmetric) -> np.ndarray:
        """(2 n,) force of the pressure on the two faces."""
        result = np.zeros(2 * dofs.n_dofs)
        if self.loaded:
            pairs = self._sides(dofs.mesh)
            rule = FacetRule(dofs, self.facets, pairs[:, 0], axisymmetric)
            blocks = rule.load_blocks(self.pressure_at(rule.points)[..., None] * rule.normals)
            for side, sign in ((0, -1.0), (1, 1.0)):
                trace = facet_trace_dofs(dofs, self.facets, pairs[:, side])
                scatter_add(result, component_dofs(trace, 2).ravel(), (sign * blocks).ravel())
        return result

    def openings(self, dofs, displacement) -> dict:
        """length [m] of the drawn crack, opening_min, opening_max and slip_max [m] at the nodes of the faces."""
        pairs = self._sides(dofs.mesh)
        rule = FacetRule(dofs, self.facets, pairs[:, 0], nodal=True)   # its points are the trace nodes
        first, second = (displacement[facet_trace_dofs(dofs, self.facets, pairs[:, side])] for side in (0, 1))
        jump = second - first
        opening = np.einsum('kqc,kqc->kq', jump, rule.normals)
        slip = np.abs(jump[..., 1] * rule.normals[..., 0] - jump[..., 0] * rule.normals[..., 1])
        return {'length': float(rule.sizes.sum()), 'opening_min': float(opening.min()),
                'opening_max': float(opening.max()), 'slip_max': float(slip.max())}

    # ---- geometry of the tips, after every assembly ----
    def bind(self, solver) -> None:
        """Find the tips and their rings on the assembled solid; ValueError where a requested result is not defined."""
        label = f"{solver._label()}: crack '{self.name}'"
        if solver.process_steps is not None:
            raise ValueError(f'{label}: process steps are not available with cracks (the strains at the deposits are '
                             'not in the crack-tip integrals)')
        mesh, split = solver.domain.mesh, solver.system.interface_split
        self._refuse_line_loads(solver, label)
        self.tips = []
        if self.results == SLIT:
            return
        ends = mesh.edges[self.facets].astype(np.int64)
        for node in np.setdiff1d(ends, split.origin):   # a shared end: the crack stops inside the solid
            edge = ends[np.flatnonzero((ends == node).any(axis=1))[0]]
            behind = mesh.points[edge[0] if edge[1] == node else edge[1]]
            point = mesh.points[node]
            ahead = (point - behind) / np.hypot(*(point - behind))
            corners = mesh.triangles[solver._solid & (mesh.triangles == node).any(axis=1)]
            size = float(np.hypot(*(mesh.points[corners] - point).reshape(-1, 2).T).max())
            self.tips.append(Tip(int(node), point, ahead, size))
        if not self.tips:
            raise ValueError(f"{label} has no tip inside the solid (it runs from surface to surface, or closes on "
                             "itself): results 'none' keeps it as a slit without crack-tip results")
        self.tips.sort(key=lambda tip: tuple(tip.point))
        for tip in self.tips:
            self._place_rings(solver, tip, f'{label}: tip at ({tip.point[0]:.6g}, {tip.point[1]:.6g}) m')

    def _refuse_line_loads(self, solver, label) -> None:
        for edges in solver.loaded_edges():
            if np.intersect1d(edges, self.facets).size:
                raise ValueError(f'{label}: a load acts on the crack line, which has two faces: use the '
                                 'pressure of the crack')
        for term in solver.system.surface_terms:
            if np.intersect1d(getattr(term, 'requested', ()), self.facets).size:
                raise ValueError(f"{label} and '{term.name}' share mesh edges: the faces of a crack carry no "
                                 'springs and layers')

    def _place_rings(self, solver, tip, where) -> None:
        """tip.radius and tip.faces from the nearest thing that the integrals must not reach."""
        obstacles = self._obstacles(solver, tip)
        name = min(obstacles, key=obstacles.get)
        nearest = obstacles[name]
        if self.results == STRESS_INTENSITY:
            self._elastic_pair(solver, tip, where)   # refuses an anisotropic or axisymmetric solid
        advice = ''
        if name == _MATERIALS:
            advice = (" (stress intensity factors need one material around the tip; results 'energy_release_rate' "
                      'also takes a crack along the boundary)' if self.results == STRESS_INTENSITY else
                      ' (the energy release rate needs a stiffness that does not change along the crack direction)')
        if self.radius is not None and self.radius >= nearest:
            raise ValueError(f'{where}: the contour radius {self.radius:.4g} m reaches {name}, {nearest:.4g} m away'
                             f'{advice}: give a smaller radius, or none for the automatic one')
        tip.radius = AUTOMATIC_SHARE * nearest if self.radius is None else self.radius
        smallest = INNER_SHARE * tip.radius
        if not smallest > tip.size:
            raise ValueError(f'{where}: the smallest ring ({smallest:.3g} m) lies inside the elements at the tip '
                             f'({tip.size:.3g} m); the largest ring has {tip.radius:.3g} m and the nearest obstacle is '
                             f'{name}, {nearest:.3g} m away{advice}: refine the mesh at the tip (a point object there '
                             'with a mesh refinement)')
        if PLATEAU * smallest < tip.size:
            model_check_of(solver.domain).warn(
                f'{where}: the elements at the tip ({tip.size:.3g} m) reach into the smallest ring ({smallest:.3g} m)',
                'its J and K read the poorly resolved stress next to the tip: refine the mesh there',
                key=(solver.name, self.name, tip.node, 'coarse tip'))

    def _obstacles(self, solver, tip) -> dict:
        """{what it is: distance from the tip [m]}; also fills tip.faces."""
        mesh, system = solver.domain.mesh, solver.system
        solid = np.asarray(solver._solid, dtype=bool)
        point, ahead = tip.point, tip.ahead
        pairs = mesh.edge_elements.astype(np.int64)
        inside = (pairs >= 0) & solid[np.maximum(pairs, 0)]
        found = {_SURFACE: _edge_distance(mesh, np.flatnonzero(inside.sum(axis=1) == 1), point)}
        split = system.interface_split
        offsets = mesh.points[mesh.edges[split.facets]] - point                             # (k, 2, 2)
        along, lateral = offsets @ ahead, np.abs(offsets @ tip.across)
        straight = ((lateral <= _SAME * np.abs(along) + 1e-6 * tip.size) & (along <= 1e-6 * tip.size)).all(axis=1)
        tip.faces = []
        own = np.zeros(len(split.facets), dtype=bool)
        for crack in solver.cracks:
            mine = straight & np.isin(split.facets, crack.facets)
            own |= mine
            if mine.any():
                tip.faces.append((crack, split.facets[mine]))
        found[_OTHER_FACES] = _edge_distance(mesh, split.facets[~own], point)
        ends = np.unique(mesh.edges[split.facets])
        others = np.setdiff1d(ends, np.append(split.origin, tip.node))
        found[_OTHER_TIP] = _point_distance(mesh.points[others], point)
        changes = self._stiffness_changes(solver, np.flatnonzero(inside.all(axis=1)), pairs)
        if self.results == ENERGY_RELEASE and changes.size:   # a boundary along the crack direction does no harm
            chord = np.diff(mesh.points[mesh.edges[changes]], axis=1)[:, 0]
            normal = np.abs(chord[:, 0] * ahead[1] - chord[:, 1] * ahead[0]) / np.hypot(*chord.T)
            changes = changes[normal > _SAME]
        found[_MATERIALS] = _edge_distance(mesh, changes, point)
        held = system.held[system.dofs.global_ids].any(axis=1)
        for connector in system.connectors:   # its nodes carry forces as held ones do
            held[connector.rows // system.components] = True
        found[_SUPPORT] = _point_distance(system.dofs.dof_points()[held], point)
        loaded = solver.loaded_edges()
        found[_LOAD] = _edge_distance(mesh, np.concatenate(loaded) if loaded else np.zeros(0, dtype=np.int64), point)
        return found

    @staticmethod
    def _stiffness_changes(solver, edges, pairs) -> np.ndarray:
        """The edges between two solid elements whose c_ij differ."""
        differ = np.zeros(len(edges), dtype=bool)
        scale = np.asarray(solver._stiffness['c11'], dtype=np.float64)[pairs[edges]].max(axis=1)
        for name in STIFFNESS_TENSOR_ARRAYS:
            values = np.asarray(solver._stiffness[name], dtype=np.float64)[pairs[edges]]
            differ |= np.abs(values[:, 1] - values[:, 0]) > _SAME * scale
        return edges[differ]

    def _elastic_pair(self, solver, tip, where) -> tuple:
        """(mu, kappa) of the isotropic solid at the tip; ValueError where the near field is another one."""
        if solver.axisymmetric:
            raise ValueError(f"{where}: stress intensity factors are planar only; use results 'energy_release_rate' in "
                             'an axisymmetric solid')
        element = np.flatnonzero(solver._solid & (solver.domain.mesh.triangles == tip.node).any(axis=1))[0]
        c = {name: float(np.asarray(solver._stiffness[name])[element]) for name in STIFFNESS_TENSOR_ARRAYS}
        lame, mu = c['c12'], c['c66']
        expected = {'c11': lame + 2.0 * mu, 'c22': lame + 2.0 * mu, 'c33': lame + 2.0 * mu, 'c13': lame, 'c23': lame,
                    **dict.fromkeys(SHEAR_COUPLING_ARRAYS, 0.0)}
        if any(abs(c[name] - value) > _ISOTROPIC * c['c11'] for name, value in expected.items()):
            raise ValueError(f"{where}: stress intensity factors need an isotropic solid; results "
                             "'energy_release_rate' also takes an anisotropic one")
        nu = lame / (2.0 * (lame + mu))
        return mu, (3.0 - nu) / (1.0 + nu) if solver.out_of_plane == 'plane_stress' else 3.0 - 4.0 * nu

    # ---- results ----
    def result(self, solver, report=SUMMARY) -> dict:
        """'table' of the shown static state: SUMMARY one row per tip, RINGS one per tip and ring, SLIT results the
        openings alone; the values of the tip with the largest J and the openings are extras."""
        displacement = solver._surface_state()[0]
        if not solver._points_current:
            raise ResultNotSolved(f'{solver._label()}: crack results need the displacement of the last solve (nothing '
                                  'is solved yet, or a stored state without it is shown)')
        openings = self.openings(solver.system.dofs, np.asarray(displacement).reshape(-1, 2))
        warnings = self._overlap_warnings(openings)
        columns, units = list(openings), ['m'] * len(openings)
        rows, extras = [list(openings.values())], dict(openings)
        if self.results != SLIT:
            found = [self._tip_values(solver, tip) for tip in self.tips]
            for tip, values in zip(self.tips, found):
                warnings += self._tip_warnings(tip, values)
            columns, units, rows = self._ring_rows(found) if report == RINGS else self._summary_rows(found)
            leading = max(found, key=lambda values: values['J'])
            extras.update({name: value for name, value in leading.items() if name != 'by_ring'}, tips=len(self.tips))
        check = model_check_of(solver.domain)
        for index, text in enumerate(warnings):
            check.warn(f"{solver._label()}: crack '{self.name}': {text}", key=(solver.name, self.name, 'result', index))
        return {'kind': 'table', 'columns': columns, 'units': units, 'rows': rows, **extras, 'warnings': warnings}

    @staticmethod
    def _overlap_warnings(openings) -> list:
        largest = max(abs(openings['opening_min']), abs(openings['opening_max']), openings['slip_max'])
        if not openings['opening_min'] < -OVERLAP_LIMIT * largest:
            return []
        return [f"the faces overlap by up to {-openings['opening_min']:.3g} m: contact between them is not modelled, "
                'so the stresses near the closed part and the crack-tip results are wrong']

    @staticmethod
    def _tip_warnings(tip, values) -> list:
        where, found = f'tip at ({tip.point[0]:.6g}, {tip.point[1]:.6g}) m', []
        if values['J_spread'] > SPREAD_LIMIT:
            found.append(f"{where}: J differs by {100.0 * values['J_spread']:.3g} % between the rings: refine the mesh "
                         'around the tip, or look for something in the rings that the integral does not know')
        return found

    def _summary_rows(self, found) -> tuple:
        names = ['x', 'y', 'angle', 'J', 'J_spread']
        units = {'x': 'm', 'y': 'm', 'angle': 'deg', 'J': 'J/m^2', 'K_I': 'Pa m^0.5', 'K_II': 'Pa m^0.5',
                 'mode_angle': 'deg'}
        if self.results == STRESS_INTENSITY:
            names += ['K_I', 'K_II', 'mode_angle', 'K_to_J']
        if self.critical is not None:
            names.append('J_to_critical')
        return names, [units.get(name, '1') for name in names], [[values[name] for name in names] for values in found]

    def _ring_rows(self, found) -> tuple:
        names, units = ['x', 'y', 'radius', 'J'], ['m', 'm', 'm', 'J/m^2']
        if self.results == STRESS_INTENSITY:
            names, units = names + ['K_I', 'K_II'], units + ['Pa m^0.5'] * 2
        return names, units, [[values['x'], values['y'], *ring] for values in found for ring in values['by_ring']]

    def _tip_values(self, solver, tip) -> dict:
        """The summary values of a tip (means over the rings) and by_ring [[radius, J(, K_I, K_II)]]."""
        near = None
        if self.results == STRESS_INTENSITY:
            near = NearField(tip, *self._elastic_pair(solver, tip, f"crack '{self.name}'"),
                             thick=solver.out_of_plane != 'plane_stress')
        radii = tip.radius * np.linspace(INNER_SHARE, 1.0, self.rings)
        integrals = _tip_integrals(solver, tip, near, radii)          # (rings, 1 or 3)
        energy = integrals[:, 0]
        if near is not None:
            integrals[:, 1:] *= 0.5 * near.modulus                    # M -> K
        mean = integrals.mean(axis=0)
        spread = float(np.ptp(energy)) / abs(mean[0]) if mean[0] else 0.0
        values = {'x': float(tip.point[0]), 'y': float(tip.point[1]),
                  'angle': math.degrees(math.atan2(tip.ahead[1], tip.ahead[0])), 'J': float(mean[0]),
                  'J_spread': spread}
        if near is not None:
            k_1, k_2 = float(mean[1]), float(mean[2])
            values.update(K_I=k_1, K_II=k_2, mode_angle=math.degrees(math.atan2(k_2, k_1)),
                          K_to_J=(k_1 ** 2 + k_2 ** 2) / near.modulus / values['J'] if values['J'] else math.nan)
        if self.critical is not None:
            values['J_to_critical'] = values['J'] / self.critical
        values['by_ring'] = [[float(radius), *map(float, row)] for radius, row in zip(radii, integrals)]
        return values


# ---- distances ----
_SURFACE = 'the surface of the solid'
_OTHER_FACES = 'a bend of the crack, another crack or an interface layer'
_OTHER_TIP = 'another crack tip'
_MATERIALS = 'a boundary between two materials'
_SUPPORT = 'a support or rigid connector'
_LOAD = 'a line load'


def _point_distance(points, centre) -> float:
    return float(np.hypot(*(points - centre).T).min()) if len(points) else math.inf


def _edge_distance(mesh, edges, centre) -> float:
    """Shortest distance [m] from a point to mesh edges (their chords); inf without any."""
    if not len(edges):
        return math.inf
    ends = mesh.points[mesh.edges[edges]]
    chord, start = ends[:, 1] - ends[:, 0], centre - ends[:, 0]
    share = np.clip(np.einsum('kc,kc->k', start, chord) / np.einsum('kc,kc->k', chord, chord), 0.0, 1.0)
    return float(np.hypot(*(start - share[:, None] * chord).T).min())


# ---- near field ----
class NearField:
    """Williams near fields of unit K_I and K_II [Pa m^0.5] at a tip (isotropic, traction-free faces); thick: plane
    strain (sigma_zz = nu (sigma_11 + sigma_22)), else plane stress. modulus = E'."""

    def __init__(self, tip, mu, kappa, thick):
        self.tip, self.mu, self.kappa = tip, mu, kappa
        self.modulus = 8.0 * mu / (kappa + 1.0)
        self.axial = 0.25 * (3.0 - kappa) if thick else 0.0   # nu in plane strain

    def polar(self, points) -> tuple:
        """(r, theta) of points (..., 2) about the tip, theta from e1 in (-pi, pi]."""
        offset = points - self.tip.point
        along, across = offset @ self.tip.ahead, offset @ self.tip.across
        return np.hypot(along, across), np.arctan2(across, along)

    def slope(self, radius, theta) -> np.ndarray:
        """(..., 2, 2) derivative along e1 of the displacement: last axes (x, y component, mode I / II)."""
        half_sin, half_cos = np.sin(0.5 * theta), np.cos(0.5 * theta)
        sin, cos, kappa = np.sin(theta), np.cos(theta), self.kappa
        # u = sqrt(r / 2 pi) / (2 mu) g(theta); d/dx_1 = cos d/dr - sin / r d/dtheta
        shapes = ((half_cos * (kappa - cos), -0.5 * half_sin * (kappa - cos) + half_cos * sin),
                  (half_sin * (kappa - cos), 0.5 * half_cos * (kappa - cos) + half_sin * sin),
                  (half_sin * (kappa + 2.0 + cos), 0.5 * half_cos * (kappa + 2.0 + cos) - half_sin * sin),
                  (-half_cos * (kappa - 2.0 + cos), 0.5 * half_sin * (kappa - 2.0 + cos) + half_cos * sin))
        scale = 1.0 / (2.0 * self.mu * np.sqrt(2.0 * math.pi * radius))
        first_1, first_2, second_1, second_2 = (scale * (0.5 * cos * g - sin * g_theta) for g, g_theta in shapes)
        return np.stack([self._plane(first_1, first_2), self._plane(second_1, second_2)], axis=-1)

    def _plane(self, along, across) -> np.ndarray:
        """(..., 2) x, y components of a vector given along e1, e2."""
        return along[..., None] * self.tip.ahead + across[..., None] * self.tip.across

    def stress(self, radius, theta) -> np.ndarray:
        """(..., 3, 2) stress xx, yy, xy per mode."""
        half_sin, half_cos = np.sin(0.5 * theta), np.cos(0.5 * theta)
        sin_3, cos_3 = np.sin(1.5 * theta), np.cos(1.5 * theta)
        scale = 1.0 / np.sqrt(2.0 * math.pi * radius)
        product, minus, plus = half_sin * half_cos * cos_3, 1.0 - half_sin * sin_3, 1.0 + half_sin * sin_3
        opening = (half_cos * minus, half_cos * plus, product)
        sliding = (-half_sin * (2.0 + half_cos * cos_3), product, half_cos * minus)
        c, s = self.tip.ahead
        modes = [np.stack([c * c * s_11 + s * s * s_22 - 2.0 * c * s * s_12,
                           s * s * s_11 + c * c * s_22 + 2.0 * c * s * s_12,
                           c * s * (s_11 - s_22) + (c * c - s * s) * s_12], axis=-1)
                 for s_11, s_22, s_12 in (opening, sliding)]
        return scale[..., None, None] * np.stack(modes, axis=-1)

    def strain(self, stress) -> np.ndarray:
        """(..., 3, 2) strain xx, yy, xy (tensor shear) of the in-plane stress."""
        trace = 0.25 * (3.0 - self.kappa) * (stress[..., 0, :] + stress[..., 1, :])
        result = np.array(stress)
        result[..., 0, :] -= trace
        result[..., 1, :] -= trace
        return result / (2.0 * self.mu)


# ---- integrals ----
@dataclass(eq=False)
class _Fields:
    """Solution at points (m, q) of elements: d (m, q, 2), stress and elastic stress (m, q, 4) xx, yy, xy, zz (hoop),
    total strain (m, q, 4) xx, yy, xy (tensor), zz (hoop; 0 in plane stress, where sigma_zz = 0), energy W."""
    points: np.ndarray
    weights: np.ndarray       # determinant of the element map
    inverse: np.ndarray
    slope: np.ndarray
    stress: np.ndarray
    elastic: np.ndarray
    strain: np.ndarray
    energy: np.ndarray


def _fields(solver, elements, reference, ahead) -> _Fields:
    """Fields of mesh elements (m,) at reference points (q, 2), or (m, q, 2) per element."""
    dofs = solver.system.dofs
    values, gradients = lagrange_basis(dofs.order, reference)
    geometry = element_geometry(dofs.mesh, elements, reference, dofs.geometry_order)
    nodal = np.asarray(solver.system.unknown).reshape(-1, 2)[dofs.element_dofs[dofs.element_position[elements]]]
    gradient = np.einsum('mqnj,mnc->mqcj', physical_gradients(gradients, geometry.inverse), nodal, optimize=True)
    columns = [gradient[..., 0, 0], gradient[..., 1, 1]]
    if solver.axisymmetric:   # the rings stay off the axis
        values = np.broadcast_to(values, (len(elements),) + values.shape[-2:])
        columns.append(np.einsum('mqn,mn->mq', values, nodal[..., 0]) / geometry.points[..., 0])
    shear = gradient[..., 0, 1] + gradient[..., 1, 0]
    outputs = solver._point_outputs(elements, np.stack([*columns, shear], axis=-1), True, points=geometry.points,
                                    prestress=True)
    stress = np.stack([outputs[f'stress_{name}'] for name in ('xx', 'yy', 'xy', 'zz')], axis=-1)
    if solver.axisymmetric:
        axial = columns[2]
    elif solver.out_of_plane == 'generalized_plane_strain':
        axial = solver._axial_strain_at(geometry.points)
    else:
        axial = np.zeros_like(shear)
    strain = np.stack([columns[0], columns[1], 0.5 * shear, axial], axis=-1)
    initial = solver._initial_stress()
    energy, elastic = outputs['strain_energy_density'], stress
    if initial is not None:
        held = initial[elements][:, None, :]                          # xx, yy, xy, zz as here
        elastic, energy = stress - held, energy + _contract(held, strain)
    return _Fields(geometry.points, geometry.determinant, geometry.inverse, gradient @ ahead, stress, elastic, strain,
                   energy)


def _contract(stress, strain) -> np.ndarray:
    """a : b of (..., 4) columns xx, yy, xy (tensor), zz."""
    return (stress * strain) @ np.array([1.0, 1.0, 2.0, 1.0])


def _body_force(solver, elements, points) -> np.ndarray:
    """(m, q, 2) force density [N/m^3] of the last load: applied, coupled and frame loads."""
    coupled = np.stack([np.asarray(_host(getattr(solver.fields, name)), dtype=np.float64)[elements]
                        for name in ('body_force_x', 'body_force_y')], axis=-1)
    density = np.where(solver._window_elements[elements][:, None], solver._body_force[elements] + coupled, 0.0)
    force = np.broadcast_to(density[:, None, :], points.shape)
    if solver.inertial_loads is not None:
        rho = solver._solid_density('a frame load')[elements][:, None, None]
        for load in solver.inertial_loads.loads.values():
            force = force - rho * load.frame_acceleration(points.reshape(-1, 2)).reshape(points.shape)
    return force


def _host(array):
    from ...core.backend import to_host
    return to_host(array)


def _tip_integrals(solver, tip, near, radii) -> np.ndarray:
    """(rings, 1 or 3) J (and the interaction integrals of modes I and II) on every ring radius."""
    mesh = solver.domain.mesh
    distance = np.hypot(*(mesh.points - tip.point).T)
    elements = np.flatnonzero(solver._solid & (distance[mesh.triangles] < radii[-1]).any(axis=1))
    parts = [_element_part(solver, tip, near, elements), _edge_part(solver, tip, near, elements)]
    for crack, facets in tip.faces:
        if crack.loaded:
            reached = facets[(distance[mesh.edges[facets]] < radii[-1]).any(axis=1)]
            parts += _face_parts(solver, tip, near, crack, reached)
    ramp = np.clip((radii[:, None] - distance) / ((1.0 - PLATEAU) * radii[:, None]), 0.0, 1.0)   # q at the mesh nodes
    total = sum(np.einsum('kmn,mnv->kv', ramp[:, nodes], values) for nodes, values in parts)
    return total / tip.point[0] if solver.axisymmetric else total


def _element_part(solver, tip, near, elements) -> tuple:
    """(nodes (m, 3), values (m, 3, v)): the integrals over the elements per unit nodal value of q."""
    mesh = solver.domain.mesh
    rule = triangle_rule(_DEGREE)
    fields = _fields(solver, elements, rule.points, tip.ahead)
    force = _body_force(solver, elements, fields.points)
    bending = 0.0
    if solver.out_of_plane == 'generalized_plane_strain' and not solver.axisymmetric:   # d eps_zz / dx_1
        bending = float(np.dot(solver._axial_terms[1:], tip.ahead))
    ring = fields.points[..., 0] if solver.axisymmetric else 1.0
    flux = _traction_work(fields.stress, fields.slope) - fields.energy[..., None] * tip.ahead
    source = -np.einsum('mqc,mqc->mq', force, fields.slope) - fields.stress[..., 3] * bending
    if solver.axisymmetric:
        flux = ring[..., None] * flux
        hoop = fields.stress[..., 3] * fields.strain[..., 3]
        source = ring * source - tip.ahead[0] * (fields.energy - hoop)
    fluxes, sources = [flux], [source]
    if near is not None:
        radius, theta = near.polar(fields.points)
        slope, stress = near.slope(radius, theta), near.stress(radius, theta)
        strain = near.strain(stress)
        for mode in (0, 1):
            work = _plane_contract(fields.stress, strain[..., mode])
            fluxes.append(_traction_work(fields.stress, slope[..., mode])
                          + _traction_work(stress[..., mode], fields.slope) - work[..., None] * tip.ahead)
            axial = near.axial * (stress[..., 0, mode] + stress[..., 1, mode])
            sources.append(-np.einsum('mqc,mqc->mq', force, slope[..., mode]) - axial * bending)
    corner_values, corner_gradients = lagrange_basis(1, rule.points)
    gradients = physical_gradients(corner_gradients, fields.inverse)
    weights = fields.weights * rule.weights
    values = (np.einsum('mq,mqnj,mqjv->mnv', weights, gradients, np.stack(fluxes, axis=-1), optimize=True)
              + np.einsum('mq,qn,mqv->mnv', weights, corner_values, np.stack(sources, axis=-1), optimize=True))
    return mesh.triangles[elements], values


def _traction_work(stress, slope) -> np.ndarray:
    """(..., 2) sigma_ij d_i of stress columns xx, yy, xy."""
    return np.stack([stress[..., 0] * slope[..., 0] + stress[..., 2] * slope[..., 1],
                     stress[..., 2] * slope[..., 0] + stress[..., 1] * slope[..., 1]], axis=-1)


def _plane_contract(stress, strain) -> np.ndarray:
    """In-plane a : b of columns xx, yy, xy (tensor)."""
    return stress[..., 0] * strain[..., 0] + stress[..., 1] * strain[..., 1] + 2.0 * stress[..., 2] * strain[..., 2]


def _edge_part(solver, tip, near, elements) -> tuple:
    """(nodes (k, 2), values (k, 2, v)): the explicit terms on the edges where the free strain or the initial stress
    jumps."""
    mesh = solver.domain.mesh
    columns = 1 if near is None else 3
    free = np.zeros((solver.domain.n_elements, 4))
    free[:, [0, 1, 3]] = np.stack(solver._free_strain(), axis=-1)
    initial = solver._initial_stress()
    held = np.zeros_like(free) if initial is None else initial
    edges = np.setdiff1d(mesh.element_edges[elements], solver.system.interface_split.facets)
    pairs = mesh.edge_elements[edges].astype(np.int64)
    solid = np.asarray(solver._solid, dtype=bool)
    joined = (pairs >= 0).all(axis=1) & solid[np.maximum(pairs, 0)].all(axis=1)
    jumps = ((free[pairs[:, 0]] != free[pairs[:, 1]]) | (held[pairs[:, 0]] != held[pairs[:, 1]])).any(axis=1)
    edges = edges[joined & jumps].astype(np.int64)
    if not edges.size:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0, 2, columns))
    sides = edge_sides(mesh, edges, solid, solver.system.dofs.geometry_order, degree=_LINE_DEGREE)
    first, second = (_fields(solver, sides.elements[:, side], sides.reference_points(side), tip.ahead)
                     for side in (0, 1))
    strain_jump, stress_jump = ((table[sides.elements[:, 1]] - table[sides.elements[:, 0]])[:, None, :]
                                for table in (free, held))
    terms = [_contract(0.5 * (first.elastic + second.elastic), strain_jump)
             - _contract(stress_jump, 0.5 * (first.strain + second.strain))]
    if near is not None:
        stress = near.stress(*near.polar(sides.points))
        strain = near.strain(stress)
        for mode in (0, 1):
            axial = near.axial * (stress[..., 0, mode] + stress[..., 1, mode])
            terms.append(_plane_contract(stress[..., mode], strain_jump) + axial * strain_jump[..., 3]
                         - _plane_contract(stress_jump, strain[..., mode]))
    weights = sides.weights * (sides.normals @ tip.ahead)
    if solver.axisymmetric:
        weights = weights * sides.points[..., 0]
    return mesh.edges[sides.edges].astype(np.int64), _to_ends(sides.t, weights, np.stack(terms, axis=-1))


def _to_ends(t, weights, terms) -> np.ndarray:
    """(k, 2, v) line integrals of (k, q, v) per unit value of q at the lower and the higher node, t (q,) or (k, q)."""
    t = np.broadcast_to(t, weights.shape)
    return np.stack([np.einsum('kq,kqv->kv', weights * share, terms) for share in (1.0 - t, t)], axis=1)


def _face_parts(solver, tip, near, crack, facets) -> list:
    """The pressure on both faces of the straight crack behind the tip: J from the displacement slopes of the solution,
    K from the near field with r = s^2, which takes out its 1 / sqrt(r)."""
    mesh = solver.domain.mesh
    if not len(facets):
        return []
    nodes = mesh.edges[facets].astype(np.int64)
    columns = 1 if near is None else 3
    sides = edge_sides(mesh, facets, solver._solid, solver.system.dofs.geometry_order, degree=_LINE_DEGREE)
    pressure = crack.pressure_at(sides.points)
    terms = np.zeros(pressure.shape + (columns,))
    for side, sign in ((0, 1.0), (1, -1.0)):
        slope = _fields(solver, sides.elements[:, side], sides.reference_points(side), tip.ahead).slope
        terms[..., 0] += sign * pressure * np.einsum('kqc,kqc->kq', slope, sides.normals)
    weights = sides.weights * sides.points[..., 0] if solver.axisymmetric else sides.weights
    parts = [(mesh.edges[sides.edges].astype(np.int64), _to_ends(sides.t, weights, terms))]
    if near is None:
        return parts
    ends = np.hypot(*np.moveaxis(mesh.points[nodes] - tip.point, -1, 0))   # (k, 2) distance of the two nodes
    roots = np.sqrt(ends)
    share, rule = gauss_line(2 * _LINE_DEGREE)
    root = roots[:, :1] + (roots[:, 1:] - roots[:, :1]) * share
    radius = root ** 2
    weights = 2.0 * root * np.abs(roots[:, 1:] - roots[:, :1]) * rule
    pressure = crack.pressure_at(tip.point - radius[..., None] * tip.ahead)
    terms = np.zeros(radius.shape + (columns,))
    for turn in (1.0, -1.0):   # the face at theta = +-pi has the outward normal -+e2
        slope = near.slope(radius, np.full(radius.shape, turn * math.pi))
        terms[..., 1:] -= turn * pressure[..., None] * np.einsum('kqcv,c->kqv', slope, tip.across)
    position = (radius - ends[:, :1]) / (ends[:, 1:] - ends[:, :1])
    return parts + [(nodes, _to_ends(position, weights, terms))]
