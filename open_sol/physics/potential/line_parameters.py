"""Resistance, inductance, conductance and capacitance per length of coupled lines over frequency, from the section
of a planar electric_currents_ac on triangles: its terminals are the lines, its grounds the return conductor, terminals
with drive 'floating' conductors without a connection. Host numpy / scipy; the live solve is not touched."""
# Quasi-TEM, exp(+j omega t), non-magnetic, one mesh for both parts.
#
# Along the line (skin and proximity effect). A = A_z, E_k = -dV_k/dz the voltage drop per length of conductor k:
#   -div(grad A / mu0) = J,
#   J = sigma (E_k - j omega A) in conductor k,
#   J = -j omega sigma A in every other conducting material (a substrate counts as connected to the ground: E = 0).
# With s_k = int_k sigma phi, D_k = sum(s_k) and
#   B = K + j omega M_sigma,   G = s^T B^-1 s
# the currents are I = (D - j omega G) E, so between the conductors
#   Z = (D - j omega G)^-1,   R = Re Z,   L = Im Z / omega.
# - Reference on the window's edge or on a perfectly conducting outline: A = 0 there and E = 0 on the grounded metal.
# - Reference inside (metal with the grounds' outlines around it, all outer edges free): the currents of lines and
#   ground sum to zero. A is then free by a constant c, which only shifts every E_k by j omega c: one node is held at 0,
#   the ground and the other conducting material become one more conductor g, and
#       Z_loop = T^T Z T with T = (1, -1 on g).
#   No term of this is singular as omega -> 0 (dc_resistance, dc_inductance):
#       R = T^T D^-1 T,   L = T^T D^-1 G(0) D^-1 T.
# - Surface impedance: a conductor far thicker than the skin depth delta = sqrt(2 / (omega mu0 sigma)) is replaced by
#       J_s = (E_k - j omega A) / Z_s on its outline,   Z_s = (1 + j) / (sigma delta) + kappa / (2 sigma),
#   kappa the curvature of the outline (exact to first order in delta kappa: the 1/4 of a round wire's
#   R_ac / R_dc = a / (2 delta) + 1/4; corners count as straight edges meeting). s_k and M_sigma are then line integrals
#   over 1 / Z_s.
#
# Across the line. Outside the conductors, with V = V_k on them:
#   -div((sigma + j omega eps0 eps) grad V) = 0,
#   Y = U^T K U of the unit solutions U,   G = Re Y,   C = Im Y / omega.
# One solve serves all frequencies where Y / omega does not change.
#
# Outer edges without a ground are free in both parts: no flux of E leaves and no field of the currents enters. So the
# two are the same Laplace problem, and L of perfect conductors is mu0 eps0 C_vacuum^-1 (external_inductance), the limit
# of L at high frequency, exact on the mesh.
# Floating conductors: no net current, no net charge: their row and column leave the impedance and the inverse of Y.
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import EPS0, MU0
from ...core.model_check import model_check_of
from ...core.transmission_lines import CoupledLines
from ...fem.assembly import assemble_edge_load, assemble_edge_mass, assemble_load, assemble_mass
from ...solvers.sparse_direct import SparseDirectSolver

SKIN_CHOICES = ('automatic', 'resolved', 'surface_impedance')
LEAST_CONDUCTIVITY = 1.0        # [S/m]: a terminal below it is no conductor of a line
UNDECLARED = 1e5                # [S/m]: a metal without a terminal is reported
THICK = 8.0                     # surface impedance ('automatic') from 2 area / perimeter = THICK skin depths on
CORNER = math.radians(40.0)     # an outline turning by more at a node has a corner there, else it is curved
_SAME = 1e-9                    # relative: one conductivity in a conductor, admittivity proportional to omega
_ASYMMETRY = 1e-6
_NEGATIVE = 1e-6                # eigenvalue below -this x the largest: not passive


@dataclass(eq=False)
class Conductor:
    """name; kind 'line', 'floating' or 'ground'; elements (n_elements,) bool of its metal, sigma [S/m], its outline
    edges (not on the window's edge) with their curvature [1/m] > 0 where the metal is convex, thickness = 2 area /
    perimeter and size = mean depth of the elements at the outline over the polynomial order [m]."""
    name: str
    kind: str
    elements: np.ndarray
    sigma: float
    edges: np.ndarray
    curvature: np.ndarray
    thickness: float
    size: float


@dataclass(frozen=True, eq=False)
class LineResult:
    """lines: core.transmission_lines.CoupledLines; dc_resistance [ohm/m], dc_inductance, external_inductance [H/m] (n,
    n); surface {conductor: (f,) bool, modelled by its surface impedance}; resolution (f,): largest size / (delta / 2)
    of the conductors resolved in volume (> 1: too coarse); asymmetry: largest |Z - Z^T|, |Y - Y^T| found."""
    lines: CoupledLines
    dc_resistance: np.ndarray
    dc_inductance: np.ndarray
    external_inductance: np.ndarray
    surface: dict
    resolution: np.ndarray
    asymmetry: float


def _outline_curvature(mesh, edges, elements) -> np.ndarray:
    """(k,) curvature of outline edges: at each end node half its turning angle over the edge length, 0 at a corner."""
    pairs = mesh.edges[edges].astype(np.int64)
    inner = mesh.edge_elements[edges, 0]
    inner = np.where(elements[inner], inner, mesh.edge_elements[edges, 1])
    start, end = mesh.points[pairs[:, 0]], mesh.points[pairs[:, 1]]
    centre = mesh.points[mesh.triangles[inner]].mean(axis=1)
    along = end - start
    left = along[:, 0] * (centre - start)[:, 1] - along[:, 1] * (centre - start)[:, 0] > 0.0
    first, last = np.where(left, pairs.T, pairs.T[::-1])               # the metal on the left: convex turns are > 0
    along = np.where(left[:, None], along, -along)
    length = np.linalg.norm(along, axis=1)
    angle = np.arctan2(along[:, 1], along[:, 0])
    arriving = np.full(mesh.n_points, -1, dtype=np.int64)
    arriving[last] = np.arange(edges.size)
    turn = np.zeros(mesh.n_points)
    met = arriving[first] >= 0
    change = angle[met] - angle[arriving[first[met]]]
    turn[first[met]] = (change + math.pi) % (2.0 * math.pi) - math.pi
    turn[np.abs(turn) > CORNER] = 0.0
    span = np.zeros(mesh.n_points)                                     # the length a turn is spread over
    np.add.at(span, first, 0.5 * length)
    np.add.at(span, last, 0.5 * length)
    known = np.zeros(mesh.n_points)                                    # 0 at an end on the window's edge
    known[first[met]] = 1.0
    ends = np.maximum(known[first] + known[last], 1.0)
    return (turn[first] / span[first] + turn[last] / span[last]) / ends


class LineProblem:
    """The two cross-section problems of a PotentialACFEMPhysics; regions {ground or terminal name: (n_elements,) bool
    of its objects, None for one without an object}. ValueError for a model this does not describe."""

    def __init__(self, solver, regions):
        self.solver, self.label = solver, f"{solver._label()}, line parameters"
        self._refuse_model()
        self.mesh, self.dofs = solver.domain.mesh, solver.dofs
        layer = solver._layer_elements()
        self.inside = solver.window if solver._infinite is None else solver.window & ~solver._infinite.outside
        sigma = np.stack([solver._host_material(name) for name in solver._material_names[:2]], axis=1)
        self.sigma = np.where(self.inside, sigma[:, 0], 0.0)
        self._isotropic = np.abs(sigma[:, 1] - sigma[:, 0]) <= _SAME * np.abs(sigma[:, 0])
        self.conductors, self.sheets = self._conductors(regions)
        metal = np.zeros(self.mesh.n_elements, dtype=bool)
        for conductor in self.conductors:
            metal |= conductor.elements
        self.insulation = self.inside & ~metal
        self.passive = self.insulation & (self.sigma > 0.0)
        if not self._isotropic[metal | self.passive].all():
            raise ValueError(f'{self.label}: sigma_dc must be the same along x and y: it stands for the one along the '
                             'line too')
        if layer is not None and (self.sigma[layer] > 0.0).any():
            raise ValueError(f'{self.label}: no conducting material in the infinite elements')
        self.live = [conductor for conductor in self.conductors if conductor.kind != 'ground']
        self.n_lines = sum(conductor.kind == 'line' for conductor in self.live)
        self.live.sort(key=lambda conductor: conductor.kind != 'line')
        self.open = not self.sheets.size
        self.scale = float(solver.window_mirror_factor)
        self._check_reference()
        self.linear = SparseDirectSolver('auto', label=lambda: self.label, backend='cpu')
        self._systems = {}

    # ---- the model ----
    def _refuse_model(self) -> None:
        solver = self.solver
        if solver.dimensions != 2 or solver.axisymmetric:
            raise ValueError(f'{self.label}: needs a planar cross-section')
        present = [text for text, found in (
            ('contact layers', solver.contact_layers), ('current shells', solver.current_shells),
            ('periodic conditions', solver._periodic), ('a conductivity that depends on the field', solver._field_laws),
            ('a moving mesh', getattr(solver, 'mesh_displacement', None) is not None),
            ('a piezoresistive change', solver._resistivity_change is not None)) if found]
        if present:
            raise ValueError(f'{self.label}: not with {", ".join(present)}')

    def _conductors(self, regions) -> tuple:
        """([Conductor], sorted dofs of perfectly conducting grounds: window edges and outlines without metal)."""
        solver, found, sheets = self.solver, [], []
        kinds = [(ground, 'ground') for ground in solver.grounds] + [
            (terminal, 'floating' if terminal.drive == 'floating' else 'line') for terminal in solver.terminals]
        claimed = []
        for boundary, kind in kinds:
            region = regions.get(boundary.name)
            metal, sigma = (None, 0.0) if region is None else self._metal(region, boundary)
            if metal is None or sigma < LEAST_CONDUCTIVITY:
                if kind != 'ground' or sigma > 0.0:
                    raise ValueError(f"{self.label}: '{boundary.name}' must be the outline of a conductor, an object "
                                     f'with sigma_dc >= {LEAST_CONDUCTIVITY:g} S/m inside (a ground without '
                                     'conductivity inside, or on a window side, is a perfect conductor)')
                sheets.append(boundary.dofs)
                continue
            claimed.append((boundary, kind, metal, sigma))
        owner = np.full(self.mesh.n_elements, -1)     # an object drawn inside another belongs to its own feature
        for k in sorted(range(len(claimed)), key=lambda k: -claimed[k][2].sum()):
            owner[claimed[k][2]] = k
        for k, (boundary, kind, _, sigma) in enumerate(claimed):
            found.append(self._conductor(boundary.name, kind, owner == k, sigma))
        held = np.unique(np.concatenate(sheets)) if sheets else np.zeros(0, dtype=np.int64)
        for conductor in found:
            if conductor.kind != 'ground' and np.isin(self.dofs.element_dofs[conductor.elements], held).any():
                raise ValueError(f"{self.label}: '{conductor.name}' touches a ground")
        return found, held

    def _metal(self, region, boundary) -> tuple:
        """(elements of the object with the conductivity found at the inner side of its outline, that conductivity)."""
        region = np.asarray(to_host(region), dtype=bool).reshape(-1) & self.inside
        touching = region & np.isin(self.dofs.element_dofs, boundary.dofs).any(axis=1)
        if not touching.any():
            return None, 0.0
        if not np.isin(boundary.dofs, self.dofs.element_dofs[region]).all():
            raise ValueError(f"{self.label}: '{boundary.name}' joins an object and a side of the window: give each its "
                             'own ground')
        sigma = float(np.median(self.sigma[touching]))
        same = np.abs(self.sigma - sigma) <= _SAME * sigma
        if sigma >= LEAST_CONDUCTIVITY and not same[touching].all():
            raise ValueError(f"{self.label}: '{boundary.name}' needs one conductivity all along its outline")
        return region & same, sigma

    def _conductor(self, name, kind, elements, sigma) -> Conductor:
        if not elements.any():
            raise ValueError(f"{self.label}: '{name}' has no metal of its own")
        mesh = self.mesh
        pairs = mesh.edge_elements
        second = pairs[:, 1] >= 0
        first_in, second_in = elements[pairs[:, 0]], np.zeros(len(pairs), dtype=bool)
        second_in[second] = elements[pairs[second, 1]]
        beside = np.zeros(len(pairs), dtype=bool)
        beside[second] = self.inside[pairs[second, 0]] & self.inside[pairs[second, 1]]
        edges = np.flatnonzero(beside & (first_in != second_in))
        if not edges.size:
            raise ValueError(f"{self.label}: '{name}' fills the whole cross-section")
        length = np.linalg.norm(np.diff(mesh.points[mesh.edges[edges]], axis=1)[:, 0], axis=1)
        areas = np.abs(mesh.areas())
        inner = np.where(first_in[edges], pairs[edges, 0], pairs[edges, 1])
        return Conductor(name, kind, elements, sigma, edges, _outline_curvature(mesh, edges, elements),
                         2.0 * areas[elements].sum() / length.sum(),
                         float(np.sum(2.0 * areas[inner]) / length.sum()) / self.solver.order)

    def _check_reference(self) -> None:
        solver = self.solver
        if not self.n_lines:
            raise ValueError(f'{self.label}: needs a terminal around a conductor')
        if self.open and not any(conductor.kind == 'ground' for conductor in self.conductors):
            raise ValueError(f'{self.label}: needs a ground, the return conductor')
        if self.scale > 1.0:
            factors = {terminal.name: terminal.mirror_factor for terminal in solver.terminals}
            missed = [conductor.name for conductor in self.live if factors[conductor.name] != self.scale]
            if missed:
                raise ValueError(f"{self.label}: {', '.join(missed)} must reach every symmetry plane: a separate image "
                                 'carries the same voltage, which is one mode of the lines only. Draw the whole '
                                 'cross-section')

    # ---- along the line ----
    def _system(self, on_surface) -> dict:
        """The matrices for one set of conductors modelled by their surface (index tuple into conductors): stiffness and
        mass per conductivity on the unknowns, the loads s of the volume conductors."""
        system = self._systems.get(on_surface)
        if system is not None:
            return system
        hidden = np.zeros(self.mesh.n_elements, dtype=bool)
        for k in on_surface:
            hidden |= self.conductors[k].elements
        used = self.inside & ~hidden
        touched = np.zeros(self.dofs.n_dofs, dtype=bool)
        touched[self.dofs.element_dofs[used]] = True
        touched[self.sheets] = False
        if self.open:
            touched[np.flatnonzero(touched)[0]] = False           # the one node that fixes the constant
        free = np.flatnonzero(touched)
        reluctivity = np.where(used[:, None], 1.0 / MU0, 0.0) * np.ones(2)
        stiffness = self.solver._stiffness(reluctivity, used).tocsr()
        conducting = used & (self.sigma > 0.0)
        mass = (assemble_mass(self.dofs, self.sigma, elements=conducting).tocsr() if conducting.any()
                else 0.0 * stiffness)
        loads = {}
        for k, conductor in enumerate(self.conductors):
            if k not in on_surface:
                loads[k] = assemble_load(self.dofs, self.sigma, elements=conductor.elements)
        passive = (assemble_load(self.dofs, self.sigma, elements=self.passive) if self.passive.any()
                   else np.zeros(self.dofs.n_dofs))
        system = {'free': free, 'stiffness': stiffness[free][:, free], 'mass': mass[free][:, free], 'loads': loads,
                  'passive': passive}
        self._systems = {on_surface: system}                      # the sets follow each other over the frequencies
        return system

    def _columns(self, loads, passive) -> np.ndarray:
        """(n_dofs, p) s of the live conductors and, with a reference inside, of the grounded material as one."""
        columns = [loads[self.conductors.index(conductor)] for conductor in self.live]
        if self.open:
            ground = passive.copy() if np.iscomplexobj(passive) else passive.astype(np.complex128)
            for k, conductor in enumerate(self.conductors):
                if conductor.kind == 'ground':
                    ground = ground + loads[k]
            columns.append(ground)
        return np.stack(columns, axis=1)

    def _loop(self, impedance) -> np.ndarray:
        """Z between lines and ground from the matrix of the pieces of _columns."""
        n = self.n_lines
        if not self.open:
            return impedance[:n, :n]
        ground = impedance[-1, :n]
        return impedance[:n, :n] - ground[:, None] - ground[None, :] + impedance[-1, -1]

    def dc(self) -> tuple:
        """(R, L) [ohm/m, H/m] as omega -> 0."""
        system = self._system(())
        free = system['free']
        columns = self._columns(system['loads'], system['passive']).real
        factor = self.linear.factorize_host(system['stiffness'].tocsr(), real=True, symmetric=True)
        inner = columns[free].T @ factor.solve_host_block(columns[free])
        inverse = 1.0 / columns.sum(axis=0)
        return (self._loop(np.diag(inverse)) / self.scale,
                self._loop(inverse[:, None] * inner * inverse[None, :]) / self.scale)

    def impedance(self, omega, on_surface) -> np.ndarray:
        """Z (n, n) [ohm/m] at omega, the conductors `on_surface` by their surface impedance."""
        system = self._system(on_surface)
        free, loads, matrix = system['free'], dict(system['loads']), system['stiffness'] + 1j * omega * system['mass']
        for k in on_surface:
            conductor = self.conductors[k]
            admittance = np.zeros(self.mesh.n_edges, dtype=np.complex128)
            admittance[conductor.edges] = 1.0 / ((1.0 + 1.0j) / (conductor.sigma * skin_depth(omega, conductor.sigma))
                                                 + 0.5 * conductor.curvature / conductor.sigma)
            loads[k] = _complex_parts(assemble_edge_load, self.dofs, conductor.edges, admittance)
            matrix = matrix + 1j * omega * _complex_parts(assemble_edge_mass, self.dofs, conductor.edges,
                                                          admittance).tocsr()[free][:, free]
        columns = self._columns(loads, system['passive'])
        factor = self.linear.factorize_host(matrix.tocsr(), symmetric=True)
        inner = columns[free].T @ factor.solve_host_block(columns[free].astype(np.complex128))
        return self._loop(np.linalg.inv(np.diag(columns.sum(axis=0)) - 1j * omega * inner)) / self.scale

    # ---- across the line ----
    def _potentials(self) -> tuple:
        """(free dofs, (n_dofs, p) 1 on each live conductor) of the electric problem."""
        touched = np.zeros(self.dofs.n_dofs, dtype=bool)
        touched[self.dofs.element_dofs[self.insulation]] = True
        touched[self.sheets] = False
        lifts = np.zeros((self.dofs.n_dofs, len(self.live)))
        for conductor in self.conductors:
            touched[self.dofs.element_dofs[conductor.elements]] = False
        for j, conductor in enumerate(self.live):
            lifts[np.unique(self.dofs.element_dofs[conductor.elements]), j] = 1.0
        return np.flatnonzero(touched), lifts

    def admittance(self, coefficient) -> np.ndarray:
        """Y (n, n) [S/m] for the admittivity `coefficient` (n_elements, 2), real or complex."""
        free, lifts = self._potentials()
        operator = self.solver._stiffness(np.ascontiguousarray(coefficient), self.insulation).tocsr()
        loads = operator @ lifts
        real = not np.iscomplexobj(coefficient)
        factor = self.linear.factorize_host(operator[free][:, free].tocsr(), real=real, symmetric=True)
        values = lifts.astype(operator.dtype)
        values[free] = -factor.solve_host_block(loads[free])
        matrix = self.scale * (values.T @ (operator @ values))
        n = self.n_lines
        if matrix.shape[0] == n:
            return matrix
        return np.linalg.inv(np.linalg.inv(matrix)[:n, :n])       # no charge on the floating conductors

    # ---- both, over frequency ----
    def extract(self, frequencies, skin='automatic') -> LineResult:
        if skin not in SKIN_CHOICES:
            raise ValueError(f'{self.label}: skin must be one of {", ".join(SKIN_CHOICES)}, got {skin!r}')
        frequencies = np.asarray(frequencies, dtype=np.float64)
        omegas = 2.0 * math.pi * frequencies
        n = self.n_lines
        series, shunt = np.empty((2, omegas.size, n, n), dtype=np.complex128)
        resolution = np.zeros(omegas.size)
        surface = {conductor.name: np.zeros(omegas.size, dtype=bool) for conductor in self.conductors}
        per_omega = None
        for f, omega in enumerate(omegas):
            chosen = self._on_surface(omega, skin)
            for k in chosen:
                surface[self.conductors[k].name][f] = True
            resolution[f] = max([0.0] + [2.0 * conductor.size / skin_depth(omega, conductor.sigma)
                                         for k, conductor in enumerate(self.conductors) if k not in chosen
                                         and conductor.thickness > skin_depth(omega, conductor.sigma)])
            series[f] = self.impedance(omega, chosen)
            relative = np.where(self.insulation[:, None], self.solver.admittivity_at(omega)[0], 0.0) / omega
            if per_omega is None or np.any(np.abs(relative - per_omega) > _SAME * np.abs(per_omega)):
                per_omega, matrix = relative, self.admittance(relative)
            shunt[f] = omega * matrix
        self._warn(frequencies, surface, resolution)
        asymmetry = max(self._symmetric(series, 'impedance'), self._symmetric(shunt, 'admittance'))
        series, shunt = (0.5 * (matrix + np.swapaxes(matrix, 1, 2)) for matrix in (series, shunt))
        for matrix, what in ((series, 'resistance'), (shunt, 'conductance')):
            values = np.linalg.eigvalsh(matrix.real)
            if (values[:, 0] < -_NEGATIVE * np.abs(matrix).max(axis=(1, 2))).any():
                raise RuntimeError(f'{self.label}: the {what} matrix is not positive semidefinite: a line that '
                                   'amplifies. Check the signs of the material losses and refine the mesh')
        lines = CoupledLines(tuple(conductor.name for conductor in self.live[:n]), frequencies, series.real,
                             series.imag / omegas[:, None, None], shunt.real, shunt.imag / omegas[:, None, None])
        vacuum = self.admittance(np.full((self.mesh.n_elements, 2), EPS0))
        dc_resistance, dc_inductance = self.dc()
        return LineResult(lines, dc_resistance, dc_inductance, MU0 * EPS0 * np.linalg.inv(vacuum), surface, resolution,
                          asymmetry)

    def _on_surface(self, omega, skin) -> tuple:
        if skin == 'resolved':
            return ()
        chosen = []
        for k, conductor in enumerate(self.conductors):
            depth = skin_depth(omega, conductor.sigma)
            if skin == 'surface_impedance' or (2.0 * conductor.size > depth and conductor.thickness >= THICK * depth):
                chosen.append(k)
        return tuple(chosen)

    def _warn(self, frequencies, surface, resolution) -> None:
        check = model_check_of(self.solver.domain)
        metallic = float(self.sigma[self.passive].max()) if self.passive.any() else 0.0
        if metallic > UNDECLARED:
            check.warn(f'{self.label}: a material of {metallic:.3g} S/m belongs to no terminal or ground',
                       'it carries return current along the line as if connected to the ground; give a separate '
                       "conductor a terminal with drive 'floating'")
        coarse = np.flatnonzero(resolution > 1.0)
        if coarse.size:
            check.warn(f'{self.label}: from {frequencies[coarse[0]]:.4g} Hz to {frequencies[coarse[-1]]:.4g} Hz the '
                       f'elements at the conductor surfaces are up to {resolution.max():.2g} times too deep for the '
                       'skin depth', 'the resistance is uncertain there: refine the mesh at the conductors')
        for conductor in self.conductors:
            shallow = [frequency for frequency, used in zip(frequencies, surface[conductor.name])
                       if used and conductor.thickness < THICK * skin_depth(2.0 * math.pi * frequency, conductor.sigma)]
            if shallow:
                check.warn(f"{self.label}: '{conductor.name}' is thinner than {THICK:g} skin depths up to "
                           f'{shallow[-1]:.4g} Hz', 'its surface impedance does not hold there: solve its inside')

    def _symmetric(self, matrices, what) -> float:
        error = float(np.max(np.abs(matrices - np.swapaxes(matrices, 1, 2)).max(axis=(1, 2))
                             / np.abs(matrices).max(axis=(1, 2))))
        if error > _ASYMMETRY:
            raise RuntimeError(f'{self.label}: the {what} matrix breaks reciprocity by {error:.2g}')
        return error


def skin_depth(omega, sigma) -> float:
    return math.sqrt(2.0 / (omega * MU0 * sigma))


def _complex_parts(assemble, dofs, edges, coefficient):
    """A real edge assembler applied to a complex coefficient per mesh edge."""
    return assemble(dofs, edges, coefficient.real) + 1j * assemble(dofs, edges, coefficient.imag)
