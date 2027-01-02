"""membrane in a 1D model (MembraneLinePhysics): complex line elements (fem.line_fem) on the cells of the line for D (1 +
j eta) (w'''' - 2 k_y^2 w'' + k_y^4 w) - (T_xx (1 + j eta) w')' + T_yy (1 + j eta) k_y^2 w - rho_s omega^2 w = p (a strip
uniform along y, or a guide along y with axial wavenumber k_y; Lagrange P1 / P2, Hermite cubic with bending), and
LineHarmonicSystem: fem.harmonic.HarmonicSystemBase on a line."""
# Dofs ascend along the line (fem.line_fem: P1 node k; P2 node 2 k, midpoint 2 e + 1; Hermite w 2 k, w' 2 k + 1); the
# system numbering is the dofs of the active (non-hole) elements in that order. Hermite slope dofs are scaled by the
# mean cell width h (the system solves for h w': dof_scale 1 / h, the slope basis / h), so the w and w' rows of the SI
# operator, ~1 / h^2 apart, are equilibrated for the factor and ARPACK (line_fem's slope basis is already h x O(1): a
# scale of h instead of 1 / h widens the gap to 1 / h^4, which broke plate_ports' strip eig); `values` and resonance
# fields are physical. Units per unit length along y: loads N/m (end forces, point forces), pressure Pa. Bending:
# clamped ends hold w and w', simply supported ends w only, symmetry ends w' only. The plate energy D (W''^2 + 2 (1 -
# nu) k_y^2 W'^2 + k_y^4 W^2 - 2 nu k_y^2 W W'') keeps the Poisson coupling as -nu D k_y^2 (C + C^T), C = int phi
# phi'' (as plate_ports.PlateStrip), so free ends and hole edges get M = -D (W'' - nu k_y^2 W) = 0.
# A ribbon of width b(x) (material ribbon_width) is the same line with everything multiplied by b per cell: b T, b rho_s,
# b D, b E h (uniaxial: it may contract) and the loads, so its energies, masses and forces are those of the ribbon itself and
# a uniform width changes no frequency, Q or motion. Its force b T is one number per piece of film (equilibrium): checked,
# or found from the stress before the release (tension_before_release).
from dataclasses import dataclass, fields

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, TENSOR_MESH
from ...fem.assembly import congruence, restrict
from ...fem.fixed_pattern import scatter_add
from ...fem.harmonic import (HarmonicCondition, HarmonicEigenPencil, HarmonicSystemBase, dirichlet_values, is_zero,
                             system_positions)
from ...fem.line_fem import (active_dofs, assemble_line_bending, assemble_line_load, assemble_line_mass,
                             assemble_line_matrix, assemble_line_stiffness, assemble_point_load, dof_points, end_dofs, evaluate_line,
                             line_dofs, line_evaluation_matrix)
from ...fem.quadrature import gauss_line
from .bending_loss import assemble_line_bending_loss
from .materials import POISSON_ARRAY, SHEET_MODULUS_ARRAY, WIDTH_ARRAY
from .rest_shape import ExtendedSystem
from .renderer import MEMBRANE_FIELD_INFOS, PHASOR_FIELD_NAMES, MembraneLineRenderer
from .solver_common import MembraneBase, complex_amplitude
from .tension_field import tension_field

LINE_FACES = ('x_lo', 'x_hi')
_CLAMPED = HarmonicCondition('dirichlet', 0.0)
_ELECTRODE_DEGREE = 7   # 1 / gap^2 x a shape function
_SHAPE_DEGREE = 12   # |w|^4 of a Hermite cubic
_FORCE_RTOL = 1e-2   # width x tension of a ribbon may vary by this much (rounded inputs); more is no equilibrium


def _point_matrix(positions, values, size):
    """CSR (size, size) holding values at the diagonal positions (end admittance / damping)."""
    from scipy.sparse import csr_matrix
    positions = np.asarray(positions, dtype=np.int64)
    values = np.broadcast_to(np.asarray(values), positions.shape)
    return csr_matrix((values, (positions, positions)), shape=(size, size))


def _diagonal(values):
    from scipy.sparse import diags
    return diags(np.asarray(values, dtype=np.float64)).tocsr()


@dataclass(frozen=True, eq=False)
class ScaledEigenPencil(HarmonicEigenPencil):
    """HarmonicEigenPencil of a scaled system: spread returns physical full-numbering fields (x dof_scale)."""
    dof_scale: object = None

    def spread(self, vector) -> np.ndarray:
        full = super().spread(vector)
        return full if self.dof_scale is None else full * self.dof_scale


class LineHarmonicSystem(ExtendedSystem, HarmonicSystemBase):
    """Complex scalar harmonic system bending (u'')'' - (a u')' + (b + j omega c - omega^2 m) u = f on Lagrange P1 / P2
    or Hermite cubic line elements (fem.line_fem) over cell edges [m]; faces 'x_lo' / 'x_hi' are the end value dofs
    (Neumann / Robin values are point terms there), no PML. Coefficients: number or (n_elements,) arrays; bending only on
    Hermite. Hermite slope unknowns are scaled by the mean cell width (module header)."""
    faces = LINE_FACES

    def __init__(self, edges, order=2, linear_solver=None, *, family='lagrange', symmetric=True,
                 label=lambda: 'line harmonic fem'):
        if (family, order) not in (('lagrange', 1), ('lagrange', 2), ('hermite', 3)):
            raise ValueError(f'{label()}: line elements must be lagrange 1 / 2 or hermite 3, got {family} {order!r}')
        self.order = int(order)
        self.family = family
        self.dofs = line_dofs(edges, family, self.order)
        self.dof_scale = np.ones(self.dofs.n_dofs)
        if family == 'hermite':
            self.dof_scale[1::2] = 1.0 / float(np.mean(self.dofs.widths))   # unknown h w' (physical = scaled x this)
        self.bending = 0.0
        self.curvature_coupling = 0.0   # c of -int c (u v'' + u'' v) dx (plate nu D k_y^2)
        self.film_loss_matrix = None    # L of the last assembly
        self.film_loss = None           # f(dofs, global_ids) -> real CSR L of bending_loss.py (j L in K), or None
        # stiffness-type forms of the damping C (viscous, stiffness-proportional): a, b, bending, coupling as K's
        self.viscous = {'a': 0.0, 'b': 0.0, 'bending': 0.0, 'coupling': 0.0}
        super().__init__(self.dofs.n_dofs, linear_solver, None, 'dirichlet', symmetric, label)

    def set_bending(self, bending, curvature_coupling=0.0) -> None:
        """Bending coefficient D (number or (n_elements,), complex D (1 + j eta)) of (D u'')'' and the coupling c of
        -int c (u v'' + u'' v) dx (a plate's nu D k_y^2: free-end moments; Hermite only)."""
        if self.family != 'hermite' and not (is_zero(bending) and is_zero(curvature_coupling)):
            raise ValueError(f'{self.label()}: bending needs Hermite (C1) line elements')
        self.bending = bending
        self.curvature_coupling = curvature_coupling
        self.operator_dirty = True

    def set_viscous(self, a=0.0, b=0.0, bending=0.0, coupling=0.0) -> None:
        """Stiffness-type forms of the damping C (numbers or (n_elements,) real arrays): -(a u')' + b u + (bending
        u'')'' - coupling (u v'' + u'' v), assembled like K's terms into C (viscous, stiffness-proportional damping
        beta K per element); the mass-type damping stays set_coefficients(damping=)."""
        if self.family != 'hermite' and not (is_zero(bending) and is_zero(coupling)):
            raise ValueError(f'{self.label()}: bending damping needs Hermite (C1) line elements')
        self.viscous = {'a': a, 'b': b, 'bending': bending, 'coupling': coupling}
        self.operator_dirty = True

    def _stiffness_forms(self, dofs, active, global_ids, a, b, bending, coupling) -> list:
        """Restricted CSR terms of -(a u')' + b u + (bending u'')'' - coupling (u v'' + u'' v) (zero terms skipped; C
        and C^T as two terms: no csr + csr, the pattern stays fixed)."""
        terms = []
        if not is_zero(a):
            terms.append(restrict(assemble_line_stiffness(dofs, a, elements=active), global_ids))
        if not is_zero(b):
            terms.append(restrict(assemble_line_mass(dofs, b, elements=active), global_ids))
        if not is_zero(bending):
            terms.append(restrict(assemble_line_bending(dofs, bending, elements=active), global_ids))
        if not is_zero(coupling):
            matrix = assemble_line_matrix(dofs, coupling, 0, 2, elements=active)
            terms.append(restrict(-matrix, global_ids))
            terms.append(restrict(-matrix.T.tocsr(), global_ids))
        return terms

    def active_elements(self) -> np.ndarray:
        if self.active is None:
            return np.ones(self.dofs.n_elements, dtype=bool)
        if self.active.shape != (self.dofs.n_elements,):
            raise ValueError(f'{self.label()}: active mask has shape {self.active.shape}, expected '
                             f'({self.dofs.n_elements},)')
        return self.active

    def face_entities(self, face) -> np.ndarray:
        """Full-numbering value dof of the end node of a face."""
        return end_dofs(self.dofs, face)

    def _assemble_terms(self) -> dict:
        dofs = self.dofs
        active = self.active_elements()
        if not active.any():
            raise ValueError(f'{self.label()}: no active element')
        global_ids = np.flatnonzero(active_dofs(dofs, active)).astype(np.int64)
        size = global_ids.size
        coefficients = self.coefficients
        if not is_zero(coefficients.get('damping_a', 0.0)):
            raise ValueError(f'{self.label()}: a line takes its viscous stiffness damping through set_viscous')
        stiffness = [restrict(assemble_line_stiffness(dofs, coefficients['a'], elements=active), global_ids)]
        stiffness += self._stiffness_forms(dofs, active, global_ids, 0.0, 0.0, self.bending, self.curvature_coupling)
        if self.film_loss is not None:
            self.film_loss_matrix = self.film_loss(dofs, global_ids)
            stiffness.append(1j * self.film_loss_matrix)
        damping = self._stiffness_forms(dofs, active, global_ids, **self.viscous)
        mass = []
        for key, terms in (('b', stiffness), ('damping', damping), ('mass', mass)):
            if not is_zero(coefficients[key]):
                terms.append(restrict(assemble_line_mass(dofs, coefficients[key], elements=active), global_ids))
        points = dof_points(dofs)
        scale = self.dof_scale[global_ids]
        boundary_load = np.zeros(size, dtype=np.complex128)
        constraints = []
        for entities, condition, sequence in self._condition_items():
            positions, _ = system_positions(global_ids, entities)
            if not positions.size:
                continue
            if condition.kind == 'dirichlet':
                values = dirichlet_values(condition.value, points[global_ids[positions]][:, None])
                constraints.append((sequence, positions, values / scale[positions]))
                continue
            if condition.kind == 'robin':
                if not is_zero(condition.admittance):
                    stiffness.append(_point_matrix(positions, condition.admittance, size))
                if not is_zero(condition.damping):
                    damping.append(_point_matrix(positions, condition.damping, size))
            if callable(condition.value):
                raise ValueError(f'{self.label()}: a line end takes a number as its Neumann / Robin value')
            if not is_zero(condition.value):
                scatter_add(boundary_load, positions, np.full(np.size(positions), complex(condition.value)))
        transform = _diagonal(scale)
        stiffness, damping, mass = ([congruence(transform, matrix) for matrix in terms]
                                    for terms in (stiffness, damping, mass))
        return self._extended({'global_ids': global_ids, 'stiffness': stiffness, 'damping': damping, 'mass': mass,
                               'boundary_load': boundary_load * scale, 'constraints': constraints,
                               'in_window': np.ones(size, dtype=bool)})

    def _source_load(self) -> np.ndarray:
        dofs, global_ids = self.dofs, self.film_ids
        active = self.active_elements()
        full = np.zeros(dofs.n_dofs, dtype=np.complex128)
        if self.source is not None and not is_zero(self.source):
            full += assemble_line_load(dofs, self.source, elements=active)
        if self.point_loads:
            positions = np.array([point[0] for point, _ in self.point_loads], dtype=np.float64)
            values = np.array([value for _, value in self.point_loads], dtype=np.complex128)
            point_load = assemble_point_load(dofs, positions, values)
            outside = ~active_dofs(dofs, active) & (point_load != 0.0)
            if outside.any():
                raise ValueError(f'{self.label()}: point load(s) on dofs of no active element (a hole) at x = '
                                 f'{dof_points(dofs)[outside].tolist()} m')
            full += point_load
        return self._padded((full * self.dof_scale)[global_ids])

    def _physical_values(self, full) -> np.ndarray:
        """The physical (unscaled) full-numbering values of scaled system values (HarmonicSystemBase hook)."""
        return full * self._padded(self.dof_scale, 1)

    def expect_order(self, runtime) -> None:
        """A chain of cells: minimum degree leaves no fill to save."""

    def eigen_pencil(self, region_elements=None, damped=False) -> ScaledEigenPencil:
        """The scaled eigen pencil whose spread gives physical fields."""
        pencil = super().eigen_pencil(region_elements, damped=damped)
        return ScaledEigenPencil(**{item.name: getattr(pencil, item.name) for item in fields(pencil)},
                                 dof_scale=self._padded(self.dof_scale, 1))

    def _element_rows(self, element_mask) -> np.ndarray:
        """Bool per system dof touched by the masked active elements."""
        mask = np.asarray(element_mask, dtype=bool) & self.active_elements()
        return self._padded(active_dofs(self.dofs, mask)[self.film_ids])


class MembraneLinePhysics(MembraneBase):
    """Membrane in a 1D model (a padding-free tensor Domain one cell across): line elements on the window cells (Hermite
    cubic when a material sets bending_stiffness), the axial wavenumber k_y as the T_yy k_y^2 (and D k_y^2 / k_y^4)
    terms; ends x_lo / x_hi clamped, simply supported or free (a force per length there)."""

    _valid_faces = LINE_FACES

    def __init__(self, domain, *, linear_solver=None, eigen_solver=None, target_frequency=0.0,
                 discretization='quadratic', axial_wavenumber=0.0, tension_before_release=False, dynamics=None):
        coordinates = getattr(domain, 'coordinates', None)
        if domain.grid_kind != TENSOR_MESH or not getattr(coordinates, 'line', False):
            raise ValueError('membrane: MembraneLinePhysics needs a 1D model (DomainSpec size_y null); a 2D model '
                             'runs on a triangle mesh (MembraneFEMPhysics)')
        if not np.isfinite(float(axial_wavenumber)):
            raise ValueError(f'membrane: axial_wavenumber must be finite, got {axial_wavenumber!r}')
        self.axial_wavenumber = float(axial_wavenumber)
        self.tension_before_release = bool(tension_before_release)   # the materials' tension is that of the unreleased film
        if dynamics is not None and self.axial_wavenumber != 0.0:
            raise ValueError('membrane: axial_wavenumber is a frequency-domain guide setting; the time domain takes 0')
        super().__init__(domain, linear_solver=linear_solver, eigen_solver=eigen_solver,
                         target_frequency=target_frequency, discretization=discretization, dynamics=dynamics)

    # --- geometry hooks -------------------------------------------------------------
    def _prepare_geometry(self) -> None:
        window_x, window_y = self.domain.physical_window()
        self._window = (window_x, window_y)
        edges = np.asarray(self.domain.cell_edges()[0], dtype=np.float64)[window_x.start:window_x.stop + 1]
        self.line_family, self.line_order = ('hermite', 3) if self.bending else ('lagrange', self.order)
        self.line_dofs = line_dofs(edges, self.line_family, self.line_order)
        self._centres = 0.5 * (edges[:-1] + edges[1:])
        self._centre_evaluation = None   # (line dofs, centre CSR, values, centre values) of _element_phasors
        self._face_clamps = set()
        self._face_supports = set()  # simply supported ends (w held, slope free)
        self._face_symmetries = set()  # even mirror ends (w' held with bending, w free)
        self._face_odd_mirrors = set()   # antisymmetry ends (in _face_supports too)
        self._face_forces = {}    # face -> complex force per length along y [N/m]
        self._point_forces = []     # (x, complex force per length along y [N/m])
        self._pressure = np.zeros(self._centres.size, dtype=np.complex128)   # [Pa] per cell

    def _element_text(self) -> str:
        return 'Hermite cubic' if self.line_family == 'hermite' else f'P{self.order}'

    def _displacement_dofs(self):
        return slice(0, self._n_full(), 2 if self.line_family == 'hermite' else None)

    def _dof_points(self) -> np.ndarray:
        return dof_points(self.line_dofs)[:, None]

    def _field_shape(self) -> tuple:
        return tuple(self.domain.materials.shape)

    def _n_elements(self) -> int:
        return int(self._centres.size)

    def _n_full(self) -> int:
        return int(self.line_dofs.n_dofs)

    def _stretch_window(self) -> np.ndarray:
        return np.ones(self._n_elements(), dtype=bool)

    def _bare_neighbours(self, elements, others) -> np.ndarray:
        beside = np.zeros_like(elements)
        beside[1:] |= elements[:-1]
        beside[:-1] |= elements[1:]
        return np.flatnonzero(beside & others)

    def _element_places(self, elements) -> str:
        return 'near x = ' + ', '.join(f'{self._centres[index]:.4g} m' for index in elements[:3])

    def _film_dofs(self, system) -> np.ndarray:
        return system.dofs.element_dofs[system.active_elements()]

    def _end_position(self, face) -> float:
        return float(self.line_dofs.edges[0 if face == 'x_lo' else -1])

    def _face_dofs(self, system, face) -> np.ndarray:
        return end_dofs(system.dofs, face)

    def _pad_pieces(self, system, pad) -> list:
        return [end_dofs(system.dofs, pad.face)]

    def _shape_samples(self, system, fields):
        t, weights = gauss_line(_SHAPE_DEGREE)
        cells = np.flatnonzero(system.active_elements())
        edges, widths = (np.asarray(values, dtype=np.float64) for values in (self.line_dofs.edges, self.line_dofs.widths))
        x = (edges[cells, None] + widths[cells, None] * t).ravel()
        yield ((line_evaluation_matrix(self.line_dofs, x) @ np.stack(fields, axis=1)[:self._n_full()]).T, (widths[cells, None] * weights).ravel(),
               np.repeat(self._read_coefficients().density[cells], t.size), x[:, None])

    def _new_stretching(self, system, elements, modulus, poisson, condense=True):
        """LineStretching of every run of stretching cells: held along x where it ends on a held or mirror end of the
        line; an end at a hole or on a free end carries no tension increase."""
        from .stretching import LineStretching
        if self.axial_wavenumber != 0.0:
            raise ValueError(f'{self._label()}: sheet_youngs_modulus with an axial_wavenumber: the stretching of a wave '
                             'along the guide is not solved in a 1D cross-section')
        return LineStretching(self.line_dofs, system.global_ids[system.film_free], system.dof_scale, modulus, poisson,
                              self._pieces(elements), self._read_coefficients().density, self._stretching_loss())

    def _static_factorizer(self, system):
        return lambda matrix: system.linear_solver.factorize_host(matrix, real=True, symmetric=True)

    def _electrode_points(self, system, elements) -> tuple:
        t, weights = gauss_line(_ELECTRODE_DEGREE)
        cells = np.flatnonzero(elements)
        edges, widths = (np.asarray(values, dtype=np.float64) for values in (self.line_dofs.edges, self.line_dofs.widths))
        x = (edges[cells, None] + widths[cells, None] * t).ravel()
        matrix = line_evaluation_matrix(self.line_dofs, x).tocsc()[:, system.film_ids].multiply(
            system.dof_scale[system.film_ids][None, :]).tocsr()
        size = (widths * self._load_width())[cells, None]
        return matrix, (size * weights).ravel(), np.repeat(cells, t.size)

    def _pieces(self, elements) -> list:
        """[(first cell, last cell + 1, held along x at both ends)] of the runs of the bool cells."""
        kept = self._face_clamps | self._face_supports | self._face_symmetries
        steps = np.diff(np.concatenate(([0], elements.astype(np.int8), [0])))
        return [(int(first), int(last), (first == 0 and 'x_lo' in kept) and (last == elements.size and 'x_hi' in kept))
                for first, last in zip(np.flatnonzero(steps == 1), np.flatnonzero(steps == -1))]

    # --- ribbon (material ribbon_width) -----------------------------------------------
    def _ribbon(self, width, tension, coupled, density, bending, film_bending, poisson) -> tuple:
        label = self._label()
        film = (density > 0.0) | (tension[0] != 0.0) | (bending > 0.0)
        if (width < 0.0).any() or not np.all(np.isfinite(width)) or (film & (width == 0.0)).any():
            bad = np.flatnonzero(~np.isfinite(width) | (width < 0.0) | (film & (width == 0.0)))
            raise ValueError(f'{label}: {WIDTH_ARRAY} must be > 0 on the whole film; it is not {self._places_text(bad)}')
        if self.axial_wavenumber != 0.0:
            raise ValueError(f'{label}: {WIDTH_ARRAY} with an axial_wavenumber: a wave along y has no ribbon of a width')
        if any(np.any(values != 0.0) for values in coupled):
            raise ValueError(f'{label}: {WIDTH_ARRAY} with a coupled tension: the solid of a 1D model knows no widths, so '
                             'its stress is not that of the ribbon; set the tension of the material')
        strain, modulus = self._film_strain(tension, poisson) if self.tension_before_release else (None, None)
        force = np.zeros(width.size)
        for first, last, held in self._pieces(film):
            cells = slice(first, last)
            lengths = np.asarray(self.line_dofs.widths, dtype=np.float64)[cells]
            if strain is not None:
                if not held and not (bending[cells] > 0.0).all():
                    raise ValueError(f'{label}: tension_before_release: the ribbon {self._places_text(np.array([first]))} '
                                     'is not held at both ends, so the release leaves it without tension; hold it, or '
                                     'set bending_stiffness')
                # free to contract: the strain of the film on its substrate, spread over the compliances in series
                force[cells] = (np.sum(strain[cells] * lengths) / np.sum(lengths / (modulus * width)[cells]) if held else 0.0)
                continue
            pulls = (width * tension[0])[cells]
            force[cells] = np.average(pulls, weights=lengths)
            if np.ptp(pulls) > _FORCE_RTOL * np.abs(pulls).max():
                low, high = first + int(np.argmin(pulls)), first + int(np.argmax(pulls))
                raise ValueError(
                    f'{label}: the force {WIDTH_ARRAY} x tension must be the same along the whole ribbon, but it runs from '
                    f'{pulls.min():.4g} N {self._places_text(np.array([low]))} to {pulls.max():.4g} N '
                    f'{self._places_text(np.array([high]))}: a part that is twice as wide has half the tension. Or give the '
                    'tension before the release (stress of the film on its substrate x thickness) with the setting '
                    'tension_before_release')
        self._widths = width
        zero = np.zeros(width.size)   # free sides: no tension across the ribbon
        return [force, zero, zero], density * width, bending * width, film_bending * width

    def _film_strain(self, tension, poisson) -> tuple:
        """Per cell (strain along x [1], E h [N/m]) of the film on its substrate under these tension components; (0, 1) off
        the stretching film (tension_before_release)."""
        materials = self.domain.materials
        present = set(materials.property_names())
        if SHEET_MODULUS_ARRAY not in present or POISSON_ARRAY not in present:
            raise ValueError(f'{self._label()}: tension_before_release needs {SHEET_MODULUS_ARRAY} and {POISSON_ARRAY}')
        modulus = self._host_array(getattr(materials, SHEET_MODULUS_ARRAY))
        pulled = tension[0] - poisson * tension[1]
        bare = np.flatnonzero(~(modulus > 0.0) & (pulled != 0.0))
        if bare.size:
            raise ValueError(f'{self._label()}: tension_before_release needs {SHEET_MODULUS_ARRAY} > 0 on the whole film; '
                             f'it is not {self._places_text(bare)}')
        modulus = np.where(modulus > 0.0, modulus, 1.0)
        return pulled / modulus, modulus

    @property
    def _tension_unit(self) -> str:
        return 'N/m' if self._widths is None else 'N (tension x width)'

    def _display_values(self, component) -> np.ndarray:
        values = super()._display_values(component)   # those of the film, not times its width
        if self._widths is None:
            return values
        return np.divide(values, self._widths, out=np.zeros_like(values), where=self._widths > 0.0)

    def _load_width(self, x=None):
        """Width [m] per cell, or at x the mean of the cells on both sides; 1 without a ribbon (loads are per m along y)."""
        self._read_coefficients()
        if self._widths is None:
            return 1.0
        if x is None:
            return self._widths
        edges = np.asarray(self.line_dofs.edges, dtype=np.float64)
        reach = 1e-9 * self.line_dofs.length
        sides = np.searchsorted(edges, [x - reach, x + reach], side='right') - 1
        return float(self._widths[np.clip(sides, 0, self._widths.size - 1)].mean())

    def materials_changed(self, names) -> None:
        super().materials_changed(names)
        if WIDTH_ARRAY in names:
            self._discard_system()   # the loads hold the width

    def _discard_system(self) -> None:
        super()._discard_system()
        if self.tension_before_release:   # the holds of the ends enter the release
            self._coefficients_dirty = True

    def _element_measures(self, system) -> np.ndarray:
        """Cell widths [m] x 1 m along y (a 1D model is per m of width)."""
        return np.asarray(self.line_dofs.widths, dtype=np.float64)

    def _element_values(self, array) -> np.ndarray:
        return np.asarray(array, dtype=np.float64)[self._window].reshape(-1)

    def _field_array(self, values) -> np.ndarray:
        full = np.zeros(self._field_shape())
        full[self._window] = np.asarray(values).reshape(-1, 1)
        return full

    def _new_system(self, pml, ports=True):
        system = LineHarmonicSystem(self.line_dofs.edges, self.line_order, self.linear_solver,
                                    family=self.line_family, label=self._label)
        for face in LINE_FACES:
            if face in self._face_clamps or face in self._face_supports:
                system.set_face_condition(face, _CLAMPED)
            elif face in self._face_forces:
                system.set_face_condition(face, HarmonicCondition('neumann', self._face_forces[face]
                                                                  * self._load_width(self._end_position(face))))
            slope_held = face in self._face_clamps or face in self._face_symmetries
            if slope_held and self.line_family == 'hermite':
                system.add_boundary_condition(end_dofs(system.dofs, face, value=False, slope=True), _CLAMPED)
        for x, force in self._point_forces:
            system.add_point_load((x,), force * self._load_width(x))
        pressure = self._total_pressure() * self._load_width()
        if np.any(pressure != 0.0):
            system.set_source(pressure)
        return system

    def _apply_coefficients(self, system, coefficients) -> None:
        """a = (T_xx + 2 (1 - nu) D k_y^2) (1 + j eta), b = (T_yy k_y^2 + D k_y^4) (1 + j eta), bending D (1 + j eta),
        curvature coupling nu D k_y^2 (1 + j eta), mass rho_s per cell; viscous damping rho_s alpha (mass type) and
        beta x the real stiffness forms; holes inactive (tension_xy unused)."""
        factor = (1.0 + 1j * coefficients.loss) if coefficients.lossy else 1.0
        k_squared = self.axial_wavenumber ** 2
        bending = coefficients.bending
        stiffness = (coefficients.tension_xx + 2.0 * (1.0 - coefficients.poisson) * bending * k_squared) * factor
        transverse = (coefficients.tension_yy * k_squared + bending * k_squared ** 2) * factor
        if coefficients.bending_lossy:   # + the loss of the bending alone
            lossy_bending = 1j * coefficients.bending_loss * bending
            stiffness = stiffness + 2.0 * (1.0 - coefficients.poisson) * lossy_bending * k_squared
            transverse = transverse + lossy_bending * k_squared ** 2
        damping = coefficients.damping_density() if np.any(coefficients.alpha != 0.0) else 0.0
        system.set_coefficients(a=self._varying(stiffness, 0, factor, coefficients),
                                b=self._varying(transverse, 1, k_squared * factor, coefficients)
                                if k_squared != 0.0 else 0.0,
                                mass=coefficients.density.copy(), damping=damping)
        if self.line_family == 'hermite':
            coupling = coefficients.poisson * bending * k_squared * factor
            if coefficients.bending_lossy:
                coupling = coupling + 1j * coefficients.bending_loss * coefficients.poisson * bending * k_squared
            system.set_bending(coefficients.complex_bending(), 0.0 if k_squared == 0.0 else coupling)
        beta = coefficients.beta
        if np.any(beta != 0.0):   # beta x every stiffness form (the real parts: the loss factor is not viscous)
            hermite = self.line_family == 'hermite'
            system.set_viscous(
                a=self._varying(beta * (coefficients.tension_xx
                                        + 2.0 * (1.0 - coefficients.poisson) * bending * k_squared), 0, beta, coefficients),
                b=self._varying(beta * (coefficients.tension_yy * k_squared + bending * k_squared ** 2), 1,
                                beta * k_squared, coefficients) if k_squared != 0.0 else 0.0,
                bending=beta * bending if hermite else 0.0,
                coupling=beta * coefficients.poisson * bending * k_squared if hermite and k_squared != 0.0 else 0.0)
        else:
            system.set_viscous()
        system.set_active(~coefficients.hole)
        self._apply_bending_loss(system, coefficients)

    def _tension_field(self, material, coupled, hole, raised=None):
        edges = np.asarray(self.line_dofs.edges, dtype=np.float64)
        cells = np.arange(len(edges) - 1)
        centres = 0.5 * (edges[:-1] + edges[1:])[:, None]
        return tension_field(np.stack([cells, cells + 1], axis=1), self._material_regions(hole), centres,
                             ((centres, material), (centres, coupled if raised is None else coupled + raised)), np.stack([cells[:-1], cells[1:]], axis=1),
                             edges[1:-1, None])

    @staticmethod
    def _varying(values, component, factor, coefficients):
        """The coefficient per cell as it is, or with a TensionField a callable f(x (m, q), cells (m,)): plus factor x what
        the tension component (0 xx, 1 yy) differs from its value at the cell centre."""
        field = coefficients.tension_field
        if field is None:
            return values
        centre = field.values[:, component]
        factor = np.broadcast_to(np.asarray(factor), centre.shape)

        def at_points(x, cells):
            change = field.at(x, cells)[..., component] - centre[cells][:, None]
            return np.asarray(values)[cells][:, None] + factor[cells][:, None] * change
        return at_points

    def _end_tension(self, coefficients) -> np.ndarray:
        """(n_cells, 2) T_xx at the lower and upper end of each cell."""
        if coefficients.tension_field is None:
            return np.stack([coefficients.tension_xx] * 2, axis=1)
        edges = np.asarray(self.line_dofs.edges, dtype=np.float64)
        ends = coefficients.tension_field.at(np.stack([edges[:-1], edges[1:]], axis=1), np.arange(len(edges) - 1))[..., 0]
        mean = coefficients.tension_xx[:, None]
        return np.where(mean > 0.0, np.maximum(ends, 1e-9 * mean), ends)

    def _apply_bending_loss(self, system, coefficients) -> None:
        """As MembraneFEMPhysics._apply_bending_loss: a plate strip has the loss in its D (the first cells are judged),
        a string or film strip takes the closed-form terms."""
        system.film_loss = None
        if not coefficients.bending_lossy:
            return
        if self.bending:
            beside = np.array([0 if face == 'x_lo' else self._n_elements() - 1 for face in self._face_clamps],
                              dtype=np.int64)
            beside = beside[coefficients.bending[beside] * coefficients.bending_loss[beside] > 0.0]
            tension = self._end_tension(coefficients).max(axis=1)
            self._judge_layers(beside, self.line_dofs.widths[beside] * np.sqrt(
                np.maximum(tension[beside], 0.0) / coefficients.bending[beside]))
            return
        system.film_loss = lambda dofs, ids: self._line_loss_form(dofs, ids, coefficients, coefficients.bending_loss)

    def _film_loss_form(self, system, coefficients, loss, layers=True, stored=False):
        return self._line_loss_form(system.dofs, system.film_ids, coefficients, loss, layers, stored)

    def _line_loss_form(self, dofs, global_ids, coefficients, loss, layers=True, stored=False):
        clamped = {0 if face == 'x_lo' else self._n_elements() for face in self._face_clamps} if layers else set()
        tension = self._end_tension(coefficients)
        if not layers:   # one value per cell: no kink
            tension = np.ones_like(tension)
        return restrict(assemble_line_bending_loss(
            dofs, coefficients.film_bending, loss, coefficients.poisson, tension, self.axial_wavenumber ** 2,
            clamped, ~coefficients.hole, None if stored else self._refuse_slack_layer, stored), global_ids)

    def _slack_tension(self, coefficients) -> np.ndarray:
        return coefficients.tension_xx   # along y the wave is given (axial_wavenumber): T_yy < 0 shifts it, no more

    def _element_sizes_squared(self) -> np.ndarray:
        return np.asarray(self.line_dofs.widths, dtype=np.float64) ** 2

    def _holds_inner_node(self, elements) -> bool:
        return bool((elements[1:] & elements[:-1]).any())

    def _region_width(self, elements) -> float:
        positions = np.concatenate(([0.0], np.cumsum(np.where(elements, self.line_dofs.widths, 0.0))))
        steps = np.diff(np.concatenate(([0], elements.astype(np.int8), [0])))
        return float((positions[np.flatnonzero(steps == -1)] - positions[np.flatnonzero(steps == 1)]).max(initial=0.0))

    def _probe_value(self, probe, values) -> complex:
        return complex(evaluate_line(self.line_dofs, values[:self._n_full()], [probe.location])[0])

    def _element_phasors(self) -> np.ndarray:
        """Complex128 w at the cell centres (0 in holes): the centre evaluation matrix kept per line dof map, the
        centre values per shown solution (`values` is replaced, never written in place, per show)."""
        coefficients = self._read_coefficients()
        kept = self._centre_evaluation
        if kept is None or kept[0] is not self.line_dofs:
            kept = self._centre_evaluation = (self.line_dofs, line_evaluation_matrix(self.line_dofs, self._centres),
                                              None, None)
        if kept[2] is not self.values:
            kept = self._centre_evaluation = kept[:2] + (self.values, kept[1] @ self.film_values)
        return np.where(coefficients.hole, 0.0, kept[3])

    # --- membrane API (the definition callbacks) --------------------------------------
    def add_pressure(self, mask, pressure, phase=0.0, time_function=None) -> None:
        """Add a pressure amplitude [Pa] (number or full-grid array) at phase [deg] on the cells under the mask; time
        domain: x time_function(t) (None = 1)."""
        cells = np.asarray(to_host(mask), dtype=bool)[self._window].reshape(-1)
        values = np.asarray(to_host(pressure), dtype=np.float64)
        values = values[self._window].reshape(-1) if values.ndim else np.broadcast_to(values, cells.shape)
        added = np.where(cells, complex_amplitude(values, phase), 0.0)
        self._pressure += added
        self._record_load(time_function, 'pressure', added)
        self._discard_system()

    def add_point_force(self, point, force, phase=0.0, time_function=None) -> None:
        """Add a transverse force per length along y [N/m] at phase [deg] on the line through x = point[0]; time
        domain: x time_function(t)."""
        x, value = float(point[0]), complex(complex_amplitude(force, phase))
        self._point_forces.append((x, value))
        self._record_load(time_function, 'point', (x,), value)
        self._discard_system()

    # --- time domain hooks (solver_common) ----------------------------------------------------
    def _probe_row(self, probe):
        return line_evaluation_matrix(self.line_dofs, np.array([float(probe.location)]))

    def _group_load(self, system, items) -> np.ndarray:
        """System-numbering load of one time-function group: pressure and point forces through the system's source
        load, end forces at the end value dofs (a held end drops its force)."""
        load = np.zeros(len(system.global_ids), dtype=np.complex128)
        pressure = np.zeros(self._n_elements(), dtype=np.complex128)
        points = []
        held = self._face_clamps | self._face_supports
        for kind, payload in items:
            if kind == 'pressure':
                pressure += payload[0]
            elif kind == 'point':
                points.append((np.asarray(payload[0], dtype=np.float64),
                               complex(payload[1]) * self._load_width(float(payload[0][0]))))
            elif kind == 'face':
                if payload[0] not in held:
                    positions, _ = system_positions(system.global_ids, system.face_entities(payload[0]))
                    load[positions] += (payload[1] * self._load_width(self._end_position(payload[0]))
                                        * system.dof_scale[system.global_ids[positions]])
            else:
                raise RuntimeError(f'{self._label()}: unknown load kind {kind!r} on a line')
        pressure = pressure * self._load_width()
        saved = (system.source, system.point_loads)
        system.source, system.point_loads = (pressure if np.any(pressure != 0.0) else None), points
        try:
            load += system._source_load()
        finally:
            system.source, system.point_loads = saved
            system._load = None
        return load

    def _initial_rows(self, system, elements, value) -> tuple:
        """Value dofs take value(x, 0); Hermite slope dofs its central difference in x (h = 1e-6 x the mean cell),
        scaled to system units (physical = system x dof_scale)."""
        rows = np.flatnonzero(system._element_rows(elements))
        full = system.global_ids[rows]
        x = np.asarray(dof_points(self.line_dofs), dtype=np.float64).reshape(-1)[full]

        def evaluated(coordinates):
            points = np.column_stack((coordinates, np.zeros_like(coordinates)))
            result = value(points) if callable(value) else float(value)
            return np.broadcast_to(np.asarray(result, dtype=np.float64), coordinates.shape)
        values = evaluated(x)
        if self.line_family == 'hermite':
            slope = (full % 2) == 1
            if slope.any():
                step = 1e-6 * float(np.mean(self.line_dofs.widths))
                values = values.copy()
                values[slope] = (evaluated(x[slope] + step) - evaluated(x[slope] - step)) / (2.0 * step)
        return rows, values / system.dof_scale[full]

    def add_probe_at(self, name, x):
        """Harmonic probe of w at x [m] on the line."""
        x = float(x)
        edges = self.line_dofs.edges
        if not edges[0] - 1e-9 * self.line_dofs.length <= x <= edges[-1] + 1e-9 * self.line_dofs.length:
            raise ValueError(f'membrane probe at x = {x} m lies off the line [{edges[0]}, {edges[-1]}] m')
        return self._new_probe(name, x)

    # --- display ----------------------------------------------------------------------
    def renderer(self):
        return MembraneLineRenderer(self)

    def window_field(self, component):
        """Float32 (nx, 1) run-backend array of a display field at the window cell centres (time domain: w(t) and
        w_velocity)."""
        self._sync_shown()
        if component == 'w_velocity':
            values = line_evaluation_matrix(self.line_dofs, self._centres) @ self.velocity_values()
            return self.xp.asarray(np.asarray(values).reshape(-1, 1), dtype=DTYPE)
        if component in PHASOR_FIELD_NAMES:
            phasors = self._element_phasors()
            parts = {'w_re': phasors.real, 'w_im': phasors.imag, 'w_abs': np.abs(phasors),
                     'w_phase': np.angle(phasors)}
            values = parts[component]
        elif component in MEMBRANE_FIELD_INFOS:
            values = self._display_values(component)
        else:
            raise KeyError(f"{self._label()} has no field '{component}'")
        return self.xp.asarray(np.asarray(values).reshape(-1, 1), dtype=DTYPE)
