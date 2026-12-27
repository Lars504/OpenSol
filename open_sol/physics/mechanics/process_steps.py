"""Process steps of the linear FEM solids (solid_mechanics on triangles, solid_mechanics_3d on tetrahedra): drawn
domains are deposited and removed one after another on one fixed mesh, each step a static equilibrium of the domains
present (ProcessSteps), with the fitted curvature and bow of a flat face after every step (BowProfile). Host numpy."""
# Birth of an element. A film is deposited on the structure as it stands, already deformed: at that moment its material
# has the as-deposited stress sigma0 and nothing else. With u_b the displacement of its nodes and T_b the temperature at
# that moment, its later stress is
#   sigma = sigma0 + C (B (u - u_b) - alpha (T - T_b)),
# and the equilibrium int B^T sigma dV = f over the elements present reads
#   K u = f - int B^T sigma0 dV + int B^T C alpha (T - T_b) dV + int B^T C B u_b dV.
# Only the last load is new; it is integrated by the rule of K, so u = u_b gives back sigma0 to round-off. Elements
# present from the start have u_b = 0 and the first temperature. u_b is kept per element, not per node: one node may
# belong to elements born at different times.
#   Interface nodes take the displacement the structure has. For nodes of absent elements only, u_b is a free choice:
# another choice u_b + w (w = 0 at the interface) shifts the solution there by w and leaves u - u_b, hence every
# stress, as it was. It decides only which displacement is shown for the film. Here: the elastic extension of the
# interface displacement into the new domain (K_nn u_n = -K_ni u_i), which follows a rigid motion exactly and keeps u -
# u_b small beside u; K_nn is a principal block of the positive definite K, so it needs no added stiffness.
#   Absent elements take no part in the assembly (no weak stand-in stiffness), so their nodes are no unknowns and no row
# is singular; their stress is 0. A removed element takes its stress along: the rest finds its new equilibrium. The
# problem is linear, so the order matters only through u_b and T_b.
#   T - T_b is written into the slot temperature_rise_ext, so the thermal load, the outputs and a restored state agree.
import math
from contextlib import contextmanager
from dataclasses import dataclass, field, replace

import numpy as np

from ...core.backend import array_module, to_host
from ...core.constants import DTYPE
from ...core.solver_base import ResultNotSolved
from .laminate import curvature_fit

DEPOSIT, REMOVE, TEMPERATURE = 'deposit', 'remove', 'temperature'
ACTIONS = (DEPOSIT, REMOVE, TEMPERATURE)
START = 'start'                       # name of the state before the first step
WHOLE = 'whole structure'
STARTING_PARTS = 'present from the start'
LARGE_DISPLACEMENT = 0.1              # of the largest extent of the structure: linear kinematics are doubtful (rule of
#                                       thumb: strain errors of the order of the squared rotation, 1 %)
_FLAT_TOLERANCE = 1e-9                # of the mesh size: nodes on the flat face
_STRESSES = {2: ('stress_xx', 'stress_yy', 'stress_zz', 'stress_xy'),
             3: ('stress_xx', 'stress_yy', 'stress_zz', 'stress_xy', 'stress_xz', 'stress_yz')}


@dataclass(eq=False)
class ProcessStep:
    """One step: parts = {domain name: bool (n_elements,)} deposited or removed (none: the temperature changes only)."""
    name: str
    action: str
    temperature: float                # [K]
    parts: dict = field(default_factory=dict)
    number: int = 0                   # 1-based, set by ProcessSteps.add

    def elements(self, n_elements) -> np.ndarray:
        union = np.zeros(n_elements, dtype=bool)
        for mask in self.parts.values():
            union |= mask
        return union


# ---- the two mesh kinds ----
class _Triangles:
    """Dof numberings and element integrals of the triangle solid. Nodal arrays are on the full-mesh map (n_global, 2);
    element arrays are (m, n_local, 2)."""
    components = 2

    def __init__(self, solid):
        self.solid = solid
        self.full = solid.system.full_dofs

    @property
    def n_nodes(self) -> int:
        return self.solid.system.n_global

    def element_nodes(self, elements) -> np.ndarray:
        return self.full.element_dofs[elements]

    def system_nodes(self) -> np.ndarray:
        """Full-mesh node of each node of the system."""
        return self.solid.system.dofs.global_ids

    def active(self) -> np.ndarray:
        active = np.zeros(self.n_nodes, dtype=bool)
        active[self.system_nodes()] = True
        return active

    def displacement(self) -> np.ndarray:
        nodal = np.zeros((self.n_nodes, self.components))
        nodal[self.system_nodes()] = self.solid.system.unknown
        return nodal

    def _vector_dofs(self, elements) -> np.ndarray:
        from ...fem.elasticity import vector_dofs
        dofs = self.solid.system.dofs
        return vector_dofs(dofs.element_dofs[dofs.element_position[elements]])

    def _broken(self, elements):
        """The map of `elements` alone with nodes of their own per element (numbered element by element)."""
        dofs = self.solid.system.dofs
        numbers = np.arange(len(elements) * dofs.n_local, dtype=np.int64)
        position = np.full(dofs.mesh.n_elements, -1, dtype=np.int64)
        position[elements] = np.arange(len(elements))
        return replace(dofs, elements=np.asarray(elements, dtype=np.int64), global_ids=numbers, copy_origin=None,
                       element_dofs=numbers.reshape(len(elements), dofs.n_local), element_position=position)

    def birth_load(self, elements, births) -> np.ndarray:
        """Flat int B^T C B u_b dV of the system by the rule of its stiffness."""
        from ...fem.elasticity import StressField, initial_stress_force
        from ...fem.fixed_pattern import scatter_add
        solid, dofs = self.solid, self.solid.system.dofs
        axisymmetric = solid.axisymmetric
        force = initial_stress_force(self._broken(elements), StressField(material=solid._coefficients,
                                                                         displacement=births.reshape(-1, 2)),
                                     axisymmetric=axisymmetric,
                                     degree=None if axisymmetric else max(2 * dofs.order - 2, 2))
        load = np.zeros(self.components * dofs.n_dofs)
        scatter_add(load, self._vector_dofs(elements).ravel(), -force)
        return load

    def strains(self, elements, births, reference_points) -> np.ndarray:
        from ...fem.elasticity import element_strains
        return element_strains(self._broken(elements), births.reshape(-1, 2), reference_points,
                               axisymmetric=self.solid.axisymmetric)[1]

    def geometric_stiffness(self, elements, displacement):
        """CSR K_sigma of the total stress whose elastic part follows the element displacements (m, n_local, 2)."""
        from scipy.sparse import csr_matrix

        from ...fem.assembly import congruence
        from ...fem.elasticity import StressField, assemble_geometric_stiffness
        solid, system = self.solid, self.solid.system
        initial = solid._initial_stress()
        stress = StressField(prescribed=None if initial is None else initial[:, solid._stress_rows()],
                             material=solid._coefficients, displacement=displacement.reshape(-1, 2),
                             thermal=solid._thermal_rows())
        matrix = assemble_geometric_stiffness(self._broken(elements), stress, axisymmetric=solid.axisymmetric).tocsr()
        columns = self._vector_dofs(elements).ravel()
        gather = csr_matrix((np.ones(columns.size), (np.arange(columns.size), columns)),
                            shape=(columns.size, self.components * system.dofs.n_dofs))
        return congruence(gather, matrix)

    def stresses(self, elements) -> dict:
        """{output: (m, n_local)} of the system's solution at the elements' own nodes."""
        from ...fem.elasticity import local_dof_points
        solid = self.solid
        return solid._output_values(solid.system.unknown, None, local_dof_points(solid.order), True, None, True,
                                    None)[1]

    def volumes(self, elements) -> np.ndarray:
        """Weights of the elements in a volume mean (areas; axisymmetric: x r)."""
        from ...fem.assembly import element_areas
        return element_areas(self.solid.system.dofs, self.solid.axisymmetric)

    def loaded_facets(self) -> list:
        """(edges, their elements (k, 2)) of the applied tractions and pressures."""
        pairs = self.solid.domain.mesh.edge_elements
        return [(edges, pairs[edges]) for edges in self.solid.loaded_edges()]


class _Tetrahedra(_Triangles):
    """The same for the tetrahedron solid, whose system keeps the full-mesh numbering."""
    components = 3

    def __init__(self, solid):
        self.solid = solid
        self.full = solid.system.full

    @property
    def n_nodes(self) -> int:
        return self.solid.system.n_dofs

    def system_nodes(self) -> np.ndarray:
        return np.arange(self.n_nodes)

    def active(self) -> np.ndarray:
        return self.solid.system.active.copy()

    def displacement(self) -> np.ndarray:
        return np.where(self.solid.system.active[:, None], self.solid.system.unknown, 0.0)

    def _vector_dofs(self, elements) -> np.ndarray:
        from ...fem.elasticity3d import vector_dofs_3d
        return vector_dofs_3d(self.full.element_dofs[elements])

    def _broken(self, elements):
        """Every element of the mesh is in a 3D map: those left out share one spare block of nodes, the last."""
        from ...fem.elasticity3d import element_inverse_jacobians_3d
        full, count = self.full, len(elements)
        row = np.full(full.mesh.n_elements, count, dtype=np.int64)
        row[elements] = np.arange(count)
        broken = replace(full, element_dofs=row[:, None] * full.n_local + np.arange(full.n_local),
                         n_dofs=(count + 1) * full.n_local, copy_origin=None, split_elements=None)
        element_inverse_jacobians_3d(full)
        broken.element_geometry.update(full.element_geometry)   # the same elements: J^-1 shared, read-only
        return broken

    @staticmethod
    def _padded(values) -> np.ndarray:
        """(m + 1, n_local, 3) flat nodal values with the spare block at 0."""
        return np.concatenate([values, np.zeros((1, *values.shape[1:]))]).reshape(-1, 3)

    def birth_load(self, elements, births) -> np.ndarray:
        from ...fem.elasticity import StressField
        from ...fem.elasticity3d import initial_stress_force_3d
        from ...fem.fixed_pattern import scatter_add
        full = self.full
        stress = StressField(material=self.solid._stiffness, displacement=self._padded(births))
        force = initial_stress_force_3d(self._broken(elements), stress, elements=elements, degree=2 * full.order - 2)
        load = np.zeros(3 * full.n_dofs)
        scatter_add(load, self._vector_dofs(elements).ravel(), -force[:3 * full.n_local * len(elements)])
        return load

    def strains(self, elements, births, reference_points) -> np.ndarray:
        from ...fem.elasticity3d import element_strains_3d
        return element_strains_3d(self._broken(elements), self._padded(births), reference_points, elements=elements)[1]

    def geometric_stiffness(self, elements, displacement):
        from scipy.sparse import csr_matrix

        from ...fem.assembly import congruence
        from ...fem.elasticity import StressField
        from ...fem.elasticity3d import assemble_geometric_stiffness_3d
        solid = self.solid
        thermal = np.where(solid._solid[:, None], solid._free_stress(), 0.0)
        stress = StressField(prescribed=solid._initial_stress(), material=solid._stiffness,
                             displacement=self._padded(displacement), thermal=thermal)
        matrix = assemble_geometric_stiffness_3d(self._broken(elements), stress, elements=elements).tocsr()
        columns = self._vector_dofs(elements).ravel()
        gather = csr_matrix((np.ones(columns.size), (np.arange(columns.size), columns)),
                            shape=(matrix.shape[0], 3 * self.full.n_dofs))
        return congruence(gather, matrix)

    def stresses(self, elements) -> dict:
        from ...fem.elasticity3d import local_dof_points_3d
        solid = self.solid
        strains = solid._point_values(local_dof_points_3d(solid.order))[1]
        outputs = solid._point_outputs(elements, strains, True, None, True)
        solid._point_cache = {}
        return outputs

    def volumes(self, elements) -> np.ndarray:
        return self.solid.domain.mesh.volumes(elements)

    def loaded_facets(self) -> list:
        pairs = self.solid.domain.mesh.face_elements
        return [(faces, pairs[np.asarray(faces, dtype=np.int64)]) for faces, _ in self.solid._tractions]


# ---- the sequence ----
class ProcessSteps:
    """The ordered steps of one solid (attribute process_steps). The solver asks restrict() in every assembly for the
    elements present, solve() in its static solve, strain_since_birth() in its strain evaluation."""

    def __init__(self, solid):
        self.solid = solid
        self.layout = _Tetrahedra(solid) if solid.domain.mesh.points.shape[1] == 3 else _Triangles(solid)
        self.steps = []
        self.profiles = []                    # BowProfile
        self._stage = None                    # elements present while solve() runs; None: those of the finished process
        self._start = self._final = None      # elements present before the first / after the last step (_plan)
        self._deposited = None                # int64 row of each element ever deposited, else -1
        self._birth = None                    # u_b (rows, n_local, components)
        self._birth_temperature = None        # T_b (n_elements,)
        self._strained = np.zeros(0, dtype=np.int64)   # present elements whose u_b is not 0
        self.reports, self.warnings = {}, ()  # step number (0: the start) -> report; texts for the results

    def add(self, step) -> ProcessStep:
        if step.action not in ACTIONS:
            raise ValueError(f"step '{step.name}': action must be one of {', '.join(ACTIONS)}, got {step.action!r}")
        if not (math.isfinite(step.temperature) and step.temperature > 0.0):
            raise ValueError(f"step '{step.name}': the temperature must be > 0 K, got {step.temperature!r}")
        self.steps.append(step)
        step.number = len(self.steps)
        self._final = None
        return step

    def add_profile(self, profile):
        self.profiles.append(profile)
        return profile

    # ---- which elements exist when ----
    def restrict(self, solid_elements) -> np.ndarray:
        """The elements with stiffness that are present: at the running step, else at the end of the process."""
        if self._final is None:
            self._refuse()
            self._plan(solid_elements)
        return solid_elements & (self._final if self._stage is None else self._stage)

    def _refuse(self) -> None:
        """Backstop of the validation: what the sequence of static states does not cover."""
        solid = self.solid
        if not self.steps:
            raise ValueError(f'{solid._label()}: process_history needs process_step features')
        refused = [text for text, flag in (
            ('geometric_nonlinearity', solid.geometric_nonlinearity),
            ('formulation mixed', solid.formulation == 'mixed'),
            ('piezoelectric', getattr(solid, 'piezoelectric', False)), ('periodic axes', any(solid.periodic)),
            ('an elastic PML', bool(solid.pml_faces)), ('guided modes', getattr(solid, 'guided', False)),
            ('azimuthal_order > 0', getattr(solid, 'azimuthal_order', 0) > 0),
            ('generalized plane strain', getattr(solid, 'out_of_plane', '') == 'generalized_plane_strain'),
            ('time integration with inertia', solid.dynamic),
            ('an electrostatic_transducer', solid.electrostatic_bias is not None),
            ('spring supports or interface layers', bool(solid.system.surface_terms)),
            ('gas films', bool(solid.squeeze_films)),
            ('temperature_change', bool(np.any(to_host(solid.fields.temperature_rise_ext))))) if flag]
        if refused:
            raise ValueError(f"{solid._label()}: process steps are not available with {', '.join(refused)}")

    def _plan(self, solid_elements) -> None:
        """Presence of every element through the steps; ValueError for a step that deposits what is there, removes what
        is not, touches no solid element or leaves nothing."""
        n_elements = solid_elements.size
        parts = [step.elements(n_elements) & solid_elements for step in self.steps]
        seen = np.zeros(n_elements, dtype=bool)
        absent = np.zeros(n_elements, dtype=bool)     # first appears in a deposit
        deposited = np.zeros(n_elements, dtype=bool)
        for step, part in zip(self.steps, parts):
            if step.action == DEPOSIT:
                absent |= part & ~seen
                deposited |= part
            seen |= part
        start = solid_elements & ~absent
        present = start.copy()
        for step, part in zip(self.steps, parts):
            with self._named(step):
                if step.action == TEMPERATURE:
                    if not present.any():
                        raise ValueError('nothing is there yet whose temperature could change')
                    continue
                for name, mask in step.parts.items():
                    if not np.any(mask & solid_elements):
                        raise ValueError(f"'{name}' holds no element with a stiffness (youngs_modulus or c11 > 0)")
                wrong = part & (present if step.action == DEPOSIT else ~present)
                if wrong.any():
                    state = ('is there already' if step.action == DEPOSIT else 'is not there')
                    raise ValueError(f'{int(wrong.sum())} of its {int(part.sum())} elements belong to material that '
                                     f'{state} at this step (do drawn domains overlap?)')
                present = present | part if step.action == DEPOSIT else present & ~part
                if not present.any():
                    raise ValueError('nothing is left of the structure')
        self._parts, self._start, self._final = parts, start, present
        rows = np.full(n_elements, -1, dtype=np.int64)
        rows[deposited] = np.arange(int(deposited.sum()))
        self._deposited = rows

    def birth_steps(self) -> np.ndarray:
        """(n_elements,) number of the last step that deposited an element, 0 of the starting parts: the strain since
        the deposit jumps between them."""
        born = np.zeros(self._final.size)
        for step, part in zip(self.steps, self._parts):
            if step.action == DEPOSIT:
                born[part] = step.number
        return born

    @contextmanager
    def _named(self, step):
        """Name the step in a refusal of its state."""
        try:
            yield
        except ValueError as exc:
            where = (f"process step {step.number} '{step.name}' ({step.action})" if isinstance(step, ProcessStep)
                     else step)
            raise ValueError(f'{self.solid._label()}, {where}: {exc}') from exc

    # ---- solution ----
    def solve(self) -> None:
        """Every step in order; the system then holds the last state (its structure stays assembled)."""
        solid, system = self.solid, self.solid.system
        solid._ensure_outputs()   # those of an earlier solution read its births
        if self._final is None:
            raise RuntimeError(f'{solid._label()}: process steps added after the assembly')
        count = int(self._deposited.max(initial=-1)) + 1
        self._birth = np.zeros((count, self.layout.full.n_local, self.layout.components))   # booked (estimate)
        self._birth_temperature = np.full(self._final.size, self.steps[0].temperature)
        self._strained = np.zeros(0, dtype=np.int64)
        self.reports, self.warnings = {}, ()
        ever = self._start | (self._deposited >= 0)
        # a cpu 'auto' back end is chosen once, by the first size it sees: the full structure, not a small first one
        system.runtime.hint_unknowns(self.layout.components * np.unique(self.layout.element_nodes(ever)).size)
        system.all_held_allowed = True   # a substrate held everywhere is a state like any other
        try:
            self._run()
        except Exception:
            system.operator_dirty = True   # some step's structure is assembled
            raise
        finally:
            self._stage = None
            system.all_held_allowed = False

    def _run(self) -> None:
        temperature = self.steps[0].temperature
        present = self._start.copy()
        if present.any():
            with self._named('process start'):
                self._enter(present)
                self._equilibrium(temperature)
                self._report(None, temperature)
        for step, part in zip(self.steps, self._parts):
            with self._named(step):
                if step.action == DEPOSIT:
                    before = None
                    if present.any():
                        if step.temperature != temperature:   # the film meets the structure at its own temperature
                            self._equilibrium(step.temperature)
                        before = self.layout.displacement(), self.layout.active()
                    present = present | part
                    self._enter(present)
                    self._bear(np.flatnonzero(part), before, step.temperature)
                elif step.action == REMOVE:
                    present = present & ~part
                    self._enter(present)
                if step.action != TEMPERATURE or step.temperature != temperature:
                    self._equilibrium(step.temperature)
                temperature = step.temperature
                self._report(step, temperature)

    def _enter(self, present) -> None:
        """Assemble the structure of the elements `present`."""
        self._stage = present
        self.solid._points_current = False   # the assembly must not sample the state it replaces
        self.solid._assemble()
        if self.solid.system.n_rigid_motions:
            raise ValueError(f'{self.solid.system.n_rigid_motions} rigid motion(s) of the structure are free: it has '
                             'no static state; hold it by supports or keep the part that anchors it')
        self._find_strained()

    def _find_strained(self) -> None:
        born = np.flatnonzero((self._stage if self._stage is not None else self._final) & (self._deposited >= 0))
        self._strained = born[self._birth[self._deposited[born]].any(axis=(1, 2))]

    def _bear(self, elements, before, temperature) -> None:
        """u_b and T_b of the elements deposited now on the structure `before` = (displacement, active nodes)."""
        nodal = np.zeros((self.layout.n_nodes, self.layout.components))
        if before is not None:
            nodal = self._extension(*before)
        self._birth[self._deposited[elements]] = nodal[self.layout.element_nodes(elements)]
        self._birth_temperature[elements] = temperature
        self._find_strained()

    def _extension(self, displacement, known) -> np.ndarray:
        """The displacement of the nodes `known`, continued elastically into the nodes of new elements only (held ones
        at their held value)."""
        from ...fem.fixed_pattern import free_restriction
        system, layout = self.solid.system, self.layout
        nodes = layout.system_nodes()
        active = layout.active()[nodes]
        known = known[nodes]
        values = np.where(known[:, None], displacement[nodes], 0.0)
        held = system.held[nodes] & (active & ~known)[:, None]
        values = np.where(held, system.held_values[nodes], values)
        unknown = ((active & ~known)[:, None] & ~held).reshape(-1)
        rhs = -(system.operator @ values.reshape(-1))[unknown]
        if rhs.any():   # else: an undeformed interface, or no node of its own
            xp = array_module(system.backend)
            solver = system.linear_solver
            solver.factorize_host_operator(free_restriction(system.operator, unknown), symmetric_known=True)
            solution = xp.zeros(rhs.size, dtype=np.float64)
            solver.solve(xp.asarray(rhs), solution, 'rhs')
            flat = values.reshape(-1).copy()
            flat[unknown] = np.asarray(to_host(solution), dtype=np.float64)
            values = flat.reshape(values.shape)
        nodal = np.zeros_like(displacement)
        nodal[nodes] = values
        return nodal

    def _equilibrium(self, temperature) -> None:
        """The static state of the assembled structure at `temperature` [K]."""
        solid, system = self.solid, self.solid.system
        change = np.where(self._stage, temperature - self._birth_temperature, 0.0)
        xp = solid.domain.xp
        xp.copyto(solid.fields.temperature_rise_ext, xp.asarray(change, dtype=DTYPE))
        solid._drop_host_inputs()
        load = solid._total_load()
        if self._strained.size:
            load = load + self.layout.birth_load(self._strained, self._birth[self._deposited[self._strained]])
        if system.free.any():
            system.solve(load)
        else:   # everything present is held
            system.accept_solution(system.fixed_values(), load)

    # ---- hooks of the solver ----
    def strain_since_birth(self, strains, reference_points) -> np.ndarray:
        """Strains (m, q, k) of the present elements at reference points minus those at their birth."""
        if not self._strained.size:
            return strains
        elements = np.flatnonzero(self.solid._solid)
        strains = np.array(strains)
        strains[np.searchsorted(elements, self._strained)] -= self.layout.strains(
            self._strained, self._birth[self._deposited[self._strained]], reference_points)
        return strains

    def shown_state(self) -> tuple:
        """What the outputs of the shown solution read (arrays replaced, never written, by the next solve)."""
        return self._birth, self._birth_temperature, self._strained, self.reports, self.warnings

    def show_state(self, state) -> None:
        self._birth, self._birth_temperature, self._strained, self.reports, self.warnings = state

    def solve_static_state(self, with_loads) -> str:
        """PrestressSolver hook of the solids: the process, then K_sigma of the last state in every pencil."""
        solid, system = self.solid, self.solid.system
        if not with_loads:
            raise ValueError(f'{solid._label()}: process steps are static states of every load; a frequency response '
                             'about them is not available')
        solid._static_solve()
        elements = np.flatnonzero(solid._solid)
        displacement = self.layout.displacement()[self.layout.element_nodes(elements)]
        displacement[np.searchsorted(elements, self._strained)] -= self._birth[self._deposited[self._strained]]
        geometric = self.layout.geometric_stiffness(elements, displacement)
        text = f'stress stiffening: K_sigma of the structure after the last of {len(self.steps)} process step(s)'
        solid._prestress = (True, geometric, text, None)
        if self.layout.components == 3:
            solid._drop_harmonic()
        system.release_factor()
        return text

    # ---- reports ----
    def _report(self, step, temperature) -> None:
        """Displacement and stresses of the state just solved, whole and per domain, and the bow of the profiles."""
        solid, layout = self.solid, self.layout
        solid._write_outputs()   # the flags of a static state; the output arrays are computed for the last one only
        nodal = layout.displacement()
        elements = np.flatnonzero(solid._solid)
        nodes = layout.element_nodes(elements)
        size = np.sqrt(np.sum(nodal ** 2, axis=1))[nodes].max(axis=1)
        values = layout.stresses(elements)
        corners = layout.components + 1
        volumes = layout.volumes(elements)
        names = _STRESSES[layout.components]
        means = np.stack([values[name][:, :corners].mean(axis=1) for name in names], axis=1)   # linear in an element
        von_mises = values['von_mises'].max(axis=1)
        solid._pending_outputs, solid._nodal, solid._points_current = set(), {}, False

        def row(name, members):
            weights = volumes[members] / volumes[members].sum()
            return [name, float(size[members].max()), float(von_mises[members].max()),
                    *(float(value) for value in weights @ means[members])]
        rows = [row(WHOLE, slice(None))]
        regions = {}
        if (self._deposited >= 0).any() or self._parts:
            regions[STARTING_PARTS] = self._start
        for other in self.steps:
            regions.update(other.parts)
        for name, mask in regions.items():
            members = mask[elements]
            if members.any():
                rows.append(row(name, members))
        warnings = list(self.warnings)
        points = layout.full.dof_points()[np.unique(nodes)]
        share = rows[0][1] / float(np.ptp(points, axis=0).max())
        name = START if step is None else step.name
        if share > LARGE_DISPLACEMENT:
            warnings.append(f"after '{name}' the largest displacement is {100.0 * share:.3g} % of the size of the "
                            'structure: small strains and rotations are assumed, so the shape and the curvature are '
                            'a rough estimate only')
        for facets, pairs in layout.loaded_facets():
            if len(facets) and not solid._solid[pairs][pairs >= 0].any():
                warnings.append(f"after '{name}' a boundary load acts on a face where no material is present: it does "
                                'nothing in that state')
        self.warnings = tuple(dict.fromkeys(warnings))
        number = 0 if step is None else step.number
        bows = {profile.name: profile.bow(nodal, layout.active()) for profile in self.profiles}
        self.reports[number] = {'name': name, 'action': START if step is None else step.action,
                                'temperature': float(temperature), 'rows': rows, 'bows': bows}

    def _solved(self, number) -> dict:
        report = self.reports.get(number)
        if report is None:
            raise ResultNotSolved(f'{self.solid._label()}: the process steps are not solved (a stationary study, or an '
                                  'eigenfrequency study with stress_stiffening, solves them)')
        return report

    def step_table(self, step) -> dict:
        """'table' of one step: a row for the whole structure and one per domain present."""
        report = self._solved(step.number)
        names = _STRESSES[self.layout.components]
        return {'kind': 'table',
                'columns': ['domain', 'displacement_max', 'von_mises_max', *(f'mean_{name}' for name in names)],
                'units': ['', 'm', 'Pa', *('Pa' for _ in names)], 'rows': [list(row) for row in report['rows']],
                'step': step.number, 'step_temperature': report['temperature'],
                'displacement_max': report['rows'][0][1], 'von_mises_max': report['rows'][0][2],
                'warnings': list(self.warnings)}

    def history_table(self, profile) -> dict:
        """'table' with a row per step: temperature, extremes, curvature and bow of a profile."""
        self._solved(self.steps[-1].number)
        rows = []
        for number, report in sorted(self.reports.items()):
            rows.append([number, report['name'], report['action'], report['temperature'], *report['rows'][0][1:3],
                         *report['bows'][profile.name]])
        last = dict(zip(profile.columns, rows[-1][6:]))
        return {'kind': 'table',
                'columns': ['step', 'name', 'action', 'step_temperature', 'displacement_max', 'von_mises_max',
                            *profile.columns],
                'units': ['', '', '', 'K', 'm', 'Pa', *profile.units], 'rows': rows, **last,
                'warnings': list(self.warnings)}


# ---- curvature of a flat face ----
class BowProfile:
    """Least-squares parabola through the displacement w along `axis` of the nodes (n,) of a flat face normal to it.
    Curvature > 0: along +axis the edges stand higher than the middle. bow = height of the middle above the edges of
    the span (< 0 for a curvature > 0). fit_share: the central part of the face the fit uses; span [m]: the width or
    diameter the bow refers to (None: that of the face)."""

    def __init__(self, name, nodes, points, axis, fit_share=1.0, span=None, axisymmetric=False):
        self.name, self.axis, self.span = name, int(axis), None if span is None else float(span)
        self.axisymmetric = bool(axisymmetric)
        points = np.asarray(points, dtype=np.float64)
        plane = np.delete(points, self.axis, axis=1)
        self.nodes = np.asarray(nodes, dtype=np.int64)
        low, high = plane.min(axis=0), plane.max(axis=0)
        middle = 0.5 * (low + high)
        self._planar = points.shape[1] == 2
        if self.axisymmetric:   # rings: even in r about the axis
            self._half = float(high[0])
            inside = plane[:, 0] <= fit_share * self._half
            self._extent = 2.0 * self._half
        else:
            self._half = 0.5 * float((high - low).max())
            inside = np.all(np.abs(plane - middle) <= 0.5 * fit_share * (high - low) + 1e-12 * self._half, axis=1)
            self._extent = 2.0 * self._half
        self._fit = np.flatnonzero(inside)
        needed = (2 if self.axisymmetric else 3) if self._planar else 6
        if self._fit.size < needed:
            raise ValueError(f"process_history '{name}': the fitted part of the face has {self._fit.size} mesh nodes, "
                             f'the fit needs {needed} or more (refine the mesh or raise fit_share)')
        if self._planar:
            position = plane[self._fit, 0] if self.axisymmetric else plane[self._fit, 0] - middle[0]
            self._weighted = self._line_fit(position / self._half)
            self.columns, self.units = ('curvature', 'radius', 'bow', 'fit_residual'), ('1/m', 'm', 'm', 'm')
        else:
            self._plane, self._extents = plane[self._fit], high - low
            letters = 'xyz'.replace('xyz'[self.axis], '')
            self.columns = (*(f'curvature_{a}{a}' for a in letters), f'curvature_{letters}', 'radius', 'bow',
                            'fit_residual')
            self.units = ('1/m', '1/m', '1/m', 'm', 'm', 'm')

    def _line_fit(self, position) -> tuple:
        """(columns of the parabola, square roots of the length weights) at scaled positions."""
        order = np.argsort(position)
        gaps = np.diff(position[order])
        weights = np.empty(position.size)
        weights[order] = 0.5 * (np.concatenate([gaps, [0.0]]) + np.concatenate([[0.0], gaps]))
        columns = [np.ones_like(position), 0.5 * position ** 2]
        if not self.axisymmetric:
            columns.insert(1, position)
        return np.stack(columns, axis=1), np.sqrt(weights / weights.sum())

    def bow(self, nodal, active) -> tuple:
        """The values of `columns` for the nodal displacement of a step; nan while part of the face is absent."""
        if not active[self.nodes].all():
            return (math.nan,) * len(self.columns)
        height = nodal[self.nodes[self._fit], self.axis]
        if not self._planar:
            fit = curvature_fit(self._plane, height)
            first, second = fit['curvature_xx'], fit['curvature_yy']
            mean = 0.5 * (first + second)
            if self.span is not None:
                bow = -mean * self.span ** 2 / 8.0
            else:   # the middle of the whole face above its corners
                bow = -(first * self._extents[0] ** 2 + second * self._extents[1] ** 2) / 8.0
            return (first, second, fit['curvature_xy'], _radius(mean), float(bow), fit['residual'])
        columns, roots = self._weighted
        level = float(height.mean())
        solution = np.linalg.lstsq(columns * roots[:, None], (height - level) * roots, rcond=None)[0]
        curvature = float(solution[-1]) / self._half ** 2
        misfit = (columns @ solution - (height - level)) * roots
        span = self._extent if self.span is None else self.span
        return (curvature, _radius(curvature), -curvature * span ** 2 / 8.0, float(np.sqrt(np.sum(misfit ** 2))))


def _radius(curvature) -> float:
    return 1.0 / curvature if curvature else math.nan


def flat_face(points, axis, top) -> np.ndarray:
    """Indices of the points (n, d) lying highest (top) or lowest along `axis`; ValueError unless they span a face."""
    coordinate = points[:, axis]
    level = coordinate.max() if top else coordinate.min()
    size = float(np.ptp(points, axis=0).max())
    found = np.flatnonzero(np.abs(coordinate - level) <= _FLAT_TOLERANCE * size)
    if not found.size or not np.all(np.ptp(np.delete(points[found], axis, axis=1), axis=0) > 0.0):
        raise ValueError(f"the selection has no flat {'upper' if top else 'lower'} face normal to {'xyz'[axis]}")
    return found
