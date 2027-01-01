"""Nonlinear 3D solid on tetrahedron meshes (type nonlinear_solid_3d, definition_nonlinear_solid3d.py): the 2D
nonlinear_solid.NonlinearSolidPhysics (its Newton, step halving, augmented-Lagrangian rounds, quasi-static / Newmark /
generalised-alpha marching and commit) on vector Lagrange P1 / P2 tetrahedra with the full F (constitutive.py, 9 rows):
linear elastic, neo-Hookean, Mooney-Rivlin, J2 plasticity, Norton / Garofalo creep, every other law of
constitutive.LAWS alike, a law per element group with thermal strain (material_points.py); contact of mesh faces with
rigid obstacles (contact3d.py) and between bodies (contact_pair3d.py), with Coulomb friction; total-Lagrangian kernels in
fem.finite_strain3d on one fixed block pattern. Holds, free set, rigid-motion check, tangent factors and reactions by
system_fem3d.ElasticFEMSystem3D on the full-mesh map (state, outputs and probes on that map; dofs of no solid element
are neither free nor loaded). Host numpy."""
# Differences from 2D beyond the dimension: loads are consistent face / body vectors of fem.elasticity3d on the faces /
# elements beside the solid; a singular or failed tangent factorisation (ArithmeticError / RuntimeError of the
# factor) becomes a Newton failure (step cut) by _SingularTangent, not an abort; the free-dof solve of a zero right-hand
# side is 0 without a factorisation (the initial acceleration of a solid at rest). Factor reuse: linear_elastic
# everywhere, constant C, without contact, thermal strain and dead pressure included (loads), has a Jacobian fixed by
# the increment
# length alone (dt dynamic; the load ramp stationary / quasi-static), so the system solves on its held factor (one back
# substitution)
# while the key (static or dt within REUSE_RTOL) equals the one of its last factorisation and the factor is still held
# (_tangent_held: any K_ff solve, mass solve or release clears it). No mean dilatation / F-bar: P1 locks for J2, creep
# and nearly incompressible hyperelastic models (definition warnings); P2 is the default. Contact pairs join dofs of
# different bodies: the pattern is then built from every group, and again where their candidates changed (2D: the same).
import math

import numpy as np

from ...core.backend import to_host
from ...core.constants import TETRAHEDRON_MESH
from ...core.monitors import FieldProbe
from ...core.renderer import FieldInfo
from ...fem.dofs3d import lagrange_dofs_3d
from ...fem.elasticity3d import COMPONENTS, assemble_body_load_3d, assemble_face_traction_3d
from ...fem.finite_strain3d import FiniteStrainAssembler3D
from ...fem.outline_fields import beside_walls
from ...fem.renderer3d import LagrangeSampleRenderer
from ...fem.sampling3d import evaluate_lagrange_3d
from . import constitutive
from .anisotropic_elasticity import solid_elasticity_3d
from .contact import CONTACT_TOLERANCE
from .contact3d import CONTACT_TABLE_COLUMNS_3D, RigidPlaneContact3D
from .contact_pair3d import MortarContactPair3D
from .fatigue import FATIGUE_FIELDS, fatigue_field, record_fatigue
from .materials import STIFFNESS_TENSOR_ARRAYS_3D
from .nonlinear_solid import NonlinearSolidPhysics, _constant, _NotConverged
from .plate_shell_dynamics import validated_check
from .reaction_history import record_reactions
from .safety import SAFETY_FIELDS, checked_fields, point_stress_samples, require_solution
from .stress_measures import PRINCIPAL_DIRECTIONS, STRESS_COMPONENTS_3D, STRESS_MEASURES_3D, measure_field_infos
from .system_fem3d import ElasticFEMSystem3D

REUSE_RTOL = 1e-9   # relative dt match of the linear-elastic factor reuse (t + dt - t rounds differently per step)

# parities: the even mirror of the displacement (core.mirror); shear ij as the axial component of the third axis
FIELD_INFOS_3D = {info.name: info for info in (
    FieldInfo('u_abs', 'Displacement magnitude', unit='m', primary=True),
    FieldInfo('u_x', 'Displacement x', unit='m', signed=True, cmap='RdBu_r', parity='polar_x'),
    FieldInfo('u_y', 'Displacement y', unit='m', signed=True, cmap='RdBu_r', parity='polar_y'),
    FieldInfo('u_z', 'Displacement z', unit='m', signed=True, cmap='RdBu_r', parity='polar_z'),
    FieldInfo('v_x', 'Velocity x', unit='m/s', signed=True, cmap='RdBu_r', parity='polar_x'),
    FieldInfo('v_y', 'Velocity y', unit='m/s', signed=True, cmap='RdBu_r', parity='polar_y'),
    FieldInfo('v_z', 'Velocity z', unit='m/s', signed=True, cmap='RdBu_r', parity='polar_z'),
    FieldInfo('stress_xx', 'Cauchy stress xx', unit='Pa', signed=True, cmap='RdBu_r', parity='even'),
    FieldInfo('stress_yy', 'Cauchy stress yy', unit='Pa', signed=True, cmap='RdBu_r', parity='even'),
    FieldInfo('stress_zz', 'Cauchy stress zz', unit='Pa', signed=True, cmap='RdBu_r', parity='even'),
    FieldInfo('stress_yz', 'Cauchy stress yz', unit='Pa', signed=True, cmap='RdBu_r', parity='axial_x'),
    FieldInfo('stress_xz', 'Cauchy stress xz', unit='Pa', signed=True, cmap='RdBu_r', parity='axial_y'),
    FieldInfo('stress_xy', 'Cauchy stress xy', unit='Pa', signed=True, cmap='RdBu_r', parity='axial_z'),
    FieldInfo('von_mises', 'von Mises stress', unit='Pa', cmap='inferno'),
    FieldInfo('pressure', 'Pressure', unit='Pa', signed=True, cmap='RdBu_r', parity='even'),
    *measure_field_infos(3, pressure=False).values(),   # derived from the stress_* outputs at every read
    FieldInfo('strain_xx', 'Strain xx', unit='1', signed=True, cmap='RdBu_r', parity='even'),
    FieldInfo('strain_yy', 'Strain yy', unit='1', signed=True, cmap='RdBu_r', parity='even'),
    FieldInfo('strain_zz', 'Strain zz', unit='1', signed=True, cmap='RdBu_r', parity='even'),
    FieldInfo('strain_yz', 'Strain yz', unit='1', signed=True, cmap='RdBu_r', parity='axial_x'),
    FieldInfo('strain_xz', 'Strain xz', unit='1', signed=True, cmap='RdBu_r', parity='axial_y'),
    FieldInfo('strain_xy', 'Strain xy', unit='1', signed=True, cmap='RdBu_r', parity='axial_z'),
    FieldInfo('equivalent_plastic_strain', 'Equivalent plastic strain', unit='1', cmap='inferno'),
    FieldInfo('equivalent_creep_strain', 'Equivalent creep strain', unit='1', cmap='inferno'),
    FieldInfo('equivalent_inelastic_strain', 'Equivalent inelastic strain', unit='1', cmap='inferno'),
    FieldInfo('inelastic_work_density', 'Inelastic work density', unit='J/m^3', cmap='inferno'),
    FieldInfo('degree_of_cure', 'Degree of cure', unit='1'),
    FieldInfo('temperature_rise', 'Temperature change', unit='K', signed=True, cmap='RdBu_r', parity='even'),
)}
NODAL_OUTPUTS_3D = ('u_abs', 'u_x', 'u_y', 'u_z', 'v_x', 'v_y', 'v_z')
ELEMENT_OUTPUTS_3D = tuple(name for name in FIELD_INFOS_3D if name not in NODAL_OUTPUTS_3D + PRINCIPAL_DIRECTIONS)
_PAIRS_3D = {'xx': (0, 0), 'yy': (1, 1), 'zz': (2, 2), 'yz': (1, 2), 'xz': (0, 2), 'xy': (0, 1)}
_AXES = ('x', 'y', 'z')


class _SingularTangent(RuntimeError):
    """The factorisation or solve of a Newton tangent failed (a singular or indefinite tangent: the caller cuts the
    increment)."""


class _NonlinearSystem3D(ElasticFEMSystem3D):
    """ElasticFEMSystem3D whose tangent solves turn a factor failure into _SingularTangent, return 0 for a zero
    right-hand side and solve on the held factor while `reuse_key` matches the key of its last factorisation (module
    header)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reuse_key = None     # set by the owner around a Newton solve: None (no reuse) or the Jacobian's dt
        self._factor_key = None   # reuse_key of the last tangent factorisation (None: not reusable)
        self.n_reused_solves = 0

    def reusable(self) -> bool:
        """The held factor is the Jacobian of reuse_key."""
        key, held = self.reuse_key, self._factor_key
        return (key is not None and held is not None and math.isclose(key, held, rel_tol=REUSE_RTOL, abs_tol=0.0)
                and self._tangent_held and self._solution is not None)

    def solve_tangent_reduced(self, reduced, rhs) -> np.ndarray:
        rhs = np.asarray(rhs, dtype=np.float64)
        if not np.any(rhs):
            return np.zeros(rhs.size)
        if self.reusable():
            self.n_reused_solves += 1
            return self.solve_last_tangent(rhs)
        self._require_assembled()
        self._factor_key = None
        try:
            solution = super().solve_tangent_reduced(reduced, rhs)
        except (ArithmeticError, RuntimeError) as exc:
            raise _SingularTangent(f'tangent factorisation failed: {exc}') from None
        self._factor_key = self.reuse_key
        return solution


class NonlinearSolid3DPhysics(NonlinearSolidPhysics):
    """See the module docstring. Features: hold_faces (prescribed u_x / u_y / u_z as callables of t, None = free),
    add_traction (nominal, per reference area, fixed direction, on mesh faces), add_pressure_load (normal to the
    deformed faces), add_body_force (per reference volume), add_contact (RigidPlaneContact3D on mesh faces),
    add_contact_pair (MortarContactPair3D), add_probe_at and the 2D
    add_material_model, add_temperature_change, add_average; reaction(region) of a SupportRegion [N].
    material_parameters, temperature_factors, reference_temperature: as in 2D."""

    tensor_arrays = STIFFNESS_TENSOR_ARRAYS_3D
    element_outputs = ELEMENT_OUTPUTS_3D
    nodal_outputs = NODAL_OUTPUTS_3D
    field_infos = FIELD_INFOS_3D

    def __init__(self, domain, material_model='linear_elastic', material_parameters=None, discretization='quadratic',
                 stepping=False, time_integration='quasi_static', time_step=1e-3, rho_infinity=0.8, rayleigh_alpha=0.0,
                 rayleigh_beta=0.0, load_steps=1, tolerance=1e-8, max_iterations=25, max_cuts=6,
                 contact_iterations=20, contact_tolerance=CONTACT_TOLERANCE, linear_solver=None,
                 reference_temperature=293.15, temperature_factors=None, load_path_scales='loads',
                 initial_state='initial_values'):
        super().__init__(domain, material_model=material_model, material_parameters=material_parameters,
                         geometry='planar', discretization=discretization, stepping=stepping,
                         time_integration=time_integration, time_step=time_step, rho_infinity=rho_infinity,
                         rayleigh_alpha=rayleigh_alpha, rayleigh_beta=rayleigh_beta, load_steps=load_steps,
                         tolerance=tolerance, max_iterations=max_iterations, max_cuts=max_cuts,
                         contact_iterations=contact_iterations, contact_tolerance=contact_tolerance,
                         linear_solver=linear_solver, reference_temperature=reference_temperature,
                         temperature_factors=temperature_factors, load_path_scales=load_path_scales,
                         initial_state=initial_state)

    def _label(self):
        return f"nonlinear solid 3D '{self.name}'"

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        """Register the material arrays and allocate the system (clears holds, loads, contacts and probes); assembly is
        deferred to finalize."""
        if domain.grid_kind != TETRAHEDRON_MESH:
            raise ValueError(f'{self._label()}: needs a tetrahedron mesh, got {domain.grid_kind}')
        if domain.mesh.curved:
            raise ValueError(f'{self._label()}: curved (P2 geometry) tetrahedra are not supported; mesh with '
                             'geometry_order 1')
        self.domain = domain
        domain.materials.add_properties(self.material_schema)
        self.system = _NonlinearSystem3D(domain.mesh, self.order, self._label, self.linear_solver,
                                         backend=domain.backend.name)
        self._window = np.asarray(to_host(domain.window_elements()), dtype=bool)
        self._holds = []          # (dof mask (n_dofs, 3), (u_x(t), u_y(t), u_z(t)) or None each)
        self._tractions = []      # (mesh faces, (t_x(t), t_y(t), t_z(t))) [Pa]
        self._body_forces = []    # (host bool element mask, (f_x(t), f_y(t), f_z(t))) [N/m^3]
        self.contacts = []
        self.probes = []          # (FieldProbe, element, reference coordinates (3,))
        self._prepare_materials(domain.n_elements)
        self._assembler = None
        self._dirty = True
        self._solved = False
        self.time = 0.0
        self._outputs = None      # name -> host values of the shown state (lazy)
        self._element_map = None  # P0 DofMap3D (element outputs)
        self._step_length = None  # dt of the running dynamic increment (factor-reuse key)

    def renderer(self):
        return LagrangeSampleRenderer(self, self.name, {**FIELD_INFOS_3D, **checked_fields(self)}, self._time_label)

    def stress_samples(self):
        require_solution(self._solved, self._label())
        pairs = [_PAIRS_3D[name.rpartition('_')[2]] for name in STRESS_COMPONENTS_3D]
        return point_stress_samples(self.domain, self._cauchy, self._assembler.point_elements(), pairs)

    # --- features --------------------------------------------------------------

    def hold_faces(self, faces, u_x=None, u_y=None, u_z=None) -> np.ndarray:
        """Hold u_x / u_y / u_z [m] (callables of t or numbers; None = free) on every dof of mesh faces (later holds
        win); returns the held dof mask (n_dofs, 3)."""
        return self.hold_nodes(self.system.dofs_of_faces(faces), u_x, u_y, u_z)

    def hold_edges(self, edges, u_x=None, u_y=None):
        raise NotImplementedError(f'{self._label()}: holds act on mesh faces (hold_faces)')

    def add_node_probe(self, node, component='u_abs'):
        raise NotImplementedError(f'{self._label()}: probes sit at points (add_probe_at)')

    def add_traction(self, faces, t_x, t_y, t_z) -> None:
        """Nominal traction (t_x, t_y, t_z) [Pa] (callables of t or numbers) on mesh faces (per reference area, fixed
        direction: a dead load; faces beside no solid element carry nothing, ValueError when none is)."""
        self._tractions.append((np.unique(np.asarray(faces, dtype=np.int64)),
                                tuple(value if callable(value) else _constant(value) for value in (t_x, t_y, t_z))))
        self._dirty = True

    def add_body_force(self, mask, f_x, f_y, f_z) -> None:
        """Body force (f_x, f_y, f_z) [N/m^3 of reference volume] (callables of t or numbers) on the masked elements."""
        self._body_forces.append((np.asarray(to_host(mask), dtype=bool).reshape(-1),
                                  tuple(value if callable(value) else _constant(value) for value in (f_x, f_y, f_z))))
        self._dirty = True

    def add_contact(self, name, faces, point, normal, motion, penalty_factor, method, friction=0.0,
                    tangential_factor=1.0, shape='plane', radius=None, axis=None) -> RigidPlaneContact3D:
        """A rigid plane through `point` with outward normal `normal` (towards the solid), or a sphere, socket, cylinder
        or bore of radius [m] about `point` (cylinder / bore: along `axis`), moved by motion(t) -> (dx, dy, dz) [m],
        against the solid's mesh faces, Coulomb friction coefficient `friction` (contact3d.RigidPlaneContact3D)."""
        contact = RigidPlaneContact3D(name, faces, point, normal, motion, penalty_factor, method, friction=friction,
                                      tangential_factor=tangential_factor, shape=shape, radius=radius, axis=axis)
        self.contacts.append(contact)
        self._dirty = True
        return contact

    def add_contact_pair(self, name, slave_faces, master_faces, penalty_factor, method, friction=0.0,
                         tangential_factor=1.0, search_distance=None, contact_offset=0.0) -> MortarContactPair3D:
        """Mortar contact of the solid's slave mesh faces against its master mesh faces (two bodies of this physics,
        apart by a void clearance; contact_offset [m]: the gap at which they touch; contact_pair3d)."""
        contact = MortarContactPair3D(name, slave_faces, master_faces, penalty_factor, method, friction=friction,
                                      tangential_factor=tangential_factor, search_distance=search_distance,
                                      contact_offset=contact_offset)
        self.contacts.append(contact)
        self._dirty = True
        return contact

    def add_probe_at(self, point, component='u_abs') -> FieldProbe:
        """Record an output at (x, y, z) [m] (nodal fields interpolated, element fields of the containing element) at
        every probe sample."""
        if component not in FIELD_INFOS_3D:
            raise ValueError(f"probe component {component!r} is not one of {', '.join(FIELD_INFOS_3D)}")
        elements, reference = self.domain.locate(np.asarray(point, dtype=np.float64).reshape(1, 3))
        if elements[0] < 0:
            raise ValueError(f'{self._label()}: probe at {tuple(float(value) for value in point)} m lies outside the '
                             'mesh')
        probe = FieldProbe(int(elements[0]), 0, component)
        self.probes.append((probe, int(elements[0]), np.array(reference[0], dtype=np.float64)))
        return probe

    @property
    def force_unit(self) -> str:
        return 'N'

    def contact_table(self, contact) -> dict:
        """Result table of a rigid_contact / contact_pair feature (contact3d.CONTACT_TABLE_COLUMNS_3D)."""
        row = contact.table_row()
        return {'kind': 'table', 'columns': list(CONTACT_TABLE_COLUMNS_3D),
                'units': ['', 'N', 'N', 'N', 'N', 'm', 'Pa', 'm^2', 'N', 'm^2'], 'rows': [row],
                **dict(zip(CONTACT_TABLE_COLUMNS_3D[1:], row[1:]))}

    # --- assembly ----------------------------------------------------------------

    def _assemble(self):
        """Solid elements (E or c11 > 0 in the window), the system's holds / free set / rigid-motion check (K
        deferred: never read), the contact points, the finite-strain assembler with the contacts' blocks on its
        pattern, per-point material constants, the reference state, load vectors and (dynamics) mass and damping."""
        if self._solved:
            raise ValueError(f'{self._label()}: a re-assembly after a solve would drop the deformation history')
        materials = self.domain.materials
        self._elasticity, stiffness = solid_elasticity_3d(materials, self._window, self._label,
                                                          validated_check(self.domain))
        solid = self._elasticity.solid
        system = self.system
        system.assemble(stiffness, solid, defer_operator=True)
        system._factor_key = None
        full = system.full
        self._solid, self._youngs_max = solid, self._elasticity.largest_modulus()
        self._bind_contacts()
        assembler = FiniteStrainAssembler3D(full, solid, free=system.free,
                                            extra_groups=self._contact_groups(),
                                            coupling_groups=system.interface_split is not None or self._has_pairs)
        self._assembler = assembler
        self._assign_materials()
        self._check_pressure_loads()
        system.linear_solver.positive_definite = not (self._maybe_indefinite()   # a softening interface: LDL^T
                                                      or any(getattr(contact, 'curved', False)
                                                             for contact in self.contacts))
        self._bind_coupled_traction(assembler.n_vector)
        self._reference_state()
        self._place_initial_values()
        self._elastic_stiffness()
        self._loads = []   # (unit load vector, its factor t -> float): _external
        units = np.eye(COMPONENTS)
        for faces, values in self._tractions:
            kept = self._faces_beside_solid(faces)
            if not kept.size:
                raise ValueError(f'{self._label()}: a traction acts on faces that bound no solid element')
            self._loads += [(assemble_face_traction_3d(full, kept, tuple(unit)), value)
                            for unit, value in zip(units, values)]
        for mask, values in self._body_forces:
            members = mask & solid
            if members.any():
                self._loads += [(assemble_body_load_3d(full, tuple(unit), elements=members), value)
                                for unit, value in zip(units, values)]
        self._mass = self._damping = self._density = None
        if self.dynamic:
            rho = np.asarray(to_host(materials.rho), dtype=np.float64)
            if np.any(rho[solid] <= 0.0):
                raise ValueError(f'{self._label()}: dynamics ({self.time_integration}) needs rho > 0 on every solid '
                                 'element')
            self._density = np.where(solid, rho, 0.0)
            self._dynamic_matrices()   # the 2D one: mass and Rayleigh damping on the assembler's pattern
        self._turning_loss = self._new_turning_loss()
        self._internal0 = self._contact0 = self._external0 = None
        self._dirty = False

    def _faces_beside_solid(self, faces) -> np.ndarray:
        sides, solid = self.domain.mesh.face_elements[faces].astype(np.int64), self._solid
        return faces[solid[sides[:, 0]] | ((sides[:, 1] >= 0) & solid[np.maximum(sides[:, 1], 0)])]

    def _traction_vector(self, faces, values) -> np.ndarray:
        return assemble_face_traction_3d(self.system.full, self._faces_beside_solid(faces), values)

    def _solid_dofs(self):
        return self.system.full

    _display_dofs = _solid_dofs

    def _bind_contacts(self) -> None:
        for contact in self.contacts:
            contact.bind(self.system.full, self._solid, self._youngs_max)
        self._refuse_split_contacts()

    @property
    def _has_pairs(self) -> bool:
        return any(isinstance(contact, MortarContactPair3D) for contact in self.contacts)

    def _contacts_rebound(self) -> None:
        """The faces of rigid planes and interface layers do not change: the pattern and its matrices stay without a
        contact pair."""
        if self._has_pairs:
            super()._contacts_rebound()

    # --- solves --------------------------------------------------------------------

    def _dynamic_increment(self, start, end):
        self._step_length = end - start
        try:
            super()._dynamic_increment(start, end)
        finally:
            self._step_length = None

    def _newton(self, displacement, t, external, material, dynamic, motion_scale):
        """NonlinearSolidPhysics._newton with the factor-reuse key set (module header) and a failed tangent
        factorisation as _NotConverged."""
        system = self.system
        # a thermal strain and a pressure on the undeformed surface (follows False) are loads, not stiffnesses
        constant = self._elastic is not None and not any(getattr(contact, 'follows', True) for contact in self.contacts)
        system.reuse_key = None if not constant else (0.0 if dynamic is None else self._step_length)
        try:
            return super()._newton(displacement, t, external, material, dynamic, motion_scale)
        except _SingularTangent as exc:
            raise _NotConverged(str(exc)) from None
        finally:
            system.reuse_key = None

    def work_counters(self) -> dict:
        counters = super().work_counters()
        counters['reused_factor_solves'] = self.system.n_reused_solves
        return counters

    # --- outputs -------------------------------------------------------------------

    def _ensure_outputs(self) -> dict:
        """{output name: host values}: nodal ones on the full-mesh dof map, element ones per mesh element (0 off the
        solid)."""
        if self._outputs is not None:
            return self._outputs
        assembler = self._assembler
        outputs = {}
        for prefix, vector in (('u', self._u), ('v', self._v)):
            nodal = vector.reshape(-1, COMPONENTS)
            for component, axis in enumerate(_AXES):
                outputs[f'{prefix}_{axis}'] = nodal[:, component]
        outputs['u_abs'] = np.sqrt(np.einsum('nc,nc->n', self._u.reshape(-1, COMPONENTS),
                                             self._u.reshape(-1, COMPONENTS)))
        stress = assembler.element_means(self._cauchy)
        strain = assembler.element_means(self._points.strains(self._deformation))
        for suffix, (i, j) in _PAIRS_3D.items():
            outputs[f'stress_{suffix}'] = stress[:, i, j]
            outputs[f'strain_{suffix}'] = strain[:, i, j]
        outputs['von_mises'] = assembler.element_means(constitutive.von_mises(self._cauchy))
        outputs['pressure'] = -np.trace(stress, axis1=1, axis2=2) / 3.0
        self._add_material_outputs(outputs)
        self._outputs = outputs
        return outputs

    def lagrange_field(self, component) -> tuple:
        """(DofMap3D, host values): nodal outputs on the full-mesh P1 / P2 map, element outputs on the P0 map."""
        if component not in FIELD_INFOS_3D and component not in checked_fields(self):
            raise ValueError(f"{self._label()} has no field '{component}'")
        if self._assembler is None:
            raise RuntimeError(f'{self._label()}: not assembled yet')
        if component in FATIGUE_FIELDS:   # of the whole run, never kept with the shown state
            values = fatigue_field(self, component)
        else:
            values = (self._derived_output(component, 3) if component in STRESS_MEASURES_3D + SAFETY_FIELDS
                      else self._ensure_outputs()[component])
        if component in NODAL_OUTPUTS_3D:
            return self.system.full, values
        return self._p0_dofs(), values

    fem_field = lagrange_field

    def _p0_dofs(self):
        if self._element_map is None:
            self._element_map = lagrange_dofs_3d(self.domain.mesh, 0)
        return self._element_map

    def _record_probes(self, t, replace_same_time):
        if self._solved:
            record_fatigue(self, t)
            record_reactions(self, t)
        if self._averages and self._assembler is not None:
            self._record_averages(t, replace_same_time)
        for probe, value in self._sampled_probes():
            probe.record_value(np.float32(value), t, replace_same_time)

    def _sampled_probes(self) -> list:
        if not self.probes or self._assembler is None:
            return []
        sampled = []
        for number, (probe, element, reference) in enumerate(self.probes):
            dofs, values = self.lagrange_field(probe.field_component)
            value = None
            if dofs.order == 0:   # on an outline between bodies: one of its sides
                value = self.probe_side_value(probe.field_component, number, element, reference,
                                              lambda elements: values[elements].mean())
            if value is None:
                located, void = (np.array([element]), reference[None, :]), self.outline_void(probe.field_component)
                if void is not None:
                    located = beside_walls(self.domain.mesh, *located, void)
                value = evaluate_lagrange_3d(dofs, values, *located, gradients=False)[0][0]
            sampled.append((probe, value))
        return sampled
