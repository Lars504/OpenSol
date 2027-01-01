"""Surface terms on the solids: SurfaceTermSolid holds what the linear and the nonlinear element-mesh solids share (the
interface split, adding springs and layers, their result tables); LinearSurfaceTerms the linear solids' part (thermal
opening load, damping in the frequency response and the dynamic steps, complex reactions), NonlinearSurfaceTerms the
nonlinear solids' part (the terms run as contacts, cohesive interfaces, damping, the refusal of contact on doubled
nodes). The terms themselves: interface_terms.py, cohesive.py. Host numpy."""
import numpy as np

from ...core.backend import to_host
from ...core.harmonic_probe import HarmonicProbeRecord
from ...core.model_check import model_check_of
from ...core.solver_base import ResultNotSolved
from .crack_fronts import FINE_SHARE
from .fracture import OVERLAP_LIMIT
from .cohesive import HISTORY_COLUMNS, ZONE_ELEMENTS, CohesiveInterface
from .interface_terms import AXES, InterfaceLayer, SpringSupport

_STIFFNESS_ARRAYS = ('youngs_modulus', 'c11', 'shear_modulus')
_UNITS = {'u_max': 'm', 'opening_min': 'm', 'opening_max': 'm', 'slip_max': 'm', 'traction_n_max': 'Pa',
          'traction_t_max': 'Pa', 'time': 's', 'load_factor': '1'}
_ENERGIES = ('energy', 'dissipated_energy')
_FORCES = ('force_n',)
_PLAIN_AREAS = ('interface_area', 'crack_area', 'damaged_area')   # never ring areas


def stiff_elements(domain, names=_STIFFNESS_ARRAYS) -> np.ndarray:
    """Host bool (n_elements,): window elements with a stiffness (any of `names` > 0)."""
    materials = domain.materials
    stiff = np.zeros(domain.n_elements, dtype=bool)
    for name in set(names) & set(materials.property_names()):
        with np.errstate(invalid='ignore'):   # an unset c11 is NaN
            stiff |= np.asarray(to_host(getattr(materials, name))).reshape(-1) > 0.0
    return stiff & np.asarray(to_host(domain.window_elements()), dtype=bool)


class SurfaceTermSolid:
    """See the module docstring; the solver gives system, domain and _label()."""

    _stiffness_arrays = _STIFFNESS_ARRAYS

    def split_interfaces(self, facets) -> None:
        """Double the displacement along interior mesh facets (2D edges, 3D faces) between two solid elements, before
        any support, probe or load: every interface layer of the solid in one call (the factories do it)."""
        self._refuse_surface_terms('interface layers')
        self.system.split_interfaces(facets, stiff_elements(self.domain, self._stiffness_arrays))
        self._interfaces_split()

    def doubled_nodes(self, nodes) -> np.ndarray:
        """Bool per mesh node: an interface or crack gives it several displacements (False where one ends inside the
        solid)."""
        split = getattr(self.system, 'interface_split', None)
        return np.isin(nodes, () if split is None else split.origin)

    def _interfaces_split(self) -> None:
        """Hook: arrays sized by the full-mesh dofs follow the split."""

    def _refuse_surface_terms(self, what) -> None:
        """Hook: ValueError where the formulation cannot carry springs or interface layers."""

    def add_spring_support(self, name, facets, stiffness, damping=None) -> SpringSupport:
        """Springs per area to ground on the solid's surface facets (interface_terms.SpringSupport)."""
        return self._add_surface_term(SpringSupport(name, facets, stiffness, damping))

    def add_interface_layer(self, name, facets, elements, stiffness, opening=0.0, debonded=None,
                            critical=None) -> InterfaceLayer:
        """Elastic layer on split facets (interface_terms.InterfaceLayer; `elements`: the side-0 element per facet)."""
        return self._add_surface_term(InterfaceLayer(name, facets, elements, stiffness, opening=opening,
                                                     thermal=self._layer_temperature, debonded=debonded,
                                                     critical=critical))

    def _layer_temperature(self, t):
        return None

    def _add_surface_term(self, term):
        self._refuse_surface_terms(f"{term.kind} '{term.name}'")
        system = self.system
        if isinstance(term, InterfaceLayer):
            split = system.interface_split
            if split is None or not np.all(np.isin(term.requested, split.facets)):
                raise ValueError(f"{self._label()}: {term.kind} '{term.name}': its facets are not split "
                                 '(split_interfaces first)')
        for other in system.surface_terms:
            if other.name == term.name:
                raise ValueError(f"{self._label()}: two surface terms are named '{term.name}'")
            if (isinstance(term, InterfaceLayer) and isinstance(other, InterfaceLayer)
                    and np.intersect1d(term.requested, other.requested).size):
                raise ValueError(f"{self._label()}: '{term.name}' and '{other.name}' share interface facets (one layer "
                                 'per facet)')
        system.surface_terms.append(term)
        system.operator_dirty = True
        return term

    # ---- results ----
    @property
    def _surface_force_unit(self) -> str:
        return getattr(self, 'force_unit', 'N')   # the linear 3D solid has no such property: always N

    def _depth(self) -> float:
        """Planar depth of the reported forces (1 per m)."""
        return 1.0

    def _column_unit(self, column) -> str:
        volumetric = self.system.mesh.points.shape[1] == 3
        ring = getattr(self.system, 'axisymmetric', False)
        if column in _PLAIN_AREAS:
            return 'm^2' if volumetric else 'm'
        if column == 'area':
            return 'm^2' if volumetric or ring or self._surface_force_unit == 'N' else 'm'
        if column in _FORCES:
            return self._surface_force_unit
        if column in _ENERGIES:
            return 'J' if self._surface_force_unit == 'N' else 'J/m'
        return _UNITS[column]

    def _scaled(self, column, value) -> float:
        return value * self._depth() if column == 'area' or column in _ENERGIES + _FORCES else value

    def surface_table(self, term, report='summary') -> dict:
        """Result 'table' of a term: 'summary' one row [feature, F_x, F_y[, F_z], ...term.columns], 'points' one row per
        quadrature point of an interface, 'history' one per accepted increment of a cohesive interface,
        'crack_fronts' one per accepted increment (linear solids: solved time) and front of the initial crack; the
        summary values are extras of every report, with a crack also those of the front with the
        largest G now. F: force on the solid (interfaces: on side 0, the selected object)."""
        displacement, velocity, temperature_change = self._surface_state()
        if isinstance(term, SpringSupport):
            found = term.result(displacement, velocity)
        else:
            found = term.result(displacement, temperature_change)
        names = [f'F_{axis}' for axis in AXES[:len(found['force'])]]
        values = [self._scaled(column, value) for column, value in zip(term.columns, found['values'])]
        forces = [float(value) * self._depth() for value in found['force']]
        extras = {**dict(zip(names, forces)), **dict(zip(term.columns, values))}
        if isinstance(term, InterfaceLayer) and term.fronts is not None:
            extras.update(self._front_extras(term))
            self._warn_overlap(term, displacement)
        if report == 'crack_fronts':
            return self._fronts_table(term, extras)
        if report == 'points':
            return self._points_table(term, displacement, temperature_change, extras)
        if report == 'history':
            rows = [[self._scaled(column, value) for column, value in zip(HISTORY_COLUMNS, row)]
                    for row in term.history]
            return {'kind': 'table', 'columns': list(HISTORY_COLUMNS),
                    'units': [self._column_unit(column) for column in HISTORY_COLUMNS], 'rows': rows, **extras}
        return {'kind': 'table', 'columns': ['feature', *names, *term.columns],
                'units': ['', *(self._surface_force_unit for _ in names), *map(self._column_unit, term.columns)],
                'rows': [[term.name, *forces, *values]], **extras}

    def _fronts_table(self, term, extras) -> dict:
        if term.fronts is None or not term.fronts.count:
            raise ValueError(f"{self._label()}: {term.kind} '{term.name}': no crack front on this mesh: initial_crack "
                             'must be > 0 at the middle of some interface edges or faces and not at the ones beside '
                             'them')
        self._check_front_mesh(term)
        columns, units = term.front_columns
        return {'kind': 'table', 'columns': columns, 'units': units, 'rows': [list(row) for row in term.front_history],
                **extras}

    def _check_front_mesh(self, term) -> None:
        """Warning where the facets at a front are too long to show the peak of the layer's stress (crack_fronts.py)."""
        materials = self.domain.materials
        stiffness = np.zeros(self.domain.n_elements)
        for name in set(self._stiffness_arrays[:2]) & set(materials.property_names()):
            with np.errstate(invalid='ignore'):   # an unset c11 is NaN
                stiffness = np.fmax(stiffness, np.asarray(to_host(getattr(materials, name))).reshape(-1))
        fronts = term.fronts
        needed = FINE_SHARE * stiffness[term.pairs[fronts.rows]].min(axis=1) / max(map(float, term.stiffness[1]))
        if isinstance(term, CohesiveInterface):   # a front that softens spreads over the longer cohesive zone
            needed = np.where(term.front_state['damage'] > 0.0, np.inf, needed)
        worst = int(np.argmax(fronts.sizes / needed))
        if fronts.sizes[worst] <= needed[worst]:
            return
        place = ', '.join(f'{float(value):.4g}' for value in fronts.points[worst])
        model_check_of(self.domain).warn(
            f"{self._label()}: {term.kind} '{term.name}': the mesh at the crack front ({place}) m has facets of "
            f'{fronts.sizes[worst]:.3g} m, too long for a layer this stiff',
            'the energy release rate comes out too small: about 10 % with facets 2.5 times as long as needed, half or '
            f'less beyond ten times. Refine around the front to {needed[worst]:.2g} m (a '
            'quarter of Young\'s modulus / layer stiffness), or lower the stiffness: a layer a little softer than '
            'real changes G far less than a coarse mesh', key=(self.name, term.name, 'front mesh'))

    @staticmethod
    def _front_extras(term) -> dict:
        """The values of the last state at the front with the largest G (front_x ..., G_I ..., G, G_to_critical)."""
        rows = term.front_history[-term.fronts.count:] if term.fronts.count else []
        if not rows:
            return {}
        names = term.front_columns[0]
        leading = max(rows, key=lambda row: row[names.index('G')])
        return {(f'front_{name}' if name in AXES else name): value for name, value in zip(names, leading)
                if name not in ('time', 'load_factor')}

    def _warn_overlap(self, term, displacement) -> None:
        """Linear solids: the faces of a crack do not press on each other."""
        if term.closes or isinstance(term, CohesiveInterface):
            return
        jump = term.jump(displacement)
        opening = np.einsum('kqa,kqa->kq', jump, term.rule.normals)[term.debonded]
        deepest = float(opening.min())
        if deepest < -OVERLAP_LIMIT * float(np.abs(jump).max()):
            model_check_of(self.domain).warn(
                f"{self._label()}: {term.kind} '{term.name}': the faces of the initial crack overlap by up to "
                f'{-deepest:.3g} m', 'this linear solid lets them pass through each other, so the energy release rate '
                'and the stresses near the closed part are wrong: use the nonlinear_solid type, where they press on '
                'each other', key=(self.name, term.name, 'overlap'))

    def _points_table(self, term, displacement, temperature_change, extras) -> dict:
        axes = AXES[:term.rule.dimension]
        columns = [*axes, 'opening', 'slip', 'traction_n', 'traction_t']
        units = [*('m' for _ in axes), 'm', 'm', 'Pa', 'Pa']
        if isinstance(term, CohesiveInterface):
            columns, units = columns + ['damage'], units + ['1']
        return {'kind': 'table', 'columns': columns, 'units': units,
                'rows': term.points(displacement, temperature_change), **extras}

    def _surface_state(self) -> tuple:
        """Hook: (displacement, velocity or None, dT per element or None) of the shown static or dynamic state."""
        raise NotImplementedError


class LinearSurfaceTerms(SurfaceTermSolid):
    """FEMSolidCommon's part: every hook returns at once without a term."""

    cracks = ()   # fracture.Crack of the crack features (triangles)

    def _interfaces_split(self) -> None:
        origin = self.system.interface_split.origin
        held_axial = getattr(self, '_held_axial', None)   # triangles: the guided modes' W holds
        if held_axial is not None:
            self._held_axial = np.concatenate([held_axial, held_axial[origin]])
        self._reset_dynamics()   # its initial-value arrays have the full-mesh size

    def _refuse_surface_terms(self, what) -> None:
        refused = [text for text, flag in (
            ('geometric_nonlinearity (use the nonlinear_solid types)', self.geometric_nonlinearity),
            ('formulation mixed', self.formulation == 'mixed'),
            ('piezoelectric', getattr(self, 'piezoelectric', False)),
            ('periodic axes', any(self.periodic)), ('an elastic PML', bool(self.pml_faces)),
            ('axial_wavenumber (guided modes)', getattr(self, 'guided', False)),
            ('azimuthal_order > 0', getattr(self, 'azimuthal_order', 0) > 0),
            ('an electrostatic_transducer', self.electrostatic_bias is not None)) if flag]
        if refused:
            raise ValueError(f"{self._label()}: {what}: not available with {', '.join(refused)}")

    def _refuse_newton_terms(self) -> None:
        """Newton tangents of the linear solids know no surface term (geometric nonlinearity, duffing coefficients, an
        electrostatic transducer) and no crack."""
        if self.system.surface_terms or self.cracks:
            raise ValueError(f'{self._label()}: springs, interface layers and cracks are not in the Newton tangent of '
                             'this solid (geometric_nonlinearity, duffing_coefficients, electrostatic_transducer): use '
                             'a nonlinear_solid type or remove them')

    def _depth(self) -> float:
        thickness = getattr(self, 'thickness', None)
        return 1.0 if thickness is None else thickness

    def _add_surface_term(self, term):
        term = super()._add_surface_term(term)
        names = tuple(f'F_{axis}' for axis in AXES[:self.system.mesh.points.shape[1]])
        self._harmonic_reactions[term.name] = HarmonicProbeRecord(names, unit=self._surface_force_unit,
                                                                  label=f'Force of {term.name}')
        self._loads_dirty = True
        return term

    def _add_opening_load(self, load) -> None:
        """load += the thermal opening of the interface layers at the solid's temperature change."""
        for term in self.system.surface_terms:
            if isinstance(term, InterfaceLayer) and term.opening:
                opening = term.thermal_load(self._temperature_change())
                if opening is not None:
                    load += opening

    def _spring_damping(self):
        """Host CSR viscous matrix of the damped springs, None without one."""
        matrices = [term.damping_matrix() for term in self.system.surface_terms if term.damping_blocks is not None]
        if not matrices:
            return None
        from ...fem.assembly import pattern_sum
        return pattern_sum(matrices) if len(matrices) > 1 else matrices[0]

    def _with_spring_damping(self, viscous):
        """The viscous matrix of the dynamic steps with the damped springs (None: none)."""
        damping = self._spring_damping()
        if damping is None:
            return viscous
        from ...fem.assembly import pattern_sum
        return damping if viscous is None else pattern_sum([viscous, damping])

    def _spring_frequency_terms(self) -> tuple:
        """The damped springs' j omega C in the frequency response."""
        damping = self._spring_damping()
        if damping is None:
            return ()
        from .frequency_response import FrequencyTerm
        return (FrequencyTerm(damping, lambda omega: 1j * omega, 'damping of the spring supports', power=(1j, 1)),)

    def _record_crack_fronts(self, t, replace_same_time) -> None:
        """The fronts of every cracked layer in the state just solved (beside the probes)."""
        for term in self.system.surface_terms:
            if isinstance(term, InterfaceLayer) and term.fronts is not None:
                term.record_fronts(t, replace_same_time, self.system.unknown, self._temperature_change())

    def _surface_rows(self) -> np.ndarray:
        """Displacement dofs the harmonic records of the terms read."""
        terms = self.system.surface_terms
        return np.concatenate([term.rows() for term in terms]) if terms else np.zeros(0, dtype=np.int64)

    def _record_surface_terms(self, frequency, displacement) -> None:
        """The complex force per term at a solved frequency [Hz] (a spring on the solid, a layer on its side 0)."""
        omega = 2.0 * np.pi * frequency
        for term in self.system.surface_terms:
            force = (term.force(displacement, 1j * omega * displacement) if isinstance(term, SpringSupport)
                     else term.force(displacement))
            self._harmonic_reactions[term.name].record(
                frequency, {f'F_{axis}': self._depth() * complex(value) for axis, value in zip(AXES, force)})

    def _surface_state(self) -> tuple:
        system = self.system
        if self._shows_mode or self._shows_harmonic:
            raise ResultNotSolved(f'{self._label()}: spring and interface results need a static or time-dependent '
                                  'solve (a vibration mode or a frequency response is shown)')
        if system.load is None:
            raise ResultNotSolved(f'{self._label()}: spring and interface results need a solve first')
        integrator = self._integrator
        return system.unknown, None if integrator is None else integrator.v, self._temperature_change()


class NonlinearSurfaceTerms(SurfaceTermSolid):
    """NonlinearSolidPhysics's part: a term joins `contacts` (its blocks and force go through the contact protocol) and
    the system's surface_terms (placement, rigid-motion check)."""

    _stiffness_arrays = ('youngs_modulus', 'c11')

    def _add_surface_term(self, term):
        term = super()._add_surface_term(term)
        self.contacts.append(term)
        self._dirty = True
        return term

    def _layer_temperature(self, t):
        return self._temperature.rise(t)

    def add_cohesive_interface(self, name, facets, elements, law, debonded=None, viscosity=0.0) -> CohesiveInterface:
        """Cohesive layer on split facets (cohesive.CohesiveInterface); viscosity [s] acts in a stepping solid only."""
        return self._add_surface_term(CohesiveInterface(name, facets, elements, law, debonded=debonded,
                                                        viscosity=viscosity if self.stepping else 0.0,
                                                        check=self._check_cohesive_zone))

    def _check_cohesive_zone(self, term) -> bool:
        """Warn once, and return True, when a facet that softens or is about to (in the increment just accepted) is too
        long for the cohesive zone of the softer neighbour at its mode ratio."""
        facets, mode = term.softening_facets()
        if not facets.size:
            return False
        zone = term.law.zone_length(self._elasticity.modulus[term.pairs[facets]].min(axis=1), mode)
        sizes = term.rule.sizes[facets]
        worst = int(np.argmax(sizes / zone))
        if sizes[worst] * ZONE_ELEMENTS <= zone[worst]:
            return False
        place = ', '.join(f'{float(value):.4g}' for value in term.rule.points[facets[worst]].mean(axis=0))
        when = f' at t = {term.time:.4g} s' if self.stepping else ''
        model_check_of(self.domain).warn(
            f"{self._label()}: cohesive interface '{term.name}': the bond softens or is about to at ({place}) m{when}, "
            f'where the mesh has facets of {sizes[worst]:.3g} m against a softening zone of about '
            f'E G_c / strength^2 = {zone[worst]:.3g} m',
            f'the zone needs {ZONE_ELEMENTS} or more facets, here of {zone[worst] / ZONE_ELEMENTS:.2g} m or less: a '
            'coarser mesh overestimates the peel force and fails in jumps. Refine the interface there and along the '
            'way the crack will take, or lower the strength at the same toughness (a longer zone, the same peel force)',
            key=(self.name, term.name, 'cohesive zone'))
        return True

    def _add_spring_damping(self, mass_data, damping_data):
        """Damping data of the dynamic steps with the damped springs (after the groups' order)."""
        index = 0
        for contact in self.contacts:
            blocks = getattr(contact, 'damping_blocks', None)
            if blocks is not None:
                damping_data = np.zeros_like(mass_data) if damping_data is None else damping_data
                self._assembler.add_blocks(damping_data, index, blocks)
            index += len(getattr(contact, 'groups', (None,)))   # a 3D rigid plane: one group
        return damping_data

    def _refuse_split_contacts(self) -> None:
        """ValueError for a contact whose own facets lie on a split interface, and for a self-contact that meets one
        (its chain of edges needs one node at each corner). A contact surface that an interface ends at is fine: every
        facet takes the nodes of its own body."""
        split = self.system.interface_split
        if split is None:
            return
        for contact in self.contacts:
            if contact in self.system.surface_terms:
                continue
            own = getattr(contact, 'single_surface', False)
            if not own and np.isin(getattr(contact, 'edges', ()), split.facets).any():   # 3D too; pairs take none
                raise ValueError(f"{self._label()}: contact '{contact.name}' covers a part of an interface layer, "
                                 'between two bodies, where nothing can touch. Select only the free surface: a face of '
                                 'the model, or the outline of an object that stays clear of the interface')
            if own and np.isin(self.system.dofs.entity_ids()[contact.slave_local], split.origin).any():
                raise ValueError(f"{self._label()}: self-contact '{contact.name}' meets an interface layer: its nodes "
                                 'there have two displacements. Select outlines that stay clear of the interface, or '
                                 'use a contact_pair between the two parts')

    def _surface_state(self) -> tuple:
        if not self._solved:
            raise ResultNotSolved(f'{self._label()}: spring and interface results need a solve first')
        return self._u, self._v if self.stepping and self.dynamic else None, self._rise
