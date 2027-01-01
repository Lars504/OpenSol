"""Diffusion of dissolved water in solids: MoisturePhysics (triangles, planar or axisymmetric) and MoisturePhysics3D
(tetrahedra) on the shared FEM diffusion systems.

Unknown: p [Pa], the pressure of water vapour in equilibrium with the dissolved water, C = S(T) p (Henry's law). p is
continuous from material to material; the concentration C jumps with the solubility S. Equation:

    d(S p) / dt = div(D S grad p),   water flux J = -D S grad p [kg/(m^2 s)].

Time step (implicit Euler, D and S at the temperature of the step end), row-sum lumped mass M on linear elements:

    M(S1) p1 / dt + K(D1 S1) p1 = M(S0) p0 / dt + boundary terms.

M(S0) p0 is the water of the last step, not S1 times the old p: a closed body keeps its water while S(T) changes, only p
moves. FEMDiffusionSystem adds M(S1) p0 itself, so `_advance` hands it the difference, held dofs included (their
reaction is then the inflow of water, storage counted). Lumped linear elements keep p between its bounds at a humidity
jump.
Materials without diffusivity or solubility are no part of the system: an impermeable wall, not a small D.

The equations are divided by one constant (`_scale`, the largest D S at the first temperature): D S ~ 1e-17 in SI units
would underflow a single-precision solve. Reactions and Robin coefficients convert with it.

Time steps: `step(t, dt)` cuts the runner's step at the ends of the climate steps and into steps_per_row parts per row
(ClimateSteps.intervals); records take one sample per part, couplings see the end of the runner's step."""
import math

import numpy as np

from ...core.backend import to_host, write_host_into
from ...core.constants import DTYPE
from ...core.fv_diffusion import BCSide, host_copies, write_host_copies
from ...core.model_check import model_check_of
from ...core.solver_base import SUB_STEPS
from ...fem.diffusion import FEMDiffusionPhysicsBase
from ...fem.diffusion3d import FEMDiffusionPhysicsBase3D
from ...fem.mesh3d import sliver_warnings
from ...fem.renderer import FEMFieldRenderer
from ...fem.renderer3d import LagrangeSampleRenderer
from .laws import MOISTURE_SCHEMA, diffusivity, saturation_pressure, solubility, temperature_problem
from .records import MoistureRecord
from .renderer import CONCENTRATION, FIELD_INFOS, HUMIDITY, TEMPERATURE, VAPOUR_PRESSURE

UNIFORM, STEPS, COUPLED = 'uniform', 'steps', 'coupled'
TEMPERATURE_SOURCES = (UNIFORM, STEPS, COUPLED)
TEMPERATURE_SLOT = 'temperature'
_ANCHOR_TEXT = 'surface open to a climate'
_REMEDY_TEXT = ('A steady state needs an ambient_humidity boundary on every separate piece of moisture-absorbing '
                'material; a closed body only has a time-dependent solution')
_STEP_MATCH = 1e-9        # relative difference below which two step lengths share the assembled operator
_SUPERSATURATION = 1e-3   # relative humidity above 1 by more than this is reported


class MoistureMixin:
    """The moisture physics over a FEMDiffusionPhysicsBase[3D]; a subclass gives element_nodes and the facet
    hooks (facet_elements, facet_trace, face_facets, _add_facet_condition, _set_facet_condition, _facet_condition,
    _held_facet_dofs)."""

    name = 'moisture'
    material_schema = MOISTURE_SCHEMA
    solves_every_step = True
    long_step = SUB_STEPS
    variable_time_step = True
    slot_names = (TEMPERATURE_SLOT,)
    _probe_field = VAPOUR_PRESSURE

    def _init_moisture(self, transient, time_step, temperature_source, temperature, climate, initial_humidity,
                       steps_per_row) -> None:
        """Checked settings (before _init_fem)."""
        if temperature_source not in TEMPERATURE_SOURCES:
            raise ValueError(f"temperature_source must be one of {', '.join(TEMPERATURE_SOURCES)}, got "
                             f'{temperature_source!r}')
        if transient and not (math.isfinite(float(time_step)) and float(time_step) > 0.0):
            raise ValueError(f'time_step must be finite and > 0 [s], got {time_step!r}')
        if int(steps_per_row) < 1:
            raise ValueError(f'steps_per_row must be >= 1, got {steps_per_row!r}')
        if not 0.0 <= float(initial_humidity) <= 1.0:
            raise ValueError(f'initial_humidity must lie in 0 to 1, got {initial_humidity!r}')
        if temperature_source == STEPS and climate is None:
            raise ValueError('temperature_source steps needs climate steps')
        if climate is not None and not transient:
            raise ValueError('climate steps run in a time_dependent study only')
        self.transient = bool(transient)
        self.time_step = float(time_step) if transient else math.inf
        self.temperature_source = temperature_source
        self.temperature = float(temperature)
        self.climate = climate
        self.initial_humidity = float(initial_humidity)
        self.steps_per_row = int(steps_per_row)
        self.initial_pressure = self.initial_humidity * saturation_pressure(self.temperature)
        self.time = 0.0
        self.records = []
        self.runtime_warnings = []      # append-only study log
        self._ambients = []             # dicts of add_ambient, resolved in finalize
        self._coupled_temperature = None
        self._reported_supersaturation = False
        self._law_temperature = None    # T of the current laws (number or per element)
        self._scale = None              # D S the assembled equations are divided by [kg/(m s Pa)]
        self._assembled_step = None     # dt of the assembled operator, None: assemble at the next solve
        self._solved = False

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Register the material arrays and allocate the per-element state."""
        self.domain = domain
        domain.materials.add_properties(self.material_schema)
        xp = self.xp
        self._arrays = {name: xp.zeros(domain.mesh.n_elements, dtype=DTYPE) for name in FIELD_INFOS}

    def finalize(self) -> None:
        """Read the materials, set the start state (in equilibrium with initial_humidity at `temperature`) and resolve
        the boundaries and records (they need the absorbing elements)."""
        self._read_materials()
        self._set_laws(self.temperature)
        system = self.system
        system.values[...] = 0.0
        system.set_element_values(self.absorbing, self.initial_pressure)
        self._water_masses = system.row_sum_masses(self.solubility, self.absorbing)
        for ambient in self._ambients:
            self._resolve_ambient(ambient)
        for record in self.records:
            record.bind(self)
        self._publish()

    def _label(self) -> str:
        return f"moisture '{self.name}'"

    def _read_materials(self) -> None:
        """Host law constants per element and the absorbing elements (bool); ValueError for a negative or non-finite
        constant, a material with only one of diffusivity and solubility, or no absorbing element."""
        laws = {}
        for name in MOISTURE_SCHEMA:
            values = np.asarray(to_host(getattr(self.domain.materials, name)), dtype=np.float64).reshape(-1)
            if not np.isfinite(values).all():
                raise ValueError(f'{self._label()}: {name} is not finite')
            if name != 'moisture_solution_energy' and (values < 0.0).any():
                raise ValueError(f'{self._label()}: {name} must be >= 0')
            laws[name] = values
        diffuses, dissolves = laws['moisture_diffusivity'] > 0.0, laws['moisture_solubility'] > 0.0
        if (diffuses != dissolves).any():
            raise ValueError(f'{self._label()}: a material sets only one of moisture_diffusivity and '
                             'moisture_solubility; an absorbing material needs both, an impermeable one neither')
        self._laws = laws
        self.absorbing = diffuses & self.system.window_elements
        if not self.absorbing.any():
            raise ValueError(f'{self._label()}: no element of the window absorbs water: set moisture_diffusivity and '
                             'moisture_solubility on at least one material')

    def materials_changed(self, names) -> None:
        if self._solved and set(names) & set(MOISTURE_SCHEMA):
            raise ValueError(f'{self._label()}: its materials changed after a solve; the stored water cannot follow')

    def dt_limit(self) -> float:
        return self.time_step

    def state(self) -> dict:
        return dict(self._arrays)

    def inject_source(self, name: str, array) -> None:
        """temperature: absolute T [K], one value per element (used from the next step on)."""
        if name != TEMPERATURE_SLOT:
            raise ValueError(f"{self._label()} accepts the source '{TEMPERATURE_SLOT}'; got '{name}'")
        if self.temperature_source != COUPLED:
            raise ValueError(f"{self._label()}: a coupled temperature needs temperature_source '{COUPLED}', not "
                             f"'{self.temperature_source}'")
        values = np.array(to_host(array), dtype=np.float64).reshape(-1)
        if values.size != self.absorbing.size:
            raise ValueError(f"{self._label()}: source '{name}' has {values.size} values, expected one per element "
                             f'({self.absorbing.size})')
        problem = temperature_problem(values[self.absorbing])
        if problem:
            raise ValueError(f'{self._label()}: coupled {problem}')
        # elements without water need no law: any valid value keeps their arrays finite
        self._coupled_temperature = np.where(self.absorbing, values, self.temperature)

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Time-dependent: implicit Euler over [t, t + dt] in one or more parts (module header); else the steady
        state."""
        t = 0.0 if t is None else float(t)
        if not self.transient:
            self._set_laws(self._temperature_at(t))
            self._set_ambients(t)
            self._assemble(math.inf)
            self.system.solve()
            self._water_masses = self.system.row_sum_masses(self.solubility, self.absorbing)
            self._finish(t)
            return
        if dt is None or not (math.isfinite(dt) and dt > 0.0):
            raise ValueError(f'{self._label()}: a time step needs a finite dt > 0, got {dt}')
        if not self._solved:
            self._record(t)   # the start state
        end = t + float(dt)
        parts = [(t, end)] if self.climate is None else self.climate.intervals(t, end, self.steps_per_row)
        for start, stop in parts:
            self._advance(stop, float(dt) if len(parts) == 1 else stop - start)
        self.time = end

    def _advance(self, end, time_step) -> None:
        """One implicit-Euler part ending at `end` (module header)."""
        system = self.system
        previous, stored = system.values.copy(), self._water_masses
        if self._set_laws(self._temperature_at(end)):
            self._water_masses = system.row_sum_masses(self.solubility, self.absorbing)
        self._set_ambients(end)
        time_step = self._assemble(time_step)
        if system._constants_stale:   # writes the new held values, which the difference below must see
            system._refresh_constant_terms()
        extra = (stored * previous - self._water_masses * system.values) / (time_step * self._scale)
        system.solve(extra_load=extra)
        self._finish(end)

    def _finish(self, time) -> None:
        if not np.isfinite(self.system.values).all():
            raise FloatingPointError(f'{self._label()}: the vapour pressure is not finite at t = {time:.6g} s')
        self.time = time
        self._solved = True
        self._publish()
        self._record(time)

    def _record(self, time) -> None:
        for record in self.records:
            record.sample(self, time)

    # --- laws and operator ----------------------------------------------------
    def _temperature_at(self, time):
        """T of a step ending at `time`: a number (uniform, climate steps) or per element (coupled)."""
        if self.temperature_source == STEPS:
            return self.climate.at(time)[0]
        if self.temperature_source == UNIFORM:
            return self.temperature
        if self._coupled_temperature is None:
            raise RuntimeError(f"{self._label()}: temperature_source '{COUPLED}' but no temperature has arrived: "
                               'add the heat_moisture_temperature coupling from a heat physics')
        return self._coupled_temperature

    def same_solubility(self, elements) -> bool:
        """True when the absorbing `elements` share one solubility law (the concentration is continuous there)."""
        return all(np.ptp(self._laws[name][elements]) == 0.0
                   for name in ('moisture_solubility', 'moisture_solution_energy'))

    def _set_laws(self, temperature) -> bool:
        """S, D S and the saturation pressure per element at T; False when T is the last one."""
        current = self._law_temperature
        if current is not None and np.array_equal(current, temperature):
            return False
        laws = self._laws
        self.saturation = saturation_pressure(temperature)   # refuses a T outside its range
        self._law_temperature = temperature
        self.solubility = np.where(self.absorbing, solubility(laws['moisture_solubility'],
                                                               laws['moisture_solution_energy'], temperature), 0.0)
        permeability = self.solubility * diffusivity(laws['moisture_diffusivity'], laws['moisture_diffusion_energy'],
                                                      temperature)
        if not (np.isfinite(permeability).all() and (permeability[self.absorbing] > 0.0).all()):
            raise ValueError(f'{self._label()}: diffusivity x solubility is 0 or not finite at the given temperature: '
                             'check the prefactors and energies [J/mol]')
        if self._scale is None:
            self._scale = float(permeability.max())
        self._permeability = permeability
        self._assembled_step = None
        return True

    def _assemble(self, time_step) -> float:
        """Assemble unless the operator of this step length stands; returns the step length the operator holds."""
        system = self.system
        held = self._assembled_step
        if held is not None and not system.operator_dirty and (
                held == time_step or (math.isfinite(time_step) and abs(held - time_step) <= _STEP_MATCH * time_step)):
            return held
        axes = self.domain.mesh.points.shape[1]
        tensor = (self._permeability / self._scale)[:, None, None] * np.eye(axes)
        if math.isfinite(time_step):
            system.assemble(tensor, self.solubility / (self._scale * time_step), lumped=self.absorbing)
        else:
            system.assemble(tensor)
        self._assembled_step = time_step
        return time_step

    # --- climate boundaries ---------------------------------------------------
    def add_ambient(self, name, faces=(), body=None, neighbours=None, humidity=None, temperature=None,
                    transfer=None) -> dict:
        """Open a surface to a climate: outer `faces` and the outline of `body` (bool per element: the union of the
        selected objects, its facets with an absorbing element inside; facets on the window edge belong to the faces);
        neighbours (bool per element or None): the other drawn bodies, whose contact with `body` is refused (an exposed
        surface borders on the surroundings, not on a chip).
        humidity None: relative humidity and temperature of the climate steps, else a constant humidity at
        `temperature` [K]. transfer [kg/(m^2 s Pa)]: surface coefficient h of J = h (p_ambient - p), None: p =
        p_ambient."""
        if humidity is None and self.climate is None:
            raise ValueError(f"{self._label()}: '{name}' follows climate steps, but there are none")
        ambient = {'name': name, 'faces': tuple(faces), 'body': None if body is None else self.element_mask(body),
                   'neighbours': None if neighbours is None else self.element_mask(neighbours),
                   'pressure': None if humidity is None else float(humidity) * saturation_pressure(temperature),
                   'transfer': None if transfer is None else float(transfer), 'handle': None, 'value': None}
        self._ambients.append(ambient)
        return ambient

    def _ambient_pressure(self, ambient, time) -> float:
        if ambient['pressure'] is not None:
            return ambient['pressure']
        temperature, humidity = self.climate.at(time)
        return humidity * saturation_pressure(temperature)

    def _side(self, ambient, pressure) -> BCSide:
        if ambient['transfer'] is None:
            return BCSide('dirichlet', value=pressure)
        return BCSide('robin', h=ambient['transfer'] / self._scale, external=pressure)

    def _resolve_ambient(self, ambient) -> None:
        """Set the conditions at the start climate; ValueError when the outline lies inside the absorbing material or
        nothing absorbing meets the selected surface."""
        ambient['value'] = pressure = self._ambient_pressure(ambient, 0.0)
        side = self._side(ambient, pressure)
        elements = self.facet_elements()
        found = False
        for face in ambient['faces']:
            facets = self.face_facets(face)
            found |= bool(self.absorbing[elements[facets, 0]].any())
            self.set_face_bc(face, side)
        body = ambient['body']
        if body is not None:
            first, second = elements[:, 0], elements[:, 1]
            inside = body[first] != (body[np.maximum(second, 0)] & (second >= 0))
            outline = np.flatnonzero(inside & (second >= 0))
            inner = np.where(body[first[outline]], first[outline], second[outline])
            outer = np.where(body[first[outline]], second[outline], first[outline])
            window = self.system.window_elements
            open_facets = self.absorbing[inner] & window[outer]
            if (self.absorbing[outer] & open_facets).any():
                raise ValueError(f"{self._label()}: the outline of the bodies of '{ambient['name']}' touches other "
                                 'moisture-absorbing material: select every body of the part, so that only its outer '
                                 'surface is left')
            if ambient['neighbours'] is not None and (ambient['neighbours'][outer] & open_facets).any():
                model_check_of(self.domain).refuse(
                    f"{self._label()}: the outline of the bodies of '{ambient['name']}' touches another drawn body: "
                    'select that body as well when it belongs to the part (their contact is then closed); leave the '
                    'surroundings undrawn (the domain background)',
                    'the contact surface with that body is open to the climate too')
            facets = outline[open_facets]
            if facets.size:
                found = True
                ambient['handle'] = self._add_facet_condition(facets, side)
        if not found:
            raise ValueError(f"{self._label()}: no moisture-absorbing material lies at the surface '{ambient['name']}'")

    def _set_ambients(self, time) -> None:
        for ambient in self._ambients:
            pressure = self._ambient_pressure(ambient, time)
            if pressure == ambient['value']:
                continue
            ambient['value'] = pressure
            side = self._side(ambient, pressure)
            for face in ambient['faces']:
                self.set_face_value(face, side)
            if ambient['handle'] is not None:
                self._set_facet_condition(ambient['handle'], side)

    def _inflow(self, ambient) -> float:
        """Water entering through an ambient boundary over the last step [kg/s; planar kg/(m s)]."""
        system = self.system
        total = sum(system.face_flux(face) for face in ambient['faces'])
        if ambient['handle'] is not None:
            facets, condition, sequence = self._facet_condition(ambient['handle'])
            if condition.kind == 'dirichlet':
                dofs = self._held_facet_dofs(facets)
                total += system.reaction(dofs[system._dof_owner[dofs] == sequence])
            else:
                total += system.inward_flux(facets, condition)
        return float(total) * self._scale * self.volume_factor

    # --- results -------------------------------------------------------------
    @property
    def volume_factor(self) -> float:
        """Whole body over the assembled integrals: the ring angle of (r, z), else 1 (planar: per m of depth)."""
        return self.ring_angle if self.axisymmetric else 1.0

    def element_pressure(self) -> np.ndarray:
        """Host p [Pa] at the element centroids, 0 off the absorbing elements."""
        return np.where(self.absorbing, self.system.centroid_values(), 0.0)

    def total_water(self) -> float:
        """Dissolved water of the whole body [kg; planar kg/m]."""
        return float(self._water_masses @ self.system.values) * self.volume_factor

    def swelling_strain(self) -> np.ndarray:
        """Host free swelling strain beta C [1] per element (0 off the absorbing elements)."""
        return self._laws['moisture_swelling'] * self.solubility * self.element_pressure()

    def _publish(self) -> None:
        pressure = self.element_pressure()
        humidity = pressure / self.saturation
        fields = {CONCENTRATION: self.solubility * pressure, VAPOUR_PRESSURE: pressure, HUMIDITY: humidity,
                  TEMPERATURE: np.broadcast_to(self._law_temperature, pressure.shape)}
        for name, values in fields.items():
            self.xp.copyto(self._arrays[name], self.xp.asarray(values, dtype=DTYPE))
        self._largest_humidity = float(humidity.max())
        if self._largest_humidity > 1.0 + _SUPERSATURATION and not self._reported_supersaturation:
            self._reported_supersaturation = True
            self.runtime_warnings.append(
                f'{self._label()}: the relative humidity of the dissolved water passes 1 at t = {self.time:.6g} s '
                f'({self._largest_humidity:.4g}): it could condense or form vapour in pores and gaps, which this model '
                'does not follow (all water stays dissolved)')

    def scalars(self) -> dict:
        """PhysicsType.scalar_outputs: total_water, largest_humidity and <feature>_inflow."""
        if not self._solved:
            return {}
        values = {'total_water': self.total_water(), 'largest_humidity': self._largest_humidity}
        values.update({f"{ambient['name']}_inflow": self._inflow(ambient) for ambient in self._ambients})
        return values

    def add_record(self, record) -> MoistureRecord:
        self.records.append(record)
        return record

    def _field(self, component) -> tuple:
        if component not in FIELD_INFOS:
            raise KeyError(f"{self._label()} has no field '{component}'")
        return self.element_field(self._arrays[component])

    def _time_label(self):
        return f't = {self.time:.6g} s' if self.transient else None

    def _before_mesh_motion(self) -> None:
        raise NotImplementedError(f'{self._label()}: moisture transport does not follow a moving mesh')

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ---
    def solution_state(self, materials=False) -> dict:
        return {'values': self.system.values.copy(), 'arrays': host_copies(self._arrays), 'time': self.time,
                'temperature': np.array(self._law_temperature), 'masses': self._water_masses}

    def restore_solution(self, state) -> None:
        """Write a solution_state back (also the start of the next step)."""
        temperature = state['temperature']
        self._set_laws(float(temperature) if temperature.ndim == 0 else temperature)
        write_host_into(self.system.values, state['values'])
        write_host_copies(self._arrays, state['arrays'])
        self._water_masses = state['masses']   # replaced, never written in place
        self.time = state['time']


class MoisturePhysics(MoistureMixin, FEMDiffusionPhysicsBase):
    """Moisture on a fem.domain.TriangleDomain: linear triangles, planar (per metre of depth) or axisymmetric (r, z)."""

    def __init__(self, domain, transient=False, time_step=math.inf, temperature_source=UNIFORM, temperature=293.15,
                 climate=None, initial_humidity=0.0, steps_per_row=20, axisymmetric=False, linear_solver=None):
        self._init_moisture(transient, time_step, temperature_source, temperature, climate, initial_humidity,
                            steps_per_row)
        self._init_fem(domain, 1, linear_solver, axisymmetric, self._label, 'vapour pressure', _ANCHOR_TEXT,
                       _REMEDY_TEXT)
        self.prepare(domain)

    def renderer(self):
        return FEMFieldRenderer(self, self.name, FIELD_INFOS, self._time_label)

    fem_field = MoistureMixin._field

    def facet_elements(self) -> np.ndarray:
        return self.domain.mesh.edge_elements

    def face_facets(self, face) -> np.ndarray:
        return self.system.face_edges(face)

    def facet_trace(self, facets) -> tuple:
        """(dofs (k, 2), weights (k, 2)): int of a linear trace over each edge (axisymmetric: x r, per radian)."""
        mesh = self.domain.mesh
        nodes = np.asarray(mesh.edges, dtype=np.int64)[facets]
        ends = mesh.points[nodes]
        length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)[:, None]
        if not self.axisymmetric:
            return nodes, np.repeat(0.5 * length, 2, axis=1)
        radius = ends[:, :, 0]
        return nodes, length / 6.0 * (2.0 * radius + radius[:, ::-1])

    def element_nodes(self) -> np.ndarray:
        return self.domain.mesh.triangles

    def _add_facet_condition(self, facets, side) -> int:
        return self.add_edge_condition(facets, side)

    def _set_facet_condition(self, handle, side) -> None:
        self.set_edge_condition(handle, side)

    def _facet_condition(self, handle) -> tuple:
        return self.system.edge_conditions[handle]

    def _held_facet_dofs(self, facets) -> np.ndarray:
        return self.system.dofs.edge_dofs(facets)


class MoisturePhysics3D(MoistureMixin, FEMDiffusionPhysicsBase3D):
    """Moisture on a fem.domain3d.TetrahedronDomain: linear tetrahedra."""

    def __init__(self, domain, transient=False, time_step=math.inf, temperature_source=UNIFORM, temperature=293.15,
                 climate=None, initial_humidity=0.0, steps_per_row=20, linear_solver=None):
        self._init_moisture(transient, time_step, temperature_source, temperature, climate, initial_humidity,
                            steps_per_row)
        self.finalize_warnings = []
        self._init_fem(domain, 1, linear_solver, self._label, 'vapour pressure', _ANCHOR_TEXT, _REMEDY_TEXT)
        self.prepare(domain)

    def finalize(self) -> None:
        """Also: warnings of badly shaped tetrahedra."""
        super().finalize()
        self.finalize_warnings = sliver_warnings(self.domain.mesh)

    def renderer(self):
        return LagrangeSampleRenderer(self, self.name, FIELD_INFOS, self._time_label)

    lagrange_field = MoistureMixin._field

    def facet_elements(self) -> np.ndarray:
        return self.domain.mesh.face_elements

    def face_facets(self, face) -> np.ndarray:
        return self.system.face_faces(face)

    def facet_trace(self, facets) -> tuple:
        """(dofs (k, 3), weights (k, 3)): int of a linear trace over each face."""
        dofs = self.system.full.face_local_dofs(facets)
        corners = self.system.full.dof_points()[dofs]
        area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        return dofs, np.repeat(area[:, None] / 3.0, 3, axis=1)

    def element_nodes(self) -> np.ndarray:
        return self.domain.mesh.tets

    def _add_facet_condition(self, facets, side) -> int:
        return self.add_surface_condition(facets, side)

    def _set_facet_condition(self, handle, side) -> None:
        self.set_surface_condition(handle, side)

    def _facet_condition(self, handle) -> tuple:
        return self.system.surface_conditions[handle]

    def _held_facet_dofs(self, facets) -> np.ndarray:
        return self.system._dirichlet_dofs(facets)
