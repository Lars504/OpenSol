"""States of a nonlinear solid at a given displacement (nonlinear_solid.py, nonlinear_solid3d.py) and its load path:
SolidResponse and SolidStates (response_at: internal force, tangent and exact temperature derivative, for scripts and
the path), SolidPathProblem (the solid as an arc_length.PathProblem) and SolidLoadPath (the load_path study's hooks).
Host numpy."""
# Equations of the path. Inputs i(lambda) = i_c + lambda i_l (snap_through.EquilibriumInputs: external load, held
# values, temperature rise, swelling, pressures); i_c acts first by the ordinary load ramp. Unknown of the
# continuation: the displacement z with 0 on the held unknowns, u = z + h_c + lambda h_l:
#   r(z, lambda) = f_ext + f_surface(u) - f_int(u, e),  K = -dr/du,
#   dr/dlambda = f_l + p_l f_unit(u) + f_layer(e_l) - int G^T dP/dlambda|_F dV - K h_l,
# with the free strain e = alpha dT + swelling, e' = de/dlambda. A hyperelastic law P_iJ = J_th / theta_J P_e,iJ(F_kL /
# theta_L), theta = 1 + e, gives exactly
#   dP_iJ/dlambda|_F = P_iJ (sum_m e'_m / theta_m - e'_J / theta_J) - A_iJkL F_kL e'_L / theta_L,
# a small-strain one -A : diag(e'). Temperature factors of the constants have no derivative here (a user expression):
# refused where the temperature is scaled.
# What the factor scales is the setting load_path_scales: the loads (forces, pressures, prescribed displacements)
# without constant_load, the temperature (temperature_change features, coupled temperature and swelling), or both; the
# rest is i_c. A load marked constant carries its time function as a ConstantFactor.
# Laws and surface terms without memory only: linear_elastic, the hyperelastic laws, pressure loads, springs, elastic
# layers; the path runs through states in both directions.
# Factor: host SuperLU of the free unknowns, whose signs count the unstable motions (load_path._PathFactor). A pressure
# with a free rim makes K unsymmetric; the count is then its parity only.
from contextlib import contextmanager

import numpy as np

from .arc_length import PathProblem, StepFailed
from .interface_terms import InterfaceLayer, SpringSupport
from .load_path import SCALE_LOADS, SCALE_TEMPERATURE, LoadPathFollowing, _PathFactor
from .pressure_load import PressureLoad, skew_operator
from .snap_through import EquilibriumInputs


class ConstantFactor:
    """The time function of a load that the load factor does not scale."""

    def __init__(self, function):
        self._function = function

    def __call__(self, t):
        return self._function(t)


def _constant_factors(entry):
    """An entry of the solid's load lists with its time functions as ConstantFactors."""
    if isinstance(entry, tuple):
        return tuple(_constant_factors(item) for item in entry)
    return ConstantFactor(entry) if callable(entry) else entry


class NoStress(ValueError):
    """A displacement at which the material has no stress (an element turned inside out)."""


class SolidResponse:
    """A nonlinear solid at a given displacement and temperature, in equilibrium or not (SolidStates.response_at).
    Vectors are flat over the unknowns: c per node (2D: 2, 3D: 3) in the numbering of the solid's degrees of freedom.
      displacement (n,) [m], internal_force (n,) [N/m planar, N else]: f_int of the material alone,
      cauchy (points, 3, 3) [Pa], deformation (points, k): F at the quadrature points."""

    def __init__(self, solid, displacement, step):
        if solid._axial is not None:
            raise ValueError(f'{solid._label()}: the states of a script or load path know out_of_plane plane_strain '
                             'only, not generalized_plane_strain')
        self._solid, self.step, self.displacement = solid, step, displacement
        assembler = solid._assembler
        self.deformation = assembler.deformation(displacement)
        self._first, self._moduli, self.trial, self.cauchy = solid._points.evaluate(self.deformation, solid._history,
                                                                                    step)
        self.internal_force = assembler.force(self._first)

    def tangent_data(self) -> np.ndarray:
        """Values of d internal_force / d displacement on the assembler's pattern."""
        return self._solid._assembler.tangent_data(self._moduli)

    def stiffness(self):
        """scipy CSR (n, n) tangent d internal_force / d displacement [N/m^2 planar, N/m else], held unknowns
        included (the free ones: stiffness()[free][:, free] with solid.free_unknowns)."""
        return self._solid._assembler.pattern.full(self.tangent_data(), copy_pattern=True)

    def thermal_rate(self, rise_rate, swelling_rate=None) -> np.ndarray:
        """(n,) change of internal_force per unit s at a fixed displacement, when the temperature rise grows at
        rise_rate [K] and the free swelling strain at swelling_rate [1] per unit s (numbers or one per element; None:
        0). Exact; ValueError where a constant of a law follows the temperature."""
        solid = self._solid
        rates = [None if rate is None else np.broadcast_to(np.asarray(rate, dtype=np.float64),
                                                           (solid.domain.n_elements,))
                 for rate in (rise_rate, swelling_rate)]
        strain = np.zeros((solid.domain.n_elements, 3))
        if rates[0] is not None:
            strain += solid._expansion_coefficients() * rates[0][:, None]
        if rates[1] is not None:
            strain += rates[1][:, None]
        return solid._assembler.force(solid._points.free_strain_rate(
            self.deformation, self._first, self._moduli, self.step, strain, bool(np.any(rates[0]))))


class SolidStates:
    """NonlinearSolidPhysics's public access to its states (scripts; the load path)."""

    @property
    def displacement(self) -> np.ndarray:
        """(nodes, c) displacement [m] of the last solve (a copy; P2: the edge midpoints follow the mesh nodes)."""
        if self._assembler is None:
            self._assemble()
        return self._u.reshape(-1, self.system.components).copy()

    @property
    def free_unknowns(self) -> np.ndarray:
        """(n,) bool: unknowns that no support holds, in the numbering of SolidResponse."""
        if self._assembler is None:
            self._assemble()
        return np.array(self.system.free, dtype=bool)

    def response_at(self, displacement, temperature_rise=None, swelling=None) -> SolidResponse:
        """SolidResponse at a displacement (nodes, c) or (n,) [m], a temperature rise [K] above the stress-free
        temperature and an isotropic free swelling strain [1] (numbers or one value per mesh element; None: none). The
        solid's own state stays as it is; laws with a history answer from the last converged one, at once. NoStress (a
        ValueError) for an element turned inside out."""
        if self._assembler is None:
            self._assemble()
        u = np.array(displacement, dtype=np.float64).reshape(-1)
        if u.size != self._assembler.n_vector:
            raise ValueError(f'{self._label()}: {u.size} displacements for {self._assembler.n_vector} unknowns')
        rise, swelling = (None if value is None else np.array(np.broadcast_to(
            np.asarray(value, dtype=np.float64), (self.domain.n_elements,))) for value in (temperature_rise, swelling))
        step = self._points.step(0.0, rise, rise, None if rise is None else self._expansion_coefficients(), True,
                                 swelling)
        try:
            return SolidResponse(self, u, step)
        except FloatingPointError as exc:
            raise NoStress(f'{self._label()}: no stress at this displacement ({exc})') from None


class SolidPathProblem(PathProblem):
    """The PathProblem of a nonlinear solid between the EquilibriumInputs constant + lambda live (module header)."""

    def __init__(self, solid, constant, live, start):
        self.solid, self.constant, self.live, self.start = solid, constant, live, start
        self.tolerance, self.max_iterations = solid.tolerance, solid.max_iterations
        self.free = solid.system.free
        self.n_dofs = self.free.size
        self.n_factorizations = 0
        self.scales_nothing = not (np.any(live.external) or np.any(live.held) or np.any(live.rise)
                                   or np.any(live.swelling) or any(drive for drive in live.drives if drive is not None))
        # shares of the solid's volume per unknown (the diagonal of its mass, > 0 for P2 too): an rms displacement
        shares = solid._unit_mass()[1].diagonal().reshape(-1, solid.system.components)
        solid._flow_mass = None
        self.weight = np.where(self.free, (shares / shares.sum(axis=0)).reshape(-1), 0.0)
        self._held = self._held_vector(constant), self._held_vector(live)
        self._data = self._records = None

    def _held_vector(self, inputs) -> np.ndarray:
        """(n,) held displacements of `inputs` over the unknowns, 0 on the free ones."""
        system = self.solid.system
        kept = system.held_values.copy()
        system.held_values[...] = inputs.held
        try:
            return np.where(self.free, 0.0, system.fixed_values())
        finally:
            system.held_values[...] = kept

    def inputs(self, load_factor) -> EquilibriumInputs:
        return self.constant.plus(self.live, load_factor)

    def evaluated(self, state, load_factor) -> tuple:
        """(SolidResponse, surface force, contact records, their tangents, inputs) at a state."""
        solid, inputs = self.solid, self.inputs(load_factor)
        try:
            response = solid.response_at(state + self._held[0] + load_factor * self._held[1], inputs.rise,
                                         inputs.swelling)
        except NoStress as exc:
            raise StepFailed(str(exc)) from None
        surface, records, tangents = np.zeros(self.n_dofs), [], []
        with solid._driven_by(inputs):
            for contact in solid.contacts:
                force, tangent, record = contact.evaluate(response.displacement, 0.0, self.n_dofs)
                surface += force
                records.append(record)
                tangents.append(tangent)
        return response, surface, records, tangents, inputs

    def _live_forces(self, displacement) -> np.ndarray:
        """(n,) forces of the scaled loads per unit load factor, the pressures on the deformed surface."""
        solid, forces = self.solid, self.live.external.copy()
        with solid._driven_by(self.live):
            for contact, value in zip(solid.contacts, self.live.drives):
                if value:   # a pressure: its force is linear in it
                    forces += contact.evaluate(displacement, 0.0, self.n_dofs)[0]
        return forces

    def work(self, state, load_factor) -> tuple:
        """load_path.NewtonPathProblem.work of the solid."""
        response, surface, _, _, inputs = self.evaluated(state, load_factor)
        reactions = response.internal_force - surface - inputs.external
        return response.displacement, self._live_forces(response.displacement), float(self._held[1] @ reactions)

    def equilibrium(self, state, load_factor) -> tuple:
        solid, live = self.solid, self.live
        response, surface, records, tangents, inputs = self.evaluated(state, load_factor)
        residual = inputs.external + surface - response.internal_force
        drive = self._live_forces(response.displacement)
        with solid._driven_by(live):
            for contact, value in zip(solid.contacts, live.drives):
                # the thermal opening of an elastic layer, linear in dT
                if not value and getattr(contact, 'opening', 0.0):
                    push = contact.thermal_load(live.rise)
                    drive += 0.0 if push is None else push
        if np.any(live.rise) or np.any(live.swelling):
            drive -= response.thermal_rate(live.rise, live.swelling)
        self._data = response.tangent_data()
        for index, (members, blocks) in enumerate(entry for tangent in tangents for entry in tangent()):
            solid._assembler.add_blocks(self._data, index, blocks, members)
        self._records = records
        if np.any(self._held[1]):
            drive -= solid._assembler.pattern.full(self._data) @ self._held[1]
            skew = self._skew(np.ones_like(self.free))
            if skew is not None:
                drive -= skew @ self._held[1]
        residual[~self.free] = 0.0
        drive[~self.free] = 0.0
        return residual, drive, max(float(np.linalg.norm(force)) for force in (response.internal_force, inputs.external,
                                                                               surface))

    def _skew(self, free):
        """The unsymmetric part of the pressure stiffness over the unknowns `free`, None where it cancels."""
        loads = [(contact, record) for contact, record in zip(self.solid.contacts, self._records)
                 if isinstance(contact, PressureLoad) and contact.follows and record['pressure'] != 0.0]
        return skew_operator(loads, free) if loads else None

    def factorize(self):
        reduced, skew = self.solid._assembler.pattern.reduced(self._data), self._skew(self.free)
        return _PathFactor(self, reduced if skew is None else (reduced + skew).tocsr(), skew is None)

    def measure(self, force) -> float:
        return float(np.linalg.norm(force))

    def show(self, state, load_factor) -> None:
        """The solid's state at a point of the path."""
        from types import SimpleNamespace
        response, surface, records, _, inputs = self.evaluated(state, load_factor)
        self.solid.system.held_values[...] = inputs.held
        self.solid._commit(SimpleNamespace(
            u=response.displacement, trial=response.trial, cauchy=response.cauchy, deformation=response.deformation,
            contacts=records, reactions=response.internal_force - surface - inputs.external), inputs.external,
            response.step, None)

    def finish(self, path) -> None:
        solid = self.solid
        solid.n_newton_iterations += path.n_iterations
        solid.n_step_cuts += path.n_cuts
        solid.n_path_factorizations += self.n_factorizations


class SolidLoadPath(SolidStates, LoadPathFollowing):
    """NonlinearSolidPhysics's hooks of the load_path study (module header)."""

    n_path_factorizations = 0
    # load_path_scales: the physics setting (LOAD_PATH_SCALES), set by the constructor

    def _prepare_load_path(self) -> None:
        super()._prepare_load_path()
        self._path_probes, self._path_supports = {}, []

    def register_support(self, region):
        """A support feature's region: its reaction is a column of the path table."""
        self._path_supports.append(region)
        return region

    def register_probe(self, name, probe):
        """A point probe's feature name: its value is a column of the path table."""
        self._path_probes[str(name)] = probe
        return probe

    @contextmanager
    def constant_loads(self, constant=True):
        """Loads and prescribed displacements added in this block keep their value on a load path (constant True)."""
        lists = (self._tractions, self._body_forces, self._holds)
        counts, contacts = [len(entries) for entries in lists], len(self.contacts)
        yield self
        if not constant:
            return
        for entries, count in zip(lists, counts):
            entries[count:] = [_constant_factors(entry) for entry in entries[count:]]
        for contact in self.contacts[contacts:]:
            contact.pressure = _constant_factors(contact.pressure)

    # ---- load_path.LoadPathFollowing ----
    def _path_problem(self) -> SolidPathProblem:
        """The static state of the constant inputs, then the problem from there."""
        self._refuse_memory()
        if self._assembler is None or self._dirty:
            self._assemble()
        else:
            self._reference_state()
            if self.contacts:
                self._bind_contacts()
                self._contacts_rebound()
        self._load_time = 0.0
        constant, live = self._split_inputs()
        if any(np.any(value) for value in (constant.external, constant.held, constant.rise, constant.swelling,
                                           [drive or 0.0 for drive in constant.drives])):
            self._branch_ends = constant.unloaded, constant
            try:
                for index in range(self.load_steps):
                    self._march(index / self.load_steps, (index + 1) / self.load_steps, 0, self._branch_increment)
            finally:
                self._branch_ends = None
        start = np.where(self.system.free, self._u, 0.0)
        self._solved, self._loads_dirty = True, False
        self.n_solves += 1
        return SolidPathProblem(self, constant, live, start)

    def _refuse_memory(self) -> None:
        label = self._label()
        if self.stepping:
            raise ValueError(f'{label}: a load path belongs to static solves')
        models = [self._default_material] + [entry[2:] for entry in self._materials]
        from .constitutive import HYPERELASTIC
        remembering = sorted({model for model, *_ in models} - {'linear_elastic', *HYPERELASTIC})
        if remembering:
            raise ValueError(f"{label}: a load path needs laws without a history (linear_elastic, "
                             f"{', '.join(HYPERELASTIC)}), got {', '.join(remembering)}")
        for contact in self.contacts:
            if not isinstance(contact, (PressureLoad, SpringSupport)) and type(contact) is not InterfaceLayer:
                raise ValueError(f"{label}: a load path takes no contact or damage ('{contact.name}'): they remember "
                                 'how they were loaded')

    def _split_inputs(self) -> tuple:
        """(constant, live) EquilibriumInputs at t = 0."""
        loads_scale = self.load_path_scales != SCALE_TEMPERATURE
        heat_scales = self.load_path_scales != SCALE_LOADS

        def part(function):
            """0: constant, 1: live."""
            return int(loads_scale and not isinstance(function, ConstantFactor))
        external = [np.zeros(self._assembler.n_vector) for _ in range(2)]
        for unit, value in self._loads:
            external[part(value)] += float(value(0.0)) * unit
        held = [np.zeros_like(self.system.held_values) for _ in range(2)]
        for mask, values in self._holds:   # later holds win
            for component, value in enumerate(values):
                if value is not None:
                    for index in range(2):
                        held[index][mask[:, component], component] = (float(value(0.0)) if index == part(value)
                                                                      else 0.0)
        drives = [], []
        for contact in self.contacts:
            pressure = getattr(contact, 'pressure', None)
            for index in range(2):
                drives[index].append(None if pressure is None else
                                     float(pressure(0.0)) if index == part(pressure) else 0.0)
        rise, swelling = self._temperature.rise(0.0), self._swelling.rise(0.0)
        if heat_scales and np.any(rise) and any(group.factors for group in self._points.groups):
            raise ValueError(f'{self._label()}: the load factor cannot scale the temperature of a material whose '
                             'constants follow it (youngs_modulus_factor, ...): the path needs their exact slope')
        return tuple(EquilibriumInputs(external[index], held[index], rise if heat_scales == bool(index) else None,
                                       swelling if heat_scales == bool(index) else None, tuple(drives[index]))
                     for index in range(2))

    def _path_reactions(self) -> dict:
        axes = ('F_x', 'F_y', 'F_z')
        return {region.name: dict(zip(axes, self.reaction(region))) for region in self._path_supports}

    def _largest_displacement(self) -> float:
        return float(np.linalg.norm(self._u.reshape(-1, self.system.components), axis=1).max())

    def _probe_values(self) -> dict:
        values = {id(probe): float(value) for probe, value in self._sampled_probes()} if self._solved else {}
        return {name: values.get(id(probe)) for name, probe in self._path_probes.items()}

    def _probe_unit(self, name) -> str:
        return self.field_infos[self._path_probes[name].field_component].unit

    @property
    def _reaction_unit(self) -> str:
        return self.force_unit
