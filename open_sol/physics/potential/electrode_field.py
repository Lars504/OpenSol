"""ElectrodeField: the electrostatic field of one voltage electrode on a moving mesh (FEMPotentialPhysics[3D]), split
into the part per volt on that electrode and the part of every other drive, with its charge and capacitance, and the
potential's response to a change of the discrete equations at held drives: what the electrostatic_transducer feature of
the solids reads (physics/mechanics/electrostatic_bias.py, by duck typing: mechanics never imports this package)."""
# V = V0 + v V1: V0 the potential with the electrode at 0 V (other electrodes, charges), V1 the difference per volt
# (1 V on the electrode, every other drive 0, floating electrodes carrying no net charge). Q = Q0 + C v, both the
# drawn half of the solver's held fluxes (no mirror factor, per metre of depth in 2D).
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class ElectrodeSolution:
    """Solutions at one mesh position: V0 / V1 on the full-mesh dofs (V, V per V), Q0 [C or C/m], C [F or F/m] of the
    drawn half."""
    offset: np.ndarray
    unit: np.ndarray
    charge: float
    capacitance: float

    def potential(self, voltage) -> np.ndarray:
        return self.offset + voltage * self.unit


class ElectrodeField:
    """Field of the voltage / terminal region `electrode` of a FEM electrostatics `solver`. Its solves set the mesh
    displacement and the electrode voltage of the solver; publish / restore leave it consistent."""

    def __init__(self, solver, electrode):
        self.solver = solver
        self.label = f"{solver.spec.label} '{solver.name}'"
        regions = {region.name: region for region in solver.held_regions}
        if electrode not in regions:
            raise ValueError(f"{self.label} has no voltage / terminal feature '{electrode}'; it has "
                             f"{', '.join(regions) or 'none'}")
        self.region = regions[electrode]
        if self.region.drive != 'voltage':
            raise ValueError(f"{self.label}: '{electrode}' is driven by a {self.region.drive}; the biased electrode of "
                             'a transducer needs a voltage drive')
        self._refuse()
        self.system = solver.system
        self._other_drives = None   # V0 != 0 (None: not solved yet)
        self._factor = None         # (reduced operator it belongs to, its factorisation, release function)
        self.n_solves = 0

    def _refuse(self) -> None:
        """ValueError for what makes the potential nonlinear in the voltages, or drives this split does not move."""
        solver, system = self.solver, self.solver.system
        conditions = (system._all_edge_conditions() if hasattr(system, '_all_edge_conditions')
                      else system._all_face_conditions())
        kinds = [(condition.kind, bool(np.any(condition.value))) for entities, condition, _ in conditions
                 if len(entities)]
        refused = [text for text, flag in (
            ('not an electrostatics physics', solver.kind != 'electrostatics'),
            ('an axisymmetric geometry', solver.axisymmetric),
            ('a field-dependent permittivity, a nonlinear electrolyte or an electrode reaction',
             solver._newton is not None),
            ('an electrolyte or a volume loss', bool(solver.ionic_media) or bool(system.loss_coefficient.any())),
            ('contact layers', bool(solver.contact_layers)),
            ('conducting shells', bool(solver.current_shells)),
            ('periodic conditions', bool(solver._periodic)),
            ('an open boundary by boundary elements', solver._exterior_setup is not None),
            ('a Stern layer or another mixed (Robin) condition', any(kind == 'robin' for kind, _ in kinds)),
            ('a surface charge', any(kind == 'neumann' and value for kind, value in kinds)),
            ('a volume or point charge', bool(solver._source().any()) or bool(system.point_sources)),
            ('a pyroelectric polarisation', solver._pyroelectric_load() is not None)) if flag]
        if refused:
            raise ValueError(f"{self.label}: an electrostatic transducer does not take {'; '.join(refused)}")

    # ---- fields the coupling differentiates ----
    def gap_elements(self) -> np.ndarray:
        """Host bool (n_elements,): elements of the physical window with a permittivity (they carry field)."""
        tensor = self.tensor()
        stretch = self.system.stretch
        permitted = (np.einsum('mii->mi', tensor) > 0.0).any(axis=1)
        elements = np.asarray(self.system.window_elements, dtype=bool) & permitted
        return elements if stretch is None else elements & ~np.asarray(stretch.layer, dtype=bool)

    def layer_elements(self) -> np.ndarray:
        """Host bool (n_elements,): the infinite-element layer (its nodes stay at rest)."""
        stretch = self.system.stretch
        return (np.zeros(self.system.mesh.n_elements, dtype=bool) if stretch is None
                else np.asarray(stretch.layer, dtype=bool))

    def tensor(self) -> np.ndarray:
        """Host (n_elements, d, d) eps0 eps_dc [F/m]."""
        if self.solver.operator_tensor() is None or self.system.operator_dirty:
            self.solver.rebuild_operator()
        return np.asarray(self.solver.operator_tensor(), dtype=np.float64)

    def element_dofs(self) -> np.ndarray:
        """(n_elements, n_local) full-mesh dofs of the potential."""
        return self.system.full.element_dofs

    def equipotential_dofs(self) -> np.ndarray:
        """Host bool per full-mesh dof: held at a value or tied to a floating / charged electrode (every electrode)."""
        system = self.system
        if system.operator_dirty:
            self.solver.rebuild_operator()
        mask = np.zeros(system.full.n_dofs, dtype=bool)
        mask[system.fixed_ids()] = True
        if system.periodic is not None:   # the tied electrodes (no periodic condition here)
            mask[np.asarray(system.periodic.tied, dtype=np.int64)] = True
            mask[np.asarray(system.periodic.root_of, dtype=np.int64)] = True
        return mask

    @property
    def nominal(self) -> float:
        """The electrode's own voltage [V] (every method here leaves it set): the bias."""
        return float(self.region.voltage)

    @property
    def scale(self) -> float:
        """Unfolded / drawn factor of the electrode's charge (model mirror planes)."""
        return float(self.solver.mirror_factor(self.region))

    # ---- solves ----
    def _solve_at(self, voltage) -> tuple:
        """(potential copy, electrode charge) of one solve at `voltage` on the kept factor."""
        solver, region, system = self.solver, self.region, self.system
        solver.set_held_voltage(region, voltage, hold=region.hold, outline=region.outline)
        solver._linear_solve()
        self.n_solves += 1
        if not system.linear_solver.last_converged:
            raise RuntimeError(f'{self.label}: the field solve of the transducer did not converge '
                               f'({system.linear_solver.last_warning})')
        return system.values.copy(), solver._drawn_flux(region)

    def solve(self, displacement) -> ElectrodeSolution:
        """ElectrodeSolution with the mesh vertices moved by `displacement` (n_points, d) [m]: one factorisation, one
        solve (a second one when another drive holds a potential); the electrode voltage is the nominal one again."""
        solver, nominal = self.solver, self.nominal
        solver.set_mesh_displacement(displacement)
        if self.system.operator_dirty:
            solver.rebuild_operator()
        try:
            if self._other_drives is None or self._other_drives:
                offset, charge = self._solve_at(0.0)
                if self._other_drives is None:
                    self._other_drives = bool(offset.any())
            if not self._other_drives:
                offset, charge = None, 0.0
            values, total = self._solve_at(1.0)
        finally:
            region = self.region
            solver.set_held_voltage(region, nominal, hold=region.hold, outline=region.outline)
        unit = values if offset is None else values - offset
        return ElectrodeSolution(np.zeros_like(unit) if offset is None else offset, unit, float(charge),
                                 float(total - charge))

    @property
    def other_drives(self) -> bool:
        """Another electrode or charge drives the field too (V0 != 0); read after the first solve."""
        return bool(self._other_drives)

    def response(self, loads, factorize) -> np.ndarray:
        """(n_dofs, k) change of the potential per change `loads` (n_dofs, k) of the discrete residual at held drives
        and the current mesh position: K_free^-1 loads through the electrode ties, 0 on the held dofs. factorize(host
        CSR) -> (factor with solve_host_block, release function); kept until the mesh moves (release)."""
        system = self.system
        if system.operator_dirty or system._reduced is None:
            raise RuntimeError(f'{self.label}: response needs a solve at the current mesh position first')
        result = np.zeros(loads.shape)
        free = system.free_ids()
        if not free.size:
            return result
        if self._factor is None or self._factor[0] is not system._reduced:
            self.release()
            factor, release = factorize(system._reduced)
            self._factor = (system._reduced, factor, release)
        right = np.asarray(loads, dtype=np.float64)[free]
        reduction = system.reduction
        if reduction is not None:
            prolongation = reduction.prolongation()
            right = np.asarray(prolongation.T @ right)
        solved = np.asarray(self._factor[1].solve_host_block(right), dtype=np.float64)
        result[free] = solved if reduction is None else prolongation @ solved
        return result

    def release(self) -> None:
        """Free the factor of response()."""
        if self._factor is not None:
            self._factor[2](self._factor[1])
        self._factor = None

    def publish(self, displacement, voltage, time=0.0) -> None:
        """Solve and show the field with the electrode at `voltage` and the mesh moved by `displacement` (None: at
        rest); the electrode's own voltage is the nominal one afterwards."""
        solver, region, nominal = self.solver, self.region, self.nominal
        solver.set_mesh_displacement(displacement)
        solver.set_held_voltage(region, voltage, hold=region.hold, outline=region.outline)
        solver._source_dirty = True   # the last solve of this object was at 1 V
        solver.step(time, float('inf'))
        if voltage != nominal:   # the shown solution stays until an input changes
            solver.set_held_voltage(region, nominal, hold=region.hold, outline=region.outline)
            solver._source_dirty = False
