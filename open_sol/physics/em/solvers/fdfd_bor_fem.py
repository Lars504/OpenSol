"""Body-of-revolution resonances on a TriangleDomain (em_fdfd_bor on a 'triangles' mesh, eigenfrequency study only):
FEMBORPhysics solves physics/em/fem_bor per azimuthal order on the host and exposes the selected resonance per element
(state) and as nodal fem_field coefficients (renderer, Session)."""
import copy
import time

import numpy as np

from ....core.constants import EPS0
from ....core.metric import ring_angle
from ..body_of_revolution import BORMaterials, axis_class, distinct_orders, merge_order_solves
from ..fem_bor import (FEM_BOR_SIZE_REMEDY, FEMBORAssembly, bor_index, element_means, fem_bor_layout, nodal_fields,
                       resonance_coefficients, solve_fem_bor_resonances, window_electric_energy)
from ..harmonic import shown_phasor_fields
from ..renderer_bor import BORRenderer
from ..resonance_budget import element_budget, mark_bound
from ..resonance_shape import element_shape
from ..resonance_mode_shape import bor_triangle_shape
from ..resonance_shifts import MultiShiftResonances
from ..wavelength_rerun import WavelengthRerun
from .fdfd_bor import BOR_MATERIAL_SCHEMA_KEY, BOR_PERMITTIVITY_ARRAYS, BOR_PERMITTIVITY_SLOTS, BOR_POLARIZATION
from .fem_em_base import TriangleEMPhysics


class FEMBORPhysics(MultiShiftResonances, WavelengthRerun, TriangleEMPhysics):
    """Resonances of a body of revolution on a fem.domain.TriangleDomain (x = r from the x_lo window edge = the axis,
    y = z): per azimuthal order of azimuthal_orders the n resonances nearest the wavelength (fem_bor, one assembly per
    solve); the selected one feeds the per-element state and fem_field (nodal values in the element degree)."""
    # BORPhysics' attribute set for the eigenfrequency study, placement and couplings (polarization 'bor', axisymmetric
    # ring weights, eigen_solve / selected_resonance for the resonance_table), minus every driven piece (sources,
    # monitors, ports, line-block factors: refused on triangles by validation).

    type_label = 'em_fdfd_bor'
    tensor_class = 'BORPhysics'
    boundary_hint = '; x_lo = the axis'
    state_fields = ('e_intensity', 'q_abs')
    permittivity_arrays = BOR_PERMITTIVITY_ARRAYS   # eps_r (E_phi), eps_xx (E_r), eps_yy (E_z)
    permittivity_slots = BOR_PERMITTIVITY_SLOTS
    material_names = BORRenderer.material_names
    renderer_field_infos = BORRenderer.field_infos
    normal_e, normal_h, tangential_h = ('er', 'ez'), ('hr', 'hz'), ('hphi',)
    size_remedy = FEM_BOR_SIZE_REMEDY

    def __init__(self, domain, boundary_config, wavelength=1.55e-6, azimuthal_order=0, azimuthal_orders=None,
                 eigen_solver=None, order=2):
        self._init_triangle(domain, boundary_config, BOR_POLARIZATION, BOR_MATERIAL_SCHEMA_KEY, order, eigen_solver)
        self.omega = self._omega_of(wavelength)
        axis_class(azimuthal_order)   # integer check
        self.azimuthal_order = int(azimuthal_order)
        self.azimuthal_orders = azimuthal_orders
        self.axisymmetric = True      # Session ring weights
        self.eigen_solve = None       # eigenfrequency.EigenSolve of the last solve_eigenfrequencies
        self.selected_resonance = None   # 1-based
        self._assembly = None         # fem_bor.FEMBORAssembly of the last eigen solve
        self._coefficients = None     # stacked [e; w] of the selected resonance
        self._selected_order = None
        self.quantum_features = []        # model.definition_quantum.QuantumFeatureRecord (feature apply order)
        self.loss_budget_request = None   # request_loss_budget (loss_budget, cavity_drive, quantum_readout)
        self._shapes = None           # (EigenSolve, its resonance_shape.ResonanceShapes)
        self._loss_budgets = {}       # {resonance number: resonance_budget.element_budget dict} of the last eigen solve

    @property
    def assembly(self):
        """fem_bor.FEMBORAssembly of the last eigen solve (None before one)."""
        return self._assembly

    @property
    def azimuthal_orders(self) -> tuple:
        """Orders the eigen-solve covers: the order list, else (azimuthal_order,)."""
        return self._azimuthal_orders or (self.azimuthal_order,)

    @azimuthal_orders.setter
    def azimuthal_orders(self, orders):
        self._azimuthal_orders = distinct_orders(orders, 'azimuthal_orders')

    # --- study hooks ---

    def solve_eigenfrequencies(self, n_resonances):
        """eigenfrequency study hook: up to n_resonances resonances nearest the wavelength setting per order of
        azimuthal_orders, all from one assembly (fem_bor) -> one EigenSolve (order by order), kept as eigen_solve."""
        start = time.perf_counter()
        self.eigen_solve = None
        self._loss_budgets = {}
        omega = self.omega
        materials = self._bor_materials(omega)
        layout = self._current_layout(materials.pec)
        issue = self._size_issue(layout)
        if issue is not None and issue[0] == 'error':
            raise ValueError(f'eigenfrequency solve: {issue[1]}')
        layout = self._layer_resolved(layout, bor_index(materials, self.mesh.n_elements), omega)
        assembly = FEMBORAssembly(layout, materials, omega)
        solves = [solve_fem_bor_resonances(assembly.system(order), n_resonances, eigen_solver=self.eigen_solver,
                                           shift_request=self.shift_request)
                  for order in self.azimuthal_orders]
        self.eigen_solve = merge_order_solves(solves, () if issue is None else (issue[1],))
        self.eigen_solve.info.update(n_elements=int(self.mesh.n_elements), order=self.order,
                                     assembly_seconds=assembly.assembly_seconds)
        self._assembly = assembly
        self.selected_resonance = self._coefficients = self._nodal = None
        self.host_factor_bytes = self.eigen_solve.info['factor_host_bytes']
        self.n_solves += 1
        self.last_solve_seconds = time.perf_counter() - start
        return self.eigen_solve

    def request_loss_budget(self, **unused):
        """Allow loss_budget(number) after the eigen solves; ValueError for ports or region labels (none here)."""
        if any(value for value in unused.values()):
            raise ValueError(f"em_fdfd_bor loss budget: {', '.join(sorted(unused))} not supported (no ports or "
                             'regions on em_fdfd_bor: the out-flow is all radiation)')
        self.loss_budget_request = {'ports': {}}

    def loss_budget(self, number):
        """solver_hooks.LossBudgetSolver: the resonance_budget dict (+ azimuthal_order) of resonance `number` (1-based,
        merged order) of the last eigen solve, from its field when first asked (a copy); ValueError before an eigen solve,
        without a requested budget, for a number not found or a lossy permeability."""
        if self.eigen_solve is None:
            raise ValueError("not solved yet: em_fdfd_bor loss budget needs an eigen solve (eigenfrequency or "
                             'quantum_noise study)')
        if self.loss_budget_request is None:
            raise ValueError('em_fdfd_bor: no loss budget was requested before the eigen solve (add a loss_budget '
                             'feature)')
        number, resonances = int(number), self.eigen_solve.resonances
        if not 1 <= number <= len(resonances):
            raise ValueError(f'loss budget: resonance {number} not found ({len(resonances)} resonance(s) solved)')
        if number not in self._loss_budgets:
            assembly, resonance = self._assembly, resonances[number - 1]
            if np.any(np.imag(assembly.mu[assembly.layout.nedelec.elements]) != 0.0):
                raise ValueError('em_fdfd_bor loss budget on triangles: a lossy permeability (mu_r, sigma_m) is not split '
                                 'off: remove it or use a tensor mesh')
            order = int(resonance.azimuthal_order)
            coefficients = resonance_coefficients(assembly.layout, order, resonance.field)
            stored, absorbed = window_electric_energy(assembly, coefficients, order)
            budget = element_budget(resonance.omega, stored, absorbed, assembly.omega, number,
                                    energy_constant=0.5 * EPS0 * ring_angle(order))
            mark_bound(budget, resonance)
            self.runtime_warnings.extend(budget['notes'])
            self._loss_budgets[number] = {**budget, 'azimuthal_order': order}
        return copy.deepcopy(self._loss_budgets[number])

    def resonance_shapes(self):
        """[resonance_shape.ResonanceShape] of every resonance of the last eigen solve, computed when first asked."""
        solve = self.eigen_solve
        if self._shapes is None or self._shapes[0] is not solve:
            self._shapes = solve, [element_shape(self._assembly, resonance) for resonance in solve.resonances]
        return self._shapes[1]

    def _forget_solves(self):
        self._coefficients = self._nodal = self._shapes = None
        self._loss_budgets = {}

    def mode_shape(self, resonance):
        """ModeShapeSolver hook: resonance_mode_shape of the last eigen solve."""
        return bor_triangle_shape(self._assembly, resonance)

    def select_resonance(self, number):
        """Show resonance `number` (1-based) of the last eigenfrequency solve in the per-element state and fem_field (H
        from the curl at the target omega)."""
        resonance = self.eigen_solve.resonances[number - 1]
        assembly = self._assembly
        self._selected_order = resonance.azimuthal_order
        self._coefficients = resonance_coefficients(assembly.layout, resonance.azimuthal_order, resonance.field)
        intensity, absorbed = element_means(assembly, self._coefficients, resonance.azimuthal_order)
        self._write_element_fields({'e_intensity': intensity, 'q_abs': absorbed})
        self.selected_resonance = number
        self.solved_omega = assembly.omega

    def selection_label(self):
        """'resonance k: m = <m>, lambda = ..., Q = ...' while a resonance is shown, else None."""
        return self._resonance_label()

    # --- TriangleEMPhysics hooks ---

    def _has_shown_field(self) -> bool:
        return self.selected_resonance is not None

    def _shown_nodal_fields(self, nodal_dofs) -> dict:
        fields = nodal_fields(self._assembly, self._coefficients, self._selected_order, nodal_dofs)
        return shown_phasor_fields(fields, ('er', 'ephi', 'ez'), ('hr', 'hphi', 'hz'))   # BORRenderer fields

    def _outline_materials(self) -> tuple:
        materials = self._assembly.materials
        return (np.stack([materials.component(name) for name in ('r', 'phi', 'z')], axis=1), materials.mu,
                materials.pec)

    def _last_unknowns(self):
        return None if self.eigen_solve is None else self.eigen_solve.info['n_unknowns']

    def _layout_unknowns(self, layout) -> int:
        return max(free.size for free in layout.free_by_class)   # the largest free set (one factor per axis class)

    def _build_layout(self, pec):
        return fem_bor_layout(self.mesh, self.order, self.boundary_config, pec)

    def _bor_materials(self, omega):
        """BORMaterials at omega: host complex128 per-element eps of the three components (permittivity array, sigma_e,
        poles) and mu (sigma_m), host bool PEC elements."""
        eps, mu, pec = self._element_materials(omega)
        return BORMaterials(eps=eps['eps_r'], mu=mu, pec=pec, eps_rr=eps['eps_xx'], eps_zz=eps['eps_yy'])
