"""Adjoint sensitivity of the steady DiffusionSystem physics (heat, electric currents, electrostatics) on 2D tensor
windows: cell objectives (mean or p-norm of the unknown over a mask), one solve of the symmetric eliminated system for
the adjoint and dJ/dc_xx, dJ/dc_yy per cell; DiffusionDesignMixin wires design regions (core.design_density) and
objectives into a DiffusionPhysicsBase subclass for the optimization study (model.study_optimization)."""
# Derivation. The free rows solve R(u, c) = A(c) u - b(c) - s = 0 (fixed cells eliminated, u holding their values):
# A from the interior face conductances g_f(c) (fv_diffusion_3d._series_link) and the outer Dirichlet / Robin face
# conductances g_b(c_b), b = sum_b g_b u_ext (u_ext = value or external - reference), s the sources (c-free). For J(u):
# dJ/dc = -lam^T dR/dc with A_solve lam = D_free dJ/du (A_solve is symmetric: the forward PCG / Cholesky serves; lam =
# 0 on fixed cells), and
#   lam^T dR/dc_k = sum_f dg_f/dc_k (lam_l - lam_u)(u_l - u_u) + sum_b dg_b/dc_k lam_b (u_b - u_ext).
# Every interior conductance is a series link whose partials need no formula of their own: g = 2 c_l c_u A / (L_l c_u +
# L_u c_l) gives dg/dc_l = g s_l / c_l and dg/dc_u = g (1 - s_l) / c_u with s_l = L_l c_u / (L_l c_u + L_u c_l) the
# lower half cell's share of the face resistance (fv_diffusion_3d.face_lower_shares); a held-free face (also with a
# located held wall) is linear in the free cell's c, which the shares encode (s_l = 0 / 1); apertures only scale A.
# Dirichlet faces are linear in c_b (dg/dc_b = g / c_b); Robin g = h 2 f c A / (2 f c + h L) gives dg/dc_b =
# g h L / (c_b (2 f c_b + h L)). A phi wrap is one more series link (its share is face_lower_shares' last entry). The
# c_xy cross term, losses, capacity and Neumann fluxes do not depend on c_xx / c_yy. Not covered (the owners refuse
# them): an azimuthal order m != 0 (c_xx on the diagonal), 3D windows, polar windows (the design filter measures
# logical distances), nonlinear loops (radiation, electrolyte Newton), driven terminals. A cell with c = 0 gets
# gradient 0 (design minima are kept > 0).
import math
from dataclasses import dataclass

import numpy as np

from .backend import array_module_of
from .design_density import DesignRegion, paint_regions
from .fv_diffusion_3d import FACE_AXIS_3D, face_lower_shares

OBJECTIVE_QUANTITIES = ('mean', 'p_norm')
_LOWER, _UPPER = slice(None, -1), slice(1, None)


def _cut(axis, part):
    """Index tuple taking `part` along axis of a 2D window array."""
    return (slice(None),) * axis + (part,)


@dataclass(frozen=True, eq=False)
class DiffusionSensitivity:
    """Adjoint gradient of J = sum weight * value over the cell objectives at one solve (the optimization study's
    eps_sensitivity record): cell_gradients maps each designed material array to a float64 full-grid dJ/d value per
    cell (run backend; 0 outside the window)."""
    objective: float
    cell_gradients: dict


class CellObjective:
    """One adjoint_objective of a diffusion physics: weight times the volume-weighted mean (offset added: T = T0 +
    rise) or p-norm mean (|u - reference|, a smooth maximum as p grows) of the unknown over a window mask; values
    recorded per optimization evaluation; weights follow the system's current cell volumes (cut-cell fractions)."""

    def __init__(self, mask_window, cell_volume, quantity, weight=1.0, exponent=8.0, offset=0.0, unit=''):
        if quantity not in OBJECTIVE_QUANTITIES:
            raise ValueError(f"objective quantity must be one of {', '.join(OBJECTIVE_QUANTITIES)}, got {quantity!r}")
        weight, exponent = float(weight), float(exponent)
        if not math.isfinite(weight):
            raise ValueError(f'objective weight must be finite, got {weight!r}')
        if quantity == 'p_norm' and not (math.isfinite(exponent) and exponent >= 1.0):
            raise ValueError(f'objective exponent must be finite and >= 1, got {exponent!r}')
        self._mask_window = mask_window
        self._volume_source = None
        self.weights = None   # float64 window array, sums to 1 over the mask
        self.use_volumes(cell_volume)
        self.quantity = quantity
        self.weight = weight
        self.exponent = exponent
        self.offset = float(offset) if quantity == 'mean' else 0.0
        self.unit = str(unit)
        self.history = []   # value per recorded evaluation (solve_design)

    def use_volumes(self, cell_volume) -> None:
        """Weights from these cell volumes (window array) unless they are the ones in use (identity: the system
        replaces cell_area when cut-cell volume fractions change); one sync when recomputed."""
        if cell_volume is self._volume_source:
            return
        volumes = cell_volume.astype(np.float64) * self._mask_window
        total = float(volumes.sum())
        if not total > 0.0:
            raise ValueError('objective selects no window cell of non-zero area (volume)')
        self.weights = volumes / total
        self._volume_source = cell_volume

    def evaluate(self, unknown):
        """(value [unit], dvalue/du float64 window array) of a float64 window unknown (u - reference); one sync."""
        if self.quantity == 'mean':
            return float((self.weights * unknown).sum()) + self.offset, self.weights
        magnitude = abs(unknown) * (self.weights > 0)
        largest = float(magnitude.max())
        if largest == 0.0:   # the p-norm is not differentiable at u = 0: its subgradient 0
            return 0.0, self.weights * 0.0
        ratio = magnitude / largest
        power_mean = float((self.weights * ratio ** self.exponent).sum())
        value = largest * power_mean ** (1.0 / self.exponent)
        sign = array_module_of(unknown).sign(unknown)
        cotangent = self.weights * ratio ** (self.exponent - 1.0) * sign * power_mean ** (1.0 / self.exponent - 1.0)
        return value, cotangent


def coefficient_gradients(system, bcs, adjoint, unknown):
    """(dJ/dc_xx, dJ/dc_yy) float64 window arrays = -lam^T dR/dc of the system's last assembly (module header) for a
    float64 window adjoint lam (0 on fixed cells) and unknown u (u - reference, fixed values included)."""
    if system.dimensions != 2:
        raise NotImplementedError(f'{system.label()}: the adjoint gradient covers 2D windows only')
    if system.azimuthal_order:
        raise NotImplementedError(f'{system.label()}: the adjoint gradient does not cover an azimuthal order m != 0')
    if system.operator_dirty or system.face_terms is None:
        raise RuntimeError(f'{system.label()}: the adjoint gradient reads the last assembly, which is missing or stale')
    xp = system.xp
    coefficients = tuple(xp.asarray(array, dtype=np.float64)
                         for array in (system.assembled_c_xx, system.assembled_c_yy))
    geometry = system.face_geometry
    shares = face_lower_shares(coefficients, geometry, system.held_mask())
    gradients = [xp.zeros(coefficients[0].shape, dtype=np.float64) for _ in range(2)]

    def add_link(target, cells_lower, cells_upper, conductance, share, product):
        """Partials of one series link (per face) onto its two cells."""
        c_lower, c_upper = coefficients[target][cells_lower], coefficients[target][cells_upper]
        flow = conductance.astype(np.float64) * product
        gradients[target][cells_lower] += xp.where(c_lower > 0, flow * share / xp.where(c_lower > 0, c_lower, 1.0),
                                                   0.0)
        gradients[target][cells_upper] += xp.where(c_upper > 0,
                                                   flow * (1.0 - share) / xp.where(c_upper > 0, c_upper, 1.0), 0.0)

    for axis in range(2):
        lower, upper = _cut(axis, _LOWER), _cut(axis, _UPPER)
        product = (adjoint[lower] - adjoint[upper]) * (unknown[lower] - unknown[upper])
        add_link(axis, lower, upper, system.face_conductances[axis], shares[axis], product)
    if system.wrap_conductance is not None:   # g (u_last - s u_first)(lam_last - s lam_first) on the y wrap
        sign = float(geometry.wrap_sign)
        last, first = (slice(None), -1), (slice(None), 0)
        product = (adjoint[last] - sign * adjoint[first]) * (unknown[last] - sign * unknown[first])
        add_link(1, last, first, system.wrap_conductance, shares[-1], product)
    reference = system.assembled_reference
    for face, (cells, conductance, _) in system.face_terms.items():
        bc = getattr(bcs, face)
        if bc.kind == 'neumann':
            continue
        axis = FACE_AXIS_3D[face]
        c_boundary = coefficients[axis][cells]
        outside = (bc.value if bc.kind == 'dirichlet' else bc.external) - reference
        flow = conductance.astype(np.float64) * adjoint[cells] * (unknown[cells] - outside)
        safe = xp.where(c_boundary > 0, c_boundary, 1.0)
        if bc.kind == 'dirichlet':
            factor = 1.0 / safe
        else:   # robin
            normal_width = geometry.length[axis][_cut(axis, cells[axis])].astype(np.float64)
            resistance = bc.h * normal_width
            factor = resistance / (safe * (bc.conductance_factor * 2.0 * safe + resistance))
        gradients[axis][cells] += xp.where(c_boundary > 0, flow * factor, 0.0)
    return -gradients[0], -gradients[1]


class DiffusionDesignMixin:
    """Design regions, cell objectives and the optimization hooks (DesignAdjointSolver: design_regions, solve_design,
    eps_sensitivity) of a DiffusionPhysicsBase subclass. The owner calls _init_design() in its constructor and defines
    _design_arrays() (the xx / yy material arrays the coefficients come from), _design_coefficient_scale (coefficient
    = scale x array value), _design_value_offset (added to mean objectives), objective_unit, _design_refusal() (None or
    why the current state has no linear adjoint) and _solve_design_state() (the stationary solve)."""

    objective_unit = ''
    _design_coefficient_scale = 1.0

    def _init_design(self):
        self.design_regions = []      # core.design_density.DesignRegion (optimization study)
        self.design_objectives = []   # CellObjective
        self._adjoint_buffers = None   # (rhs, solution) flat solve-dtype arrays, kept (pcg graphs key on pointers)

    @property
    def _design_value_offset(self):
        return 0.0

    def _design_arrays(self):
        raise NotImplementedError

    def _design_refusal(self):
        return None

    def _solve_design_state(self):
        self.step(0.0, math.inf)

    def _require_design_window(self, label):
        """ValueError unless the physics runs on a 2D Cartesian tensor window at azimuthal order 0."""
        system = self.system
        coordinates = getattr(self.domain, 'coordinates', None)
        if system.dimensions != 2 or (coordinates is not None and coordinates.polar) or system.azimuthal_order:
            raise ValueError(f'{system.label()}: a {label} needs a 2D Cartesian (planar or (r, z) axisymmetric) tensor '
                             'mesh at azimuthal order 0')

    def add_design_region(self, mask, value_min, value_max, initial_density=0.5, filter_radius=0.0,
                          projection_beta=0.0, projection_eta=0.5, penalty=3.0, material_cost=0.0):
        """Density design region on a bool full-grid mask writing value_min + rho_bar^penalty (value_max - value_min)
        into both in-plane coefficient arrays (both bounds > 0: a zero coefficient has no gradient and moves the anchor
        pattern), J charged material_cost per unit fill fraction; returns the DesignRegion."""
        self._require_design_window('design region')
        value_min, value_max = float(value_min), float(value_max)
        if not (value_min > 0.0 and value_max > 0.0 and math.isfinite(value_min) and math.isfinite(value_max)):
            raise ValueError(f'{self.system.label()}: design region bounds must be finite and > 0, got '
                             f'{value_min!r}, {value_max!r}')
        arrays = tuple(self._design_arrays())
        system = self.system
        region = DesignRegion(self.domain, mask, arrays, value_min, value_max, initial_density, filter_radius,
                              projection_beta, projection_eta, objective_unit=self.objective_unit, penalty=penalty,
                              bound_names=('value_min', 'value_max'), material_cost=material_cost,
                              cell_volumes=system.geometric_cell_area if system.axisymmetric else None)
        for other in self.design_regions:
            if region.overlaps(other):
                raise ValueError(f'{self.system.label()}: design regions of one physics must not share cells')
        self.design_regions.append(region)
        region.write()
        self.materials_changed(arrays)
        return region

    def add_design_objective(self, mask, quantity, weight=1.0, exponent=8.0):
        """Cell objective on a bool full-grid mask (window cells count); returns the CellObjective."""
        self._require_design_window('objective')
        system = self.system
        mask_window = system.window_mask(mask, 'objective')
        objective = CellObjective(mask_window, system.cell_area, quantity, weight, exponent,
                                  offset=self._design_value_offset, unit=self.objective_unit)
        self.design_objectives.append(objective)
        return objective

    def design_density(self):
        """float32 window array of rho_bar of every design region (0 elsewhere)."""
        domain = self.domain
        return paint_regions(self.design_regions, tuple(domain.materials.shape), self.xp)[self.window]

    def solve_design(self):
        """optimization study (DesignAdjointSolver): the stationary solve of the written design; every objective
        records its value."""
        refusal = self._design_refusal()
        if refusal:
            raise ValueError(f'{self.system.label()}: {refusal}')
        self._solve_design_state()
        unknown = self.system.unknown2d.astype(np.float64)
        for objective in self.design_objectives:
            objective.use_volumes(self.system.cell_area)
            objective.history.append(objective.evaluate(unknown)[0])

    def objective_values(self):
        """[(objective, value)] of the current solution (one sync each)."""
        unknown = self.system.unknown2d.astype(np.float64)
        for objective in self.design_objectives:
            objective.use_volumes(self.system.cell_area)
        return [(objective, objective.evaluate(unknown)[0]) for objective in self.design_objectives]

    def _adjoint_solve(self, cotangent):
        """float64 window lam of A_solve lam = D_free cotangent on the forward system (kept buffers)."""
        system = self.system
        xp = self.xp
        n_window = int(np.prod(system.window_shape))
        if self._adjoint_buffers is None:
            self._adjoint_buffers = (xp.zeros(n_window, dtype=system.dtype), xp.zeros(n_window, dtype=system.dtype))
        rhs, solution = self._adjoint_buffers
        xp.copyto(rhs, (system.free * cotangent).ravel(), casting='same_kind')
        solution.fill(0.0)
        converged = system.linear_solver.solve(rhs, solution, 'rhs')
        if converged is False or system.last_converged is False:
            raise RuntimeError(f'{system.label()}: the adjoint solve did not converge ({system.last_warning}): '
                               'raise the linear solver max_iterations or use a direct linear solver')
        return solution.reshape(system.window_shape).astype(np.float64)

    def eps_sensitivity(self):
        """DiffusionSensitivity of the solved state: J = sum weight * value and dJ/d array of the designed arrays
        (one adjoint solve; J = 0 and no gradient without an objective)."""
        objectives = self.design_objectives
        if not objectives:
            return DiffusionSensitivity(0.0, {})
        system = self.system
        xp = self.xp
        unknown = system.unknown2d.astype(np.float64)
        total = 0.0
        cotangent = xp.zeros(system.window_shape, dtype=np.float64)
        for objective in objectives:
            objective.use_volumes(system.cell_area)
            value, partial = objective.evaluate(unknown)
            total += objective.weight * value
            cotangent += objective.weight * partial
        adjoint = self._adjoint_solve(cotangent)
        gradient_xx, gradient_yy = coefficient_gradients(system, self.bcs, adjoint, unknown)
        scale = float(self._design_coefficient_scale)
        names = tuple(self._design_arrays())
        cell_gradients = {}
        for name, gradient in zip(names, (gradient_xx, gradient_yy)):
            full = xp.zeros(tuple(self.domain.materials.shape), dtype=np.float64)
            full[self.window] = scale * gradient
            cell_gradients[name] = full
        return DiffusionSensitivity(total, cell_gradients)


def design_objective_result(objective) -> dict:
    """'xy' result of a CellObjective versus solve (1-based; every solve_design: line-search trials and robust
    scenarios included): series value [unit] and weighted; without a recorded solve one NaN point at 0 with a note."""
    history = objective.history
    note = '' if history else 'no solve recorded: only an optimization study records the objective'
    values = np.asarray(history if history else [float('nan')], dtype=np.float64)
    x = np.arange(1, values.size + 1, dtype=np.float64) if history else np.zeros(1)
    return {'kind': 'xy', 'x': x, 'x_label': 'Solve', 'x_unit': '1', 'y_label': 'Objective',
            'series': {'value': values, 'weighted': objective.weight * values},
            'series_units': {'value': objective.unit, 'weighted': objective.unit},
            'quantity': objective.quantity, 'weight': objective.weight, 'exponent': objective.exponent, 'note': note}
