"""Topology optimisation of a linear static FEM solid (triangles and tetrahedra; optimization study): the density
region that scales stiffness and mass of the drawn material, the objectives (compliance, mean displacement, p-norm von
Mises stress) and their gradient by at most one adjoint solve on the held stiffness factor. SolidDesign is the mixin of
solver_common.FEMSolidCommon; the features: definition_solid_design.py, the element passes: fem.element_work."""
# With rho_bar the filtered and projected density of an element (core.design_density), its material is the drawn one,
#   E = s(rho_bar) E0,   s = s_min + (1 - s_min) g,   g = rho^p (simp) or rho / (1 + q (1 - rho)) (ramp)
#   rho = m(rho_bar) rho0,  m = m_min + (1 - m_min) rho_bar
# nu and alpha stay, so the element's stiffness K_e and its thermal load scale with s, weight and applied body forces
# with m. Static state K u = F(rho_bar) on the free dofs, u = u_D on the held ones; total derivatives with the adjoint
# K lam = dq/du (0 on the held dofs):
#   dq = lam . (dF - dK u) + dq|explicit
#   compliance c = F . u - R . u_D (R = K u - F, the reactions) = 2 F . u - u . K u = -2 x potential energy, stationary
#   in u: dc = 2 u . dF - u . dK u without a solve, for forces, prescribed displacements and thermal loads alike. Under
#   given forces or displacements a stiffer solid always has the smaller c: F . u falls, and c = -u . K u of a given
#   displacement falls as the reaction rises. A thermal load or the own weight grows with the material (dF != 0): there
#   less material can be better.
# Every quantity is a sum over the elements, so the study gets dJ/d rho_bar per element (region.density_gradient applies
# the projection and the filter alone; the interpolation is in here). At low density simp leaves an element far more
# mass than stiffness (their ratio grows as rho^(1 - p) until s_min stops it): under its own weight such a region sags
# far more than any real part and misleads the optimiser; ramp keeps the ratio below 1 + q. Stress is that of the filled
# material at the element's strain, times rho_bar^(1/2) (the qp relaxation: an empty element carries no stress).
import math
from typing import NamedTuple

import numpy as np

from ...core.backend import to_host
from ...core.design_density import ElementDesignRegion
from ...fem.assembly import assemble_edge_load, assemble_load
from ...fem.assembly3d import assemble_lagrange_load_3d, assemble_point_load_3d
from ...fem.element_work import ElementWork
from ...fem.elasticity import material_matrix
from .fields import DESIGN_FIELD, DESIGN_FIELD_INFO
from .materials import (MODULUS_ARRAYS, STIFFNESS_TENSOR_ARRAYS, STIFFNESS_TENSOR_ARRAYS_3D, VISCOELASTIC_ARRAYS)
from .stress_measures import STRESS_COMPONENTS_2D, STRESS_COMPONENTS_3D

INTERPOLATIONS = ('simp', 'ramp')
QUANTITIES = ('compliance', 'displacement', 'von_mises')
MASS_FLOOR = 1e-9              # m_min: every element of the solid keeps a positive density, as its mass checks ask
STRESS_RELAXATION = 0.5        # exponent of the stress relaxation
STRESS_EXPONENT_MIN = 3.0      # below, d (rho^(1/2) sigma)^P / d rho is singular at rho = 0
_OWN_ROUTES = (*MODULUS_ARRAYS, *STIFFNESS_TENSOR_ARRAYS, *STIFFNESS_TENSOR_ARRAYS_3D, *VISCOELASTIC_ARRAYS)


def shown_design_fields(physics) -> dict:
    """{name: FieldInfo} a renderer of `physics` lists for its design regions."""
    return {DESIGN_FIELD: DESIGN_FIELD_INFO} if physics.design_regions else {}


class DesignSensitivity(NamedTuple):
    """What the optimization study reads: J and dJ/d rho_bar per mesh element under the name of the array it writes."""
    objective: float
    cell_gradients: dict


# ---- the density region ----
class SolidDesignRegion(ElementDesignRegion):
    """Design elements of a FEM solid: writes youngs_modulus and, where the material has one, rho of the drawn material
    scaled by the density (module header). The gradient it takes is dJ/d rho_bar."""

    def __init__(self, domain, mask, centres, volumes, *, interpolation='simp', penalty=3.0, void_stiffness=1e-6,
                 initial_density=0.5, filter_radius=0.0, projection_beta=0.0, projection_eta=0.5, material_cost=0.0,
                 objective_unit='1', extruded=False):
        if interpolation not in INTERPOLATIONS:
            raise ValueError(f"design region interpolation must be one of {', '.join(INTERPOLATIONS)}, got "
                             f'{interpolation!r}')
        penalty, void_stiffness = float(penalty), float(void_stiffness)
        lowest = 1.0 if interpolation == 'simp' else 0.0
        if not (math.isfinite(penalty) and penalty >= lowest):
            raise ValueError(f'design region penalty must be >= {lowest:g} for {interpolation}, got {penalty!r}')
        if not 0.0 < void_stiffness < 1.0:
            raise ValueError(f'design region void_stiffness must lie between 0 and 1, got {void_stiffness!r}')
        self.interpolation, self.stiffness_penalty, self.void_stiffness = interpolation, penalty, void_stiffness
        materials = domain.materials
        elements = np.flatnonzero(np.asarray(to_host(mask), dtype=bool).reshape(-1))
        self.drawn = {name: np.asarray(to_host(getattr(materials, name)), dtype=np.float64)[elements]
                      for name in ('youngs_modulus', 'rho')}
        if not self.drawn['rho'].any():
            del self.drawn['rho']
        super().__init__(domain, mask, tuple(self.drawn), centres, volumes, void_stiffness, 1.0, initial_density,
                         filter_radius, projection_beta, projection_eta, objective_unit=objective_unit,
                         bound_names=('void_stiffness', 'solid_stiffness'), material_cost=material_cost,
                         extruded=extruded)

    kept_arrays = ('youngs_modulus', 'rho')   # `drawn` is read once; nu and alpha are not scaled and may change

    def stiffness_scale(self) -> tuple:
        """(s, ds / d rho_bar) of the design elements at the current densities."""
        density, strength, span = self.physical_density(), self.stiffness_penalty, 1.0 - self.void_stiffness
        if self.interpolation == 'simp':
            slope = strength * density ** (strength - 1.0)
            return self.void_stiffness + span * density ** strength, span * slope
        bottom = 1.0 + strength * (1.0 - density)
        return self.void_stiffness + span * density / bottom, span * (1.0 + strength) / bottom ** 2

    def mass_scale(self) -> np.ndarray:
        """m of the design elements; dm / d rho_bar = 1 - MASS_FLOOR."""
        return MASS_FLOOR + (1.0 - MASS_FLOOR) * self.physical_density()

    def write(self):
        scales = {'youngs_modulus': self.stiffness_scale()[0], 'rho': self.mass_scale()}
        for name, drawn in self.drawn.items():
            self._materials.assign_window(name, self.box, self.box_mask, self._box_values(scales[name] * drawn))

    def density_gradient(self, eps_gradient):
        """dJ/d rho of a dJ/d rho_bar per design element."""
        return self.map.physical_gradient(self.density, eps_gradient)

    def eta_gradient(self, eps_gradient) -> float:
        return self.map.physical_eta_gradient(self.density, eps_gradient)

    def _is_solid(self, values):   # around the design: whatever is stiffer than its empty elements
        return values > 2.0 * self.void_stiffness * self.drawn['youngs_modulus'].max()


# ---- objectives ----
class SolidObjective:
    """One adjoint_objective feature: `weight` x a quantity of the static state (module header).

    compliance: c of the whole solid, times the thickness and `copies` (2 per mirror plane: the unfolded solid).
    displacement: the mean of component `component` over `where`, either ('nodes', mesh nodes), ('edges', mesh edges),
    ('points', (elements, reference points)) or ('elements', bool mask): the drawn part's.
    von_mises: (mean over the volume of `where` (None: every solid element) of (r sigma)^P)^(1/P), r = rho_bar^(1/2),
    sigma at the element centres: near the largest stress from below, nearer as P = `exponent` grows."""

    def __init__(self, name, quantity, weight=-1.0, component=0, where=None, exponent=8.0, copies=1):
        if quantity not in QUANTITIES:
            raise ValueError(f"adjoint_objective '{name}': quantity must be one of {', '.join(QUANTITIES)}, got "
                             f'{quantity!r}')
        if not math.isfinite(float(weight)):
            raise ValueError(f"adjoint_objective '{name}': weight must be finite, got {weight!r}")
        if quantity == 'displacement' and where is None:
            raise ValueError(f"adjoint_objective '{name}': a displacement needs a place to be averaged over")
        if quantity == 'von_mises' and not float(exponent) >= STRESS_EXPONENT_MIN:
            raise ValueError(f"adjoint_objective '{name}': the exponent of a stress must be at least "
                             f'{STRESS_EXPONENT_MIN:g}, got {exponent!r}')
        self.name, self.quantity, self.weight = str(name), quantity, float(weight)
        self.component, self.where, self.exponent = int(component), where, float(exponent)
        self.copies = int(copies)
        self.unit = '1'         # set by the solid (add_design_objective)
        self.history = []       # the quantity after every solve_design

    # displacement
    def mean_weights(self, dofs, solid, axisymmetric) -> np.ndarray:
        """(n_dofs,) weights of the mean over `where` on the solid's scalar dof map (sum 1)."""
        kind, place = self.where
        if kind == 'nodes':
            nodes = np.unique(np.asarray(place, dtype=np.int64))
            rows = np.minimum(np.searchsorted(dofs.global_ids, nodes), dofs.n_dofs - 1)
            if not np.array_equal(np.asarray(dofs.global_ids)[rows], nodes):
                raise ValueError(f"adjoint_objective '{self.name}': a selected point is not on the solid")
            weights = np.zeros(dofs.n_dofs)
            weights[rows] = 1.0
        elif kind == 'edges':
            weights = assemble_edge_load(dofs, np.asarray(place, dtype=np.int64), 1.0, axisymmetric=axisymmetric)
        elif kind == 'points':
            elements, reference = place
            if not solid[elements].all():
                raise ValueError(f"adjoint_objective '{self.name}': a selected point is not inside the solid (on a "
                                 'surface: move it slightly into the solid)')
            weights = assemble_point_load_3d(dofs, elements, reference, 1.0)
        else:
            inside = np.asarray(place, dtype=bool) & solid
            weights = (assemble_lagrange_load_3d(dofs, 1.0, elements=inside) if dofs.mesh.points.shape[1] == 3
                       else assemble_load(dofs, inside.astype(np.float64), axisymmetric=axisymmetric))
        total = float(weights.sum())
        if not total > 0.0:
            raise ValueError(f"adjoint_objective '{self.name}': the selected place has no part of the solid")
        return weights / total

    # stress
    def stress_norm(self, stress, relaxation, volumes) -> tuple:
        """(value, dvalue/d stress (m, components), dvalue/d relaxation (m,)) of element stresses (m, components: three
        normal ones first), relaxation factors and volumes."""
        first, second, third = stress[:, 0], stress[:, 1], stress[:, 2]
        shears = stress[:, 3:]
        measure = np.sqrt(0.5 * ((first - second) ** 2 + (second - third) ** 2 + (third - first) ** 2)
                          + 3.0 * np.sum(shears ** 2, axis=1))
        relaxed = relaxation * measure
        largest = float(relaxed.max())
        if not largest > 0.0:
            return 0.0, np.zeros_like(stress), np.zeros_like(measure)
        share = volumes / volumes.sum()
        ratio = relaxed / largest
        total = float(np.sum(share * ratio ** self.exponent))
        by_relaxed = total ** (1.0 / self.exponent - 1.0) * share * ratio ** (self.exponent - 1.0)
        trace = first + second + third
        by_stress = np.concatenate([1.5 * stress[:, :3] - 0.5 * trace[:, None], 3.0 * shears], axis=1)
        factor = np.divide(by_relaxed * relaxation, measure, out=np.zeros_like(measure), where=measure > 0.0)
        return largest * total ** (1.0 / self.exponent), factor[:, None] * by_stress, by_relaxed * measure


# ---- the solid's side ----
class SolidDesign:
    """Mixin of the FEM solids: design_regions and design_objectives of their features, the design's factor on the body
    forces, and solver_hooks.DesignAdjointSolver (solve_design, eps_sensitivity)."""

    design_regions = ()
    design_objectives = ()
    _drawn_body_force = None       # (n_elements, d) body force of the drawn solid in the last load assembly
    _design_sensitivity = None
    _shown_density = None          # design_density of a restored solution, None: that of the regions

    def _init_design(self) -> None:
        self.design_regions, self.design_objectives, self._shown_density = [], [], None
        self._drawn_body_force = self._design_sensitivity = None

    # ---- features ----
    def add_design_region(self, mask, **settings) -> SolidDesignRegion:
        """Density design region on the elements of a build mask (window elements); settings: SolidDesignRegion. The
        elements must be solid as drawn, with youngs_modulus / poisson_ratio."""
        elements = self._element_mask(mask, 'design region')
        self._check_design_material(elements)
        mesh = self.domain.mesh
        region = SolidDesignRegion(self.domain, elements, mesh.centroids(), self._design_volumes(),
                                   objective_unit=self.objective_unit, **settings)
        if any(region.overlaps(other) for other in self.design_regions):
            raise ValueError(f'{self._label()}: design regions of one solid must not share elements')
        self.design_regions.append(region)
        region.write()
        self.materials_changed(region.array_names)
        return region

    def add_design_objective(self, objective) -> SolidObjective:
        if any(other.name == objective.name for other in self.design_objectives):
            raise ValueError(f"{self._label()}: repeated objective name '{objective.name}'")
        depth_unit = 'J/m' if self._duffing_depth()[1] else 'J'
        objective.unit = {'compliance': depth_unit, 'displacement': 'm', 'von_mises': 'Pa'}[objective.quantity]
        self.design_objectives.append(objective)
        for region in self.design_regions:
            region.objective_unit = self.objective_unit
        return objective

    def _check_design_material(self, elements) -> None:
        if not elements.any():
            raise ValueError(f'{self._label()}: the design region selects no element of the window')
        materials = self.domain.materials
        void = elements & ~(np.asarray(to_host(materials.youngs_modulus)) > 0.0)
        names = set(materials.property_names())
        for name in _OWN_ROUTES:   # another stiffness than E / nu
            if name in names:
                values = np.asarray(to_host(getattr(materials, name)))[elements]
                if np.any(np.isfinite(values) & (values != 0.0)):
                    raise ValueError(f'{self._label()}: the design region has a material with {name}: a design scales '
                                     'youngs_modulus, so give its material youngs_modulus and poisson_ratio only')
        if void.any():
            raise ValueError(f'{self._label()}: {int(void.sum())} of {int(elements.sum())} elements of the design '
                             'region have no youngs_modulus: draw the whole design area as the solid material (the '
                             'density removes it), not as a void')

    def _design_volumes(self) -> np.ndarray:
        """Element volumes: areas per metre of depth, ring volumes, 3D volumes."""
        mesh = self.domain.mesh
        if mesh.points.shape[1] == 3:
            return mesh.volumes()
        areas = np.asarray(mesh.areas(), dtype=np.float64)
        return areas * (2.0 * math.pi * mesh.centroids()[:, 0]) if self._axisymmetric else areas

    @property
    def objective_unit(self) -> str:
        """Unit of J; '1' (a plain weighted sum) when the objectives have different ones."""
        units = {objective.unit for objective in self.design_objectives if objective.weight != 0.0}
        return units.pop() if len(units) == 1 else '1'

    def design_density(self) -> np.ndarray:
        """Host float32 (n_elements,) rho_bar of the shown solution (a restored one keeps its own), 0 off the design
        regions."""
        return self._region_density() if self._shown_density is None else self._shown_density

    def _restore_design_density(self, density) -> None:
        """Show the density of a solution_state; the regions, the design variables of a running study, stay. The live
        state restored: the regions are read again, so a later design shows itself."""
        self._shown_density = None if np.array_equal(density, self._region_density()) else density.copy()

    def _region_density(self) -> np.ndarray:
        density = np.zeros(self.domain.n_elements, dtype=np.float32)
        for region in self.design_regions:
            density[region.elements] = region.physical_density()
        return density

    def _designed_body_force(self, body) -> np.ndarray:
        """The body force (n_elements, d) of the drawn solid as the design carries it (hook of _external_load)."""
        if not self.design_regions:
            return body
        self._drawn_body_force = body
        factor = np.ones(len(body))
        for region in self.design_regions:
            factor[region.elements] = region.mass_scale()
        return body * factor[:, None]

    # ---- solver_hooks.DesignAdjointSolver ----
    def solve_design(self) -> None:
        """The static state of the written design, the objectives and dJ/d rho_bar."""
        self._design_sensitivity = self._shown_density = None
        self._refuse_design()
        self.step(0.0, math.inf)
        if self.system.load is None or self.system.residual is not None:
            raise RuntimeError(f'{self._label()}: the design gradient needs a linear static solve')
        self._design_sensitivity = self._design_gradient()

    def eps_sensitivity(self) -> DesignSensitivity:
        if self._design_sensitivity is None:
            raise ValueError(f'{self._label()}: no design solve yet (the optimization study computes the gradient)')
        return self._design_sensitivity

    def _refuse_design(self) -> None:
        """ValueError for anything on the solid that is not the linear static state the gradient differentiates (the
        features and settings: the allow-list of definition_solid_design)."""
        if self.design_objectives and not self.design_regions:
            raise ValueError(f'{self._label()}: an adjoint_objective without a design_region on the same solid')
        system = self.system
        refused = [text for text, on in (
            ('geometric_nonlinearity', self.geometric_nonlinearity), ('stress_stiffening', self.stress_stiffening),
            ('piezoelectric', self.piezoelectric), ('an elastic PML', bool(self.pml_faces)),
            ('formulation mixed', self.formulation != 'displacement'), ('periodic axes', any(self.periodic)),
            ('time integration with inertia', self.dynamic),
            ('azimuthal_order > 0', bool(getattr(self, 'azimuthal_order', 0))),
            ('guided modes', getattr(self, 'guided', False)),
            ('generalized plane strain', getattr(self, 'out_of_plane', '') == 'generalized_plane_strain'),
            ('an electrostatic_transducer', self.electrostatic_bias is not None),
            ('process steps', self.process_steps is not None), ('cracks', bool(getattr(self, 'cracks', ()))),
            ('an effective cell', getattr(self, 'effective_cell', None) is not None),
            ('rigid connectors', bool(system.connectors)), ('interface layers', system.interface_split is not None),
            ('gas films', bool(self.squeeze_films)), ('a coupled traction', self._coupled_traction is not None),
            ('a coupled time stepper', self.transient_coupling is not None),
            ('an initial stress', self._initial_stress() is not None), ('a swelling strain',
                                                                        self._swelling() is not None)) if on]
        if refused:
            raise ValueError(f"{self._label()}: an optimization of the solid does not take {', '.join(refused)}: its "
                             'gradient is that of the linear static state')

    def _design_scales(self) -> tuple:
        """(bool design elements, s, ds, rho_bar, m) per mesh element (s = m = 1, ds = 0 off the design)."""
        count = self.domain.n_elements
        inside, slopes = np.zeros(count, dtype=bool), np.zeros(count)
        stiffness, density, mass = np.ones(count), np.ones(count), np.ones(count)
        for region in self.design_regions:
            inside[region.elements] = True
            stiffness[region.elements], slopes[region.elements] = region.stiffness_scale()
            density[region.elements] = region.physical_density()
            mass[region.elements] = region.mass_scale()
        return inside, stiffness, slopes, density, mass

    def _design_gradient(self) -> DesignSensitivity:
        system = self.system
        three = self.domain.mesh.points.shape[1] == 3
        dofs = system.full if three else system.dofs
        axisymmetric = not three and self._axisymmetric
        shift = np.asarray(system.unknown, dtype=np.float64).reshape(-1)
        inside, stiffness, slopes, density, mass = self._design_scales()
        by_stiffness, by_load = np.zeros_like(shift), np.zeros_like(shift)   # z of -u . dK z and of z . dF
        cotangent, explicit = np.zeros_like(shift), np.zeros(len(inside))
        total = 0.0
        for objective in self.design_objectives:
            if objective.quantity == 'compliance':
                scale = self._duffing_depth()[0] * objective.copies
                reaction = system._static_matrix() @ shift - system.load
                value = scale * float(system.load @ shift - reaction @ shift)
                by_stiffness += objective.weight * scale * shift
                by_load += 2.0 * objective.weight * scale * shift
            elif objective.quantity == 'displacement':
                weights = objective.mean_weights(dofs, self._solid, axisymmetric)
                components = 3 if three else 2
                value = float(weights @ shift[objective.component::components])
                cotangent[objective.component::components] += objective.weight * weights
            else:
                value = self._stress_objective(objective, dofs, axisymmetric, shift, stiffness, density, cotangent,
                                               explicit)
            objective.history.append(value)
            total += objective.weight * value
        if cotangent.any():
            adjoint = system.solve_homogeneous(cotangent).reshape(-1)
            by_stiffness += adjoint
            by_load += adjoint
        gradient = np.where(inside, explicit, 0.0)
        if inside.any() and by_load.any():
            work = ElementWork(dofs, inside, axisymmetric)
            relative = slopes / stiffness   # the arrays hold s x the drawn values
            if three:
                def material(elements):
                    return self._stiffness[elements]
                thermal = np.where(self._solid[:, None], self._free_stress(), 0.0)
            else:
                def material(elements):
                    return material_matrix(self._coefficients, elements, axisymmetric)
                thermal = self._thermal_rows()
            gradient -= relative * work.stiffness(material, shift, by_stiffness)
            if thermal.any():
                gradient += relative * work.stress(thermal, by_load)
            if self._drawn_body_force is not None and self._drawn_body_force.any():
                gradient += (1.0 - MASS_FLOOR) * work.body(self._drawn_body_force, by_load)
            if self.inertial_loads is not None:   # their nodal force: -M a
                drawn = self._solid_density('the weight of a design') / mass
                gradient -= (1.0 - MASS_FLOOR) * work.mass(drawn, self.inertial_loads.nodal_acceleration(), by_load)
        return DesignSensitivity(total, {'youngs_modulus': gradient})

    def _stress_objective(self, objective, dofs, axisymmetric, shift, stiffness, density, cotangent, explicit) -> float:
        """Value of a von_mises objective; adds weight x d/du to cotangent and weight x d/d rho_bar at fixed u to
        explicit."""
        chosen = self._solid & self._window_elements
        if objective.where is not None:
            chosen = chosen & np.asarray(objective.where[1], dtype=bool)
        if not chosen.any():
            raise ValueError(f"{self._label()}: adjoint_objective '{objective.name}': the selected domains hold no "
                             'part of the solid')
        names = STRESS_COMPONENTS_3D if self.domain.mesh.points.shape[1] == 3 else STRESS_COMPONENTS_2D
        elements = np.flatnonzero(chosen)
        work = ElementWork(dofs, chosen, axisymmetric)
        strains = work.centre_strains(shift)[elements]
        rows = strains.shape[1]
        outputs = self._point_outputs(elements, strains[:, None, :], True)
        units = self._point_outputs(elements, np.broadcast_to(np.eye(rows), (elements.size, rows, rows)), False)
        solid = 1.0 / stiffness[elements]   # back to the drawn material
        stress = np.stack([np.broadcast_to(outputs[name], (elements.size, 1))[:, 0] for name in names], axis=1)
        by_strain = np.stack([np.broadcast_to(units[name], (elements.size, rows)) for name in names], axis=1)
        relaxation = density[elements] ** STRESS_RELAXATION
        value, by_stress, by_relaxation = objective.stress_norm(stress * solid[:, None], relaxation,
                                                                self._design_volumes()[elements])
        back = np.zeros((len(stiffness), rows))
        back[elements] = np.einsum('mc,mck->mk', by_stress, by_strain) * solid[:, None]
        cotangent += objective.weight * work.centre_strains_transposed(back)
        slope = np.divide(STRESS_RELAXATION * relaxation, density[elements], out=np.zeros(elements.size),
                          where=density[elements] > 0.0)
        explicit[elements] += objective.weight * by_relaxation * slope
        return value
