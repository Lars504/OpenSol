"""Heat in a solid that oscillates at one frequency: (K + j omega C) theta = load on the operator of a heat physics on
triangles in (r, z) or on tetrahedra (HarmonicHeat), the same for a solid of one temperature (LumpedSolid), the map
between the solid and a film on its surface, and HeatForce, what absorbed light does to a wave through heat."""
# exp(+j omega t). theta [K] is the complex amplitude of the change of T about the steady state, load [W] that of the
# absorbed heat. Held faces and regions have theta = 0 and convective faces lose h theta: both are sinks.
#
# Measure. Rows and columns are those of thermal_network.ThermalSystem (free unknowns; held ones are eliminated, so
# `held` is False throughout) x its ring_measure: whole rings of (r, z), as the weights of a film space on an outline.
# MIRROR PLANES: the matrices are of the DRAWN part, as those of a film space. A heat density [W/m^3] therefore gives
# the same temperature with and without the planes, and a total [W] or [J/K] (load.sum(), balance) is of the drawn
# part: the whole device has 2 per plane times as much.
#
# Azimuthal order m >= 1 (azimuthal_order, triangles): theta = amplitude of exp(-+ j m phi), on the assembled triangles
# of an order-0 heat physics: + int m^2 k_rr / r^2 theta theta* dV (k along phi is that along r, as in fv_diffusion),
# and theta = 0 on the axis. Loads and film are amplitudes of the same order with the same measure 2 pi r, that of a
# film space of any order. In depth the ripple falls as exp(-q z), q^2 = (m / r)^2 + j omega rho cp / k, so high orders
# need elements below r / m under the film (`messages`). The other parts of the ripple always cool it: no cold place
# needed.
#
# Operator. The one of the solved steady state: k at the local steady temperature, radiation with its slope 4 eps sigma
# T^3. Left out: the change of k (and of a contact resistance R(T)) with theta, a term k'(T) theta grad T of about
# n x (steady rise / T) of the flux for k ~ T^n; `messages` says when that counts.
#
# Film. A film space (superfluid.space, not imported: only its attributes are read) has its own nodes on the facets of
# the solid; `surface` gives P with P theta = temperature of the solid under each film dof. A conductance G between both
# puts P^T M(G) P on the solid and M(G) P theta into the film (M: space.mass), so no heat is lost between them.
import math
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import TENSOR_MESH, TRIANGLE_MESH
from ...core.model_check import model_check_of
from ...fem.assembly import assemble_load
from ...fem.assembly3d import assemble_lagrange_load_3d
from ...fem.diffusion import floating_region_count
from ...fem.mesh import element_places
from .thermal_network import ThermalSystem

KEPT_FACTORS = 4            # frequencies whose factor stays (the oldest goes first)
KEPT_FACTORS_3D = 2         # tetrahedra: 50,000 quadratic unknowns take 1.3 GB each
COLD = 5.0                  # [K] below it room-temperature k and cp are wrong by orders of magnitude
_ON_AXIS = 1e-9             # radius / largest radius of an unknown on the axis
_SEEN = 0.05                 # x the largest temperature under the film: elements that a wave warms less do not matter
UNEVEN = 0.01               # steady spread of T / T in the solid above which `messages` names the neglected k'(T)


@dataclass(frozen=True)
class HeatForce:
    """What the absorbed light does to one wave: zeta = force of the heat / force of the radiation pressure at the
    frequency of the wave, complex, exp(+j omega t) (Im < 0: the force lags behind the light); heating_per_photon [K]:
    steady rise per photon in the cavity where it is largest; power_per_photon [W]: hbar omega kappa_abs, heat of the
    whole device."""
    zeta: complex
    heating_per_photon: float
    power_per_photon: float


class HarmonicSolid:
    """(K + j omega C + film) theta = load, factors kept per omega. capacity [J/K], stiffness [W/K]: symmetric host CSR
    (n, n); held (n,) bool; content (n,) [J/K]: content @ theta = heat stored in the solid."""

    kept_factors = KEPT_FACTORS

    def __init__(self, name, capacity, stiffness, content):
        from ...solvers.sparse_direct import SparseDirectSolver
        self.name = name
        self.capacity, self.stiffness, self.content = capacity.tocsr(), stiffness.tocsr(), content
        self.held = np.zeros(self.size, dtype=bool)
        self.notes = []                          # further (level, text) of `messages`
        self._solver = SparseDirectSolver('auto', label=lambda: f'{name} (heat at one frequency)', backend='cpu')
        self._factors = OrderedDict()            # (omega, id of the boundary) -> (factor, boundary)

    @property
    def size(self) -> int:
        """Unknowns n."""
        return self.capacity.shape[0]

    def surface(self, space):
        """CSR P (film dofs, n): P theta = temperature of the solid under each dof of a film space."""
        raise NotImplementedError

    def boundary(self, space, conductance):
        """CSR (n, n) [W/K] of a film that takes conductance x theta [W/m^2] from the solid: a number or (film dofs,)
        [W/(m^2 K)], complex allowed. Build it once per conductance: `solve` knows it by identity."""
        values = np.asarray(conductance)
        if values.ndim:
            values = space.values_at_quadrature(values)
        transfer = self.surface(space)
        return (transfer.T @ space.mass(values) @ transfer).tocsr()

    # ---- the solve ----
    def solve(self, omega, load, boundary=None) -> np.ndarray:
        """theta (n,) [K], complex, of a load (n,) [W] at omega [rad/s] (complex allowed: Im > 0 decays); boundary: a
        matrix of `boundary` for a film that is not solved for. The factors of the last few (omega, boundary) stay
        (kept_factors). ValueError at omega 0 without a sink."""
        load = np.asarray(load)
        if load.shape != (self.size,) or not np.isfinite(load).all():
            raise ValueError(f'{self.name}: a heat load has {self.size} finite values, got shape {load.shape}')
        return self._factor(complex(omega), boundary).solve_host(load.astype(np.complex128))

    def _factor(self, omega, boundary):
        from ...solvers.arpack_shift_invert import pattern_combination
        key = omega, id(boundary)                # the matrix is kept with its factor, so its id is not used again
        if key in self._factors:
            self._factors.move_to_end(key)
            return self._factors[key][0]
        if not (math.isfinite(omega.real) and math.isfinite(omega.imag)):
            raise ValueError(f'{self.name}: the frequency {omega} is not finite')
        if omega == 0.0 and self.regions_without_sink(boundary):
            raise ValueError(self.no_sink_text(boundary))
        while len(self._factors) >= self.kept_factors:
            self._drop(next(iter(self._factors)))
        terms, factors = [self.stiffness, self.capacity], [1.0 + 0.0j, 1j * omega]
        if boundary is not None:
            terms.append(boundary)
            factors.append(1.0)
        factor = self._solver.factorize_host(pattern_combination(terms, factors), symmetric=True)
        self._factors[key] = factor, boundary
        return factor

    def _drop(self, key) -> None:
        from ...solvers.cudss_factor import release_factor
        release_factor(self._factors.pop(key)[0])

    def release(self) -> None:
        """Drop every kept factor."""
        while self._factors:
            self._drop(next(iter(self._factors)))

    def balance(self, omega, temperature, load, power, boundary=None) -> tuple:
        """(stored, film, sinks) [W], complex: where the heat `power` [W] (HarmonicHeat.power) of a solved `load` goes.
        Their sum less `power` is the residual of the solve."""
        stored = 1j * omega * (self.content @ temperature)
        film = 0.0 if boundary is None else (boundary @ temperature).sum()
        into_held = power - load.sum() - (stored - 1j * omega * (self.capacity @ temperature).sum())
        return stored, film, (self.stiffness @ temperature).sum() + into_held

    # ---- what the user should know ----
    def regions_without_sink(self, boundary=None) -> int:
        """Connected parts of the solid that no held or convective face cools (nor the film of `boundary`): they have no
        steady temperature, so every steady heating is without limit there."""
        operator = self.stiffness if boundary is None else (self.stiffness + boundary.real).tocsr()
        return floating_region_count(operator)

    def no_sink_text(self, boundary=None) -> str:
        count = self.regions_without_sink(boundary)
        return (f'{self.name}: {count} part(s) of the solid have no way to a cold place, so steady heat warms them '
                'without limit: hold the temperature where the solid is clamped, or give a face a cooling condition')

    def penetration_depths(self, omega) -> np.ndarray:
        """[m] sqrt(2 k / (|omega| rho cp)), over which a heat wave falls to 1 / e, per element of the solid (empty:
        one temperature)."""
        return np.empty(0)

    def smallest_extent(self) -> float:
        """[m] shortest side of the box around the solid (one temperature: inf)."""
        return math.inf

    def messages(self, omega, waves=None) -> list:
        """(level, text) for the user, level 'warning' or 'info', about this solid at omega [rad/s] > 0; waves (n, k):
        temperatures of k waves, to look where they are warm (azimuthal orders >= 1)."""
        found = [('warning', self.no_sink_text())] if self.regions_without_sink() else []
        return found + self.notes


class HarmonicHeat(HarmonicSolid):
    """The solid of a solved heat physics (FEMHeatPhysics, axisymmetric; FEMHeatPhysics3D) in the state of its last
    steady solve: build it after that solve and again after every further one; azimuthal_order m >= 1: heat that runs
    around the axis (triangles). Measure and mirror planes: header."""

    def __init__(self, solver, azimuthal_order=0):
        _check_solver(solver)
        self.solver, self._thermal, self.azimuthal_order = solver, ThermalSystem(solver), int(azimuthal_order)
        self._operator = solver.system._reduced                    # the assembly this solid is made of
        system, measure = solver.system, self._thermal.ring_measure
        capacity, stiffness = self._thermal.capacity(), self._thermal.stiffness()
        materials = solver.domain.materials
        self._heat_capacity = (np.asarray(to_host(materials.rho), dtype=np.float64)
                               * np.asarray(to_host(materials.cp), dtype=np.float64))
        if self._thermal.tetrahedra:
            self.solid = system.active.copy()                      # bool per mesh element: it conducts
            self.kept_factors = KEPT_FACTORS_3D
        else:
            self.solid = system.dofs.element_position >= 0
            if system.carriers is not None:                        # insulators under a thin shell
                self.solid &= ~system.carriers
        self._kept = self._under_film = None         # unknowns off the axis (order >= 1); a film above it
        if self.azimuthal_order:
            ripple = self._around_axis()             # sets _kept
            capacity, stiffness = (matrix[self._kept][:, self._kept] for matrix in (capacity, stiffness + ripple))
        super().__init__(f"heat '{solver.name}'", capacity * measure, stiffness * measure,
                         self.load(np.where(self.solid, self._heat_capacity, 0.0)))
        if self._thermal.tetrahedra:
            system.expect_order(self._solver)
        if any(layer['law'] is not None for layer in solver._contact_layers):
            self.notes.append(('info', f'{self.name}: the contact resistance that depends on the temperature stays at '
                                       'its steady value'))
        self._note_uneven()

    def _around_axis(self):
        """The conduction around the axis at order m (header) on the unknowns of ThermalSystem; sets `_kept`."""
        from ...fem.assembly import assemble_mass
        system, order = self.solver.system, self.azimuthal_order
        for found, what in ((self._thermal.tetrahedra, 'tetrahedra'), (system.shells, 'a thin shell'),
                            (system.stretch is not None, 'an infinite-element layer')):
            if found:
                raise ValueError(f"heat '{self.solver.name}': heat that runs around the axis (azimuthal order {order}) "
                                 f'is not known with {what}')
        along = self.solver._coefficient_tensor(self.solver.domain.materials)[:, 0, 0]
        ripple = assemble_mass(system.dofs, lambda points, elements: along[elements][:, None]
                               * (order / points[..., 0]) ** 2, axisymmetric=True)
        free, reduction = system._free, system.reduction
        ripple, radius = ripple[free][:, free], system.dofs.dof_points()[free, 0]
        on_axis = radius <= _ON_AXIS * float(radius.max())
        if reduction is not None:
            chosen = reduction.prolongation()
            ripple, on_axis = chosen.T @ ripple @ chosen, reduction.any_rows(on_axis)
        self._kept = np.flatnonzero(~on_axis)
        return ripple.tocsr()

    def _note_uneven(self) -> None:
        temperature = np.asarray(to_host(self.solver.T), dtype=np.float64)[self.solid]
        low, high = float(temperature.min()), float(temperature.max())
        if self.solver.system.n_solves and high - low > UNEVEN * high > 0.0:
            self.notes.append(('warning', f'{self.name}: the steady temperature of the solid runs from {low:.4g} to '
                                          f'{high:.4g} K. The oscillation takes the conductivity at each place but '
                                          'leaves out how it changes with the oscillating temperature: an error of the '
                                          f'order of {(high - low) / high:.2g} x the exponent of k(T)'))

    @property
    def is_current(self) -> bool:
        """The heat physics is still in the state this solid was built from."""
        return not self.solver.system.operator_dirty and self.solver.system._reduced is self._operator

    def _check_current(self) -> None:
        if not self.is_current:
            raise RuntimeError(f'{self.name}: the heat physics was changed or assembled again since this HarmonicHeat '
                               'was built: build a new one')

    # ---- loads ----
    def _assembled(self, density) -> np.ndarray:
        """(unknowns of the assembly,) int density phi_i dV [W] of a density per mesh element, held ones included."""
        self._check_current()
        density = np.asarray(density, dtype=np.float64)
        if density.shape != self.solid.shape or not np.isfinite(density).all():
            raise ValueError(f"heat '{self.solver.name}': a heat density needs one finite value per mesh element "
                             f'({self.solid.size}), got shape {density.shape}')
        outside = np.flatnonzero((density != 0.0) & ~self.solid)
        if outside.size:
            mesh = self.solver.domain.mesh
            raise ValueError(f"heat '{self.solver.name}': {outside.size} elements take heat but do not conduct "
                             f'({element_places(mesh, outside)}): it goes nowhere. Give them a thermal conductivity, '
                             'or no absorption')
        system = self.solver.system
        if system.stretch is not None and density[system.stretch.layer].any():
            raise ValueError(f"heat '{self.solver.name}': the heat reaches into the infinite-element layer: keep it "
                             'in the modelled region')
        if self._thermal.tetrahedra:
            return assemble_lagrange_load_3d(system.full, density, elements=self.solid)
        return assemble_load(system.dofs, density, axisymmetric=True) * self._thermal.ring_measure

    def load(self, density) -> np.ndarray:
        """(n,) [W] of a heat density [W/m^3] per mesh element. One of integral 1 W over the drawn part (`power`) is a
        unit load, and load @ theta is then the mean of theta over the heat. Heat on held unknowns goes straight into
        the sink and is not in load.sum()."""
        return self._on_unknowns(self._assembled(density))

    def _on_unknowns(self, load) -> np.ndarray:
        load, reduction = load[self.solver.system._free], self.solver.system.reduction
        load = load if reduction is None else reduction.restrict(load)
        return load if self._kept is None else load[self._kept]

    def strain_load(self, dofs, shape, beta) -> np.ndarray:
        """b (n,) [N/K] of a vibration: int beta : eps(u) phi_i dV of a shape u (n_dofs, components) on the Lagrange map
        `dofs` of a solid on the mesh of this physics, beta per mesh element (mechanics.thermoelastic.thermal_stress).
        b @ theta is the force of theta on the vibration, -j omega T0 b x the heat that an amplitude x makes. At
        azimuthal order m, u = (u_r, u_z, u_phi) with u_phi a quarter wave behind (superfluid.wall_motion)."""
        from ...fem.elasticity import assemble_strain_source
        from ...fem.elasticity3d import assemble_strain_source_3d
        self._check_current()
        system, strained = self.solver.system, beta.any(axis=1)
        dark = np.flatnonzero(strained & ~self.solid)
        if dark.size:
            mesh = self.solver.domain.mesh
            raise ValueError(f'{self.name}: {dark.size} elements of the vibrating solid expand but do not conduct heat '
                             f'({element_places(mesh, dark)}): give them a thermal conductivity')
        if self._thermal.tetrahedra:
            return self._on_unknowns(assemble_strain_source_3d(dofs, shape[:, :3], beta, strained, system.full))
        chosen = {'axisymmetric': True, 'elements': strained[dofs.elements], 'load_dofs': system.dofs}
        load = assemble_strain_source(dofs, shape[:, :2], beta, **chosen)
        if self.azimuthal_order:                               # the strain around the axis is (u_r + m u_phi) / r
            hoop = np.where(np.arange(beta.shape[1]) == 2, beta, 0.0)
            turned = np.stack([self.azimuthal_order * shape[:, 2], np.zeros(len(shape))], axis=1)
            load += assemble_strain_source(dofs, turned, hoop, **chosen)
        return self._on_unknowns(load)                          # whole rings already

    def power(self, density) -> float:
        """[W] of a heat density [W/m^3] per mesh element in the drawn part (header)."""
        return float(self._assembled(density).sum())

    # ---- the film ----
    def surface(self, space):
        """CSR P (film dofs, n) of an outline film space at the azimuthal order of this solid or one on faces of
        tetrahedra, on the mesh of this physics; a linear film needs a linear solid. 0 where the solid is held. A film
        dof where a contact layer ends has two temperatures under it and takes their mean."""
        import scipy.sparse

        from ...fem.interface_layers import facet_trace_dofs
        self._check_current()
        label, system = self.name, self.solver.system
        kind = 'surface' if self._thermal.tetrahedra else 'outline'
        if space.kind != kind or space.mesh is not self.solver.domain.mesh:
            raise ValueError(f"{label}: the film ('{space.kind}') does not lie on the surface of this solid: both need "
                             'the same (r, z) triangles or the same tetrahedra')
        if space.order < system.order:                       # its heat would enter at the corners of the facets alone
            raise ValueError(f'{label}: a linear film on a solid with quadratic elements gets wrong heat flows: set '
                             'the film to quadratic elements, or the solid to linear ones')
        if space.azimuthal_order != self.azimuthal_order:
            raise ValueError(f'{label}: this heat has azimuthal order {self.azimuthal_order}, the film '
                             f'{space.azimuthal_order}')
        if space.free_surface.any():
            raise ValueError(f'{label}: the helium in filled volumes has no thermal contact to the solid here')
        cold = np.flatnonzero(~self.solid[space.parent_elements])
        if cold.size:
            raise ValueError(f'{label}: the solid under {cold.size} film elements does not conduct heat '
                             f'({element_places(space.mesh, space.parent_elements[cold])}): give it its conductivity')
        full = system.full
        traces = facet_trace_dofs(full, space.element_entities, space.parent_elements)       # local order as the film's
        if hasattr(full, 'global_ids'):
            traces = full.global_ids[traces]
        local = _nodal_values(space.element_dofs.shape[1], traces.shape[1], kind)            # (film node, heat node)
        rows = np.repeat(space.element_dofs, traces.shape[1], axis=1)
        columns = np.tile(traces, (1, len(local)))
        shares = 1.0 / np.bincount(space.element_dofs.ravel(), minlength=space.n_dofs)      # every facet at a dof alike
        weights = np.broadcast_to(local.ravel(), rows.shape) * shares[rows]
        transfer = scipy.sparse.csr_matrix((weights.ravel(), (rows.ravel(), columns.ravel())),
                                           shape=(space.n_dofs, system.values.size))
        self._note_rims(space, traces)
        free = system._full_ids(system._free)
        chosen = scipy.sparse.csr_matrix((np.ones(free.size), (free, np.arange(free.size))),
                                         shape=(system.values.size, free.size))
        if system.reduction is not None:
            chosen = chosen @ system.reduction.prolongation()
        if self._kept is not None:
            chosen = chosen.tocsc()[:, self._kept]
        transfer = (transfer @ chosen).tocsr()
        transfer.eliminate_zeros()
        self._under_film = space.parent_elements, space.element_dofs, transfer
        return transfer

    def _note_rims(self, space, traces) -> None:
        if self.solver.system.interface_split is None:
            return
        dofs, sides = space.element_dofs[:, :traces.shape[1]].ravel(), traces.ravel()          # nodes both have
        lowest, highest = np.full(space.n_dofs, np.iinfo(np.int64).max), np.full(space.n_dofs, -1)
        np.minimum.at(lowest, dofs, sides)
        np.maximum.at(highest, dofs, sides)
        rims = int((highest > lowest).sum())
        note = ('info', f'{self.name}: at {rims} point(s) of the film a contact layer ends: the film takes the mean of '
                        'the two temperatures there')
        if rims and note not in self.notes:
            self.notes.append(note)

    # ---- what the user should know ----
    def penetration_depths(self, omega) -> np.ndarray:
        """[m] per element of `solid` (mean of the conductivities along the axes)."""
        tensor = self.solver._coefficient_tensor(self.solver.domain.materials)[self.solid]
        conductivity = np.einsum('mii->m', tensor) / tensor.shape[-1]
        with np.errstate(divide='ignore'):
            return np.sqrt(2.0 * conductivity / (abs(omega) * self._heat_capacity[self.solid]))

    def smallest_extent(self) -> float:
        mesh = self.solver.domain.mesh
        corners = (mesh.tets if self._thermal.tetrahedra else mesh.triangles)[self.solid]
        return float(np.ptp(mesh.points[np.unique(corners)], axis=0).min())

    def messages(self, omega, waves=None) -> list:
        if self.azimuthal_order:
            return super().messages(omega) + self._ripple_messages(omega, waves)
        found, depths = super().messages(omega), self.penetration_depths(omega)
        mesh = self.solver.domain.mesh
        sizes = (np.cbrt(6.0 * mesh.volumes()) if self._thermal.tetrahedra else np.sqrt(2.0 * mesh.areas()))[self.solid]
        found.append(('info', f'{self.name}: at {abs(omega) / (2.0 * math.pi):.4g} Hz heat reaches '
                              f'{_range(depths)} m into the solid (1 / e of the temperature)'))
        coarse = 2.0 * sizes > self.solver.system.order * depths       # a quadratic element may span one depth
        if coarse.any():
            found.append(('warning', f'{self.name}: {int(coarse.sum())} of {coarse.size} elements of the solid are too '
                                     f'large for that depth (up to {float((sizes / depths).max()):.3g} x): refine '
                                     'the mesh of the solid where it is heated and under the film'))
        return found

    def _ripple_messages(self, omega, waves) -> list:
        """messages at order m >= 1: how deep the ripple reaches (header) in the elements under the film, those that
        `waves` warm, against their size."""
        if self._under_film is None:
            return []
        mesh, order, (chosen, dofs, transfer) = self.solver.domain.mesh, self.azimuthal_order, self._under_film
        if waves is not None and np.any(waves):                # next to the axis nothing moves at a high order
            local = np.abs(transfer @ waves)[dofs].max(axis=1)                                   # (elements, waves)
            chosen = chosen[(local > _SEEN * local.max(axis=0)).any(axis=1)]
        depths = np.full(self.solid.size, np.inf)
        depths[self.solid] = self.penetration_depths(omega)
        around = order / mesh.centroids()[chosen, 0]
        reach = 1.0 / np.sqrt(around ** 2 + 2j / depths[chosen] ** 2).real
        sizes = np.sqrt(2.0 * mesh.areas()[chosen])
        found = [('info', f'{self.name}: at {abs(omega) / (2.0 * math.pi):.4g} Hz and azimuthal order {order} heat '
                          f'reaches {_range(reach)} m into the solid under the film (1 / e of the temperature)')]
        coarse = 2.0 * sizes > self.solver.system.order * reach
        if coarse.any():
            found.append(('warning', f'{self.name}: {int(coarse.sum())} of {coarse.size} elements under the film are '
                                     f'too large for that depth (up to {float((sizes / reach).max()):.3g} x): the heat '
                                     'of waves of this order, their Q and the force of the heat hang on the mesh. '
                                     'Refine the solid under the film to elements of about '
                                     f'{float(reach.min()):.2g} m'))
        return found


class LumpedSolid(HarmonicSolid):
    """A solid of one temperature: heat_capacity [J/K] > 0 and conductance [W/K] >= 0 to a cold bath, both of the WHOLE
    device; mirror_factor: whole device / drawn part (2 per mirror plane; the width of a strip whose film is drawn per
    metre), so that the drawn part beside a drawn film has its share (header).
    element_volumes (mesh elements,) [m^3] (whole rings) for loads given per element (element_volumes)."""

    def __init__(self, heat_capacity, conductance, *, element_volumes=None, mirror_factor=1.0, name='solid'):
        from scipy.sparse import csr_matrix
        if not (0.0 < heat_capacity < math.inf and 0.0 <= conductance < math.inf):
            raise ValueError(f'{name}: a solid of one temperature needs a heat capacity > 0 and a conductance >= 0, '
                             f'got {heat_capacity!r} J/K and {conductance!r} W/K')
        if not 0.0 < mirror_factor < math.inf:
            raise ValueError(f'{name}: the mirror factor (whole device / drawn part) must be > 0, got '
                             f'{mirror_factor!r}')
        capacity = csr_matrix([[heat_capacity / mirror_factor]])
        super().__init__(name, capacity, csr_matrix([[conductance / mirror_factor]]), capacity.toarray()[0])
        self._volumes = None if element_volumes is None else np.asarray(element_volumes, dtype=np.float64)

    def load(self, density) -> np.ndarray:
        """(1,) [W] of a heat density [W/m^3] per mesh element, integral over the drawn part."""
        return np.array([self.power(density)])

    def power(self, density) -> float:
        density = np.asarray(density, dtype=np.float64)
        if self._volumes is None or density.shape != self._volumes.shape or not np.isfinite(density).all():
            raise ValueError(f'{self.name}: a heat density needs one finite value per mesh element and element_volumes '
                             f'of the same length, got shape {density.shape}')
        return float(density @ self._volumes)

    def surface(self, space):
        """CSR (film dofs, 1) of ones, any film space."""
        from scipy.sparse import csr_matrix
        return csr_matrix(np.ones((space.n_dofs, 1)))

    def regions_without_sink(self, boundary=None) -> int:
        cooled = self.stiffness[0, 0] + (0.0 if boundary is None else boundary[0, 0].real)
        return int(not cooled > 0.0)


# ---- helpers ----
def element_volumes(domain, axisymmetric=False) -> np.ndarray:
    """(mesh elements,) [m^3] of a TetrahedronDomain or, whole rings, of an (r, z) TriangleDomain (axis at x = 0)."""
    if domain.grid_kind == TRIANGLE_MESH:
        if not axisymmetric:
            raise ValueError('element_volumes: triangles need an axisymmetric model')
        from ...core.metric import ring_angle
        return domain.element_areas(1) * domain.mesh.centroids()[:, 0] * ring_angle(0)       # Pappus: straight elements
    if domain.grid_kind == TENSOR_MESH:
        raise ValueError('element_volumes: a mesh of triangles or tetrahedra is needed')
    return domain.mesh.volumes()


def library_thermal_values(vctx) -> dict:
    """{material name: names of its thermal properties} that a model takes from the library (validate callbacks): room
    temperature values of `k` and `cp` of the selected materials that conduct."""
    from ...model.definition_helpers import evaluates_to, merged_materials
    conductivities, found = ('k', 'k_xx', 'k_yy', 'k_zz'), {}
    for material, properties, _ in merged_materials(vctx):
        if not (material.library and material.selection) or properties is None or not any(
                evaluates_to(properties.get(name), vctx.parameters, lambda value: value != 0.0)
                for name in conductivities):
            continue
        names = [] if any(name in material.properties for name in conductivities) else ['k']
        if 'cp' not in material.properties and properties.get('cp') is not None:
            names.append('cp')
        if names:
            found[material.name] = tuple(names)
    return found


def cold_library_warning(vctx, temperature) -> str:
    """Text of the warning that room-temperature library values are used at `temperature` [K] < COLD; '' without one."""
    found = library_thermal_values(vctx) if temperature < COLD else {}
    if not found:
        return ''
    listed = ', '.join(f"{' and '.join(names)} of '{material}'" for material, names in found.items())
    return (f'{listed}: library values, which hold at room temperature. At {temperature:g} K the '
            'specific heat of a solid is thousands to millions of times smaller, and the conductivity differs by '
            'orders of magnitude too: type both for that temperature (silica glass: laws in the description of silica)')


def _range(values) -> str:
    low, high = float(values.min()), float(values.max())
    return f'{low:.3g}' if high <= 1.01 * low else f'{low:.3g} to {high:.3g}'


def _nodal_values(film_nodes, heat_nodes, kind) -> np.ndarray:
    """(film nodes, heat nodes <= film nodes) values of the heat basis of a facet at the nodes of the film on it:
    corners in the same order, then edge middles (triangles: ab, ac, bc)."""
    corners = 2 if kind == 'outline' else 3
    if film_nodes == heat_nodes:
        return np.eye(film_nodes)
    pairs = ((0, 1),) if kind == 'outline' else ((0, 1), (0, 2), (1, 2))
    middles = np.zeros((len(pairs), corners))
    for row, pair in zip(middles, pairs):
        row[list(pair)] = 0.5
    return np.concatenate([np.eye(corners), middles])


def _check_solver(solver) -> None:
    """ValueError where the steady operator is not that of small changes, or belongs to no solid of known volume."""
    name = f"heat '{solver.name}'"
    if solver.domain.grid_kind == TENSOR_MESH:
        raise ValueError(f'{name}: heat at one frequency needs triangles or tetrahedra, not rectangular cells')
    if solver.domain.grid_kind == TRIANGLE_MESH and not solver.system.axisymmetric:
        raise ValueError(f'{name}: heat at one frequency needs an axisymmetric or a 3D model: a planar drawing has no '
                         'volume')
    refused = (
        (solver._s2s_sets, 'radiation between surfaces: its exchange is not part of the matrix'),
        (solver._phase is not None, 'a phase change: its latent heat is not part of the heat capacity'),
        (solver._thermoelectric_flux is not None and bool(solver._thermoelectric_flux.any()),
         'a Peltier heat flux: it follows the temperature outside the matrix'),
        (solver.system.extra_operator is not None, 'a flowing medium: its matrix is not symmetric'))
    for found, what in refused:
        if found:
            raise ValueError(f'{name}: heat at one frequency cannot take {what}. Remove it from this heat physics')
    nonlinear = solver.state_terms or any(layer['law'] is not None for layer in solver._contact_layers)
    if nonlinear and not solver.system.n_solves:
        raise ValueError(f'{name}: its radiation, its h or a contact resistance depends on the temperature: solve the '
                         'steady state first')
    if solver._surface_law is not None or solver.awaits_surface_law:
        model_check_of(solver.domain).refuse(
            f'{name}: a film already cools this solid through a coupling (superfluid_heat_evaporation)',
            'with a film that is solved beside the solid that cooling counts twice')
