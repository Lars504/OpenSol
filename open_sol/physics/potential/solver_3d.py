"""PotentialPhysics3D: electrostatics on a 3D box grid (Domain3D), -div(eps0 eps_dc grad V) = rho_free + rho_ion with a
diagonal eps_dc_xx / _yy / _zz: the finite-volume solver of solver.PotentialPhysics on the 7-point DiffusionSystem, on
the grid of the 3D EM types (em_fdtd_3d, em_fdfd_3d, em_eme_3d), so a Pockels coupling needs no field transfer."""
# Shared with the 2D solver, dimension-free: held faces and cells, floating / charge-driven regions, electrolytes, the
# capacitance matrix, probes, warm starts. Own here: the fields with E_z / D_z, the three-axis assembly and fluxes, the
# stored energy, whole-device units (charges C, capacitances F) and the refusals. No cut cells, waveforms, infinite
# elements, design regions, axisymmetry or cylindrical sectors: every one raises.
import math

import numpy as np

from ...core.constants import DTYPE, EPS0
from ...core.fv_diffusion_3d import (axis_face_flow_3d, axis_face_flow_energy_3d, boundary_half_cell_conductance,
                                     edge_extension_views_3d)
from ...core.mirror import touch_factor
from .fields import PotentialFields3D
from .renderer import ElectrostaticsRenderer3D
from .solver import STORED_ENERGY_SCALAR, PotentialPhysics, TerminalWaveform

ZZ_ARRAY = 'eps_dc_zz'
_DERIVED_FIELDS = ('E_x', 'E_y', 'E_z', 'flux_x', 'flux_y', 'flux_z', 'rho_ion')


class PotentialPhysics3D(PotentialPhysics):
    """3D electrostatic potential V on the physical window of a Cartesian Domain3D (see the module docstring): one
    DiffusionSystem solve per change of eps_dc or sources; outputs edge-extended into the EM PML shell. A dielectric
    cell holds E = D / (eps0 eps_dc) of its face-averaged D, a held cell (an ideal conductor) E = D = 0."""

    def __init__(self, domain, tol: float = 1e-8, max_iter: int = 5000, compute_residual: bool = False,
                 precision: str = 'float64', nonlinear_tolerance: float = 1e-6, nonlinear_max_iterations: int = 100,
                 nonlinear_relaxation: float = 1.0, linear_solver=None):
        coordinates = getattr(domain, 'coordinates', None)
        if getattr(domain, 'dimensions', 2) != 3:
            raise ValueError('PotentialPhysics3D needs a Domain3D (size_z set); PotentialPhysics solves 2D domains')
        if coordinates is not None and coordinates.grid != 'cartesian':
            raise ValueError(f"3D electrostatics needs Cartesian domain coordinates, got '{coordinates.grid}'")
        self._energy = None   # (n_solves, stored energy of the drawn window [J])
        super().__init__(domain, 'electrostatics', tol=tol, max_iter=max_iter, compute_residual=compute_residual,
                         precision=precision, nonlinear_tolerance=nonlinear_tolerance,
                         nonlinear_max_iterations=nonlinear_max_iterations,
                         nonlinear_relaxation=nonlinear_relaxation, linear_solver=linear_solver)

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        """Register the coefficient arrays, prepare the window system and allocate the fields; assembly is deferred."""
        self.domain = domain
        self.xp = domain.xp   # numpy (cpu backend) or cupy
        domain.materials.add_properties(self.material_schema)
        self.system.prepare(domain)
        shape = tuple(domain.materials.shape)
        if self.fields is None or self.fields.V.shape != shape:
            self.fields = PotentialFields3D(*shape, xp=self.xp)
        window = self.system.window
        self._V_window = self.fields.V[window]
        self._source_window = self.fields.source[window]
        self._applied_source_window = self.fields.source_ext[window]
        self._bind_window(self.fields.V)
        self._derived_pml_copies = [pair for name in _DERIVED_FIELDS
                                    for pair in edge_extension_views_3d(getattr(self.fields, name), window)]
        self._energy = None
        self._source_dirty = True

    def materials_changed(self, names) -> None:
        super().materials_changed(names)
        if ZZ_ARRAY in names:
            self.system.mark_coefficients_changed()

    def state(self) -> dict:
        state = super().state()
        state.update(E_z=self.fields.E_z, D_z=self.fields.flux_z, eps_dc_zz=self.domain.materials.eps_dc_zz)
        return state

    def _field_magnitude(self):
        """|E| per cell (a new array)."""
        fields = self.fields
        return self.xp.sqrt(fields.E_x ** 2 + fields.E_y ** 2 + fields.E_z ** 2)

    def renderer(self):
        return ElectrostaticsRenderer3D(self)

    # --- refusals of the 2D-only parts --------------------------------------

    def _unsupported(self, what):
        return NotImplementedError(f"{self.spec.label} '{self.name}': {what} on a 3D box grid is not supported")

    def set_conformal_boundaries(self, locator):
        if locator is not None:
            raise self._unsupported('conformal_boundaries (cut cells)')

    def set_infinite_elements(self, *arguments, **options):
        raise self._unsupported('an infinite-element layer (use tetrahedra)')

    def set_driven_face_voltage(self, *arguments, **options):
        raise self._unsupported('a voltage waveform')

    def _hold_cells(self, mask, V, unit, inside):
        if isinstance(unit, TerminalWaveform):
            raise self._unsupported('a voltage waveform')
        if inside is not None:
            raise self._unsupported('a drawn held edge (cut cells)')
        return super()._hold_cells(mask, V, unit, None)

    def _design_refusal(self):
        return 'a 3D box grid has no design coefficients (2D models and tetrahedra only)'

    # --- totals ---------------------------------------------------------------

    @property
    def flux_unit(self) -> str:
        """Unit of held_flux: the charge of the whole device (C)."""
        return self.spec.ring_flux_unit

    def mean_relative_permittivity(self, mask) -> float:
        """Mean of (eps_dc_xx + eps_dc_yy + eps_dc_zz) / 3 over the window cells under mask (build-time syncs; NaN for
        an empty mask)."""
        materials, window, xp = self.domain.materials, self.system.window, self.xp
        mask_window = self.system.window_mask(mask, 'permittivity mean')
        n_cells = int(xp.count_nonzero(mask_window))
        if not n_cells:
            return math.nan
        total = sum(float(xp.where(mask_window, getattr(materials, name)[window], DTYPE(0.0)).sum(dtype=np.float64))
                    for name in ('eps_dc_xx', 'eps_dc_yy', ZZ_ARRAY))
        return total / (3.0 * n_cells)

    def stored_energy(self) -> float:
        """Electrostatic energy 1/2 int D . E dV [J] of the last solve in the discrete form that balances the
        electrode work (1/2 sum Q V without free charge): per face touching a dielectric cell flow^2 / (2 conductance),
        a surface-charge outer face its boundary half cell, a Stern layer included; x 2 per model mirror plane (the
        window reaches every plane). Cached per solve; one axis of face arrays at a time."""
        system = self.system
        if system.n_solves == 0:
            raise RuntimeError(f"{self.spec.label} '{self.name}': the stored energy needs a solve first")
        if self._energy is None or self._energy[0] != system.n_solves:
            self._energy = (system.n_solves, 0.5 * self._flow_energy())
        return self._energy[1] * (touch_factor(self.mirror_faces, self.mirror_faces) if self.mirror_faces else 1.0)

    def _flow_energy(self) -> float:
        """Sum of flow^2 / conductance [J] of the last assembly's faces (axis_face_flow_energy_3d + the half cells of
        the outer faces with a prescribed flux); float64 flows: the square of a nanoscale face charge (~1e-19 C)
        underflows float32."""
        system, xp = self.system, self.xp
        free = ~system.fixed_user
        total = 0.0
        for axis, conductance in enumerate(system.face_conductances):
            flow = axis_face_flow_3d(system.unknown2d, conductance, system.face_terms, axis).astype(np.float64)
            total += axis_face_flow_energy_3d(flow, axis, conductance, system.face_terms, free)
            del flow
        coefficients = (system.assembled_c_xx, system.assembled_c_yy, system.assembled_c_zz)
        for face, (cells, _, rhs) in system.face_terms.items():
            bc = getattr(self.bcs, face)
            if bc.kind != 'neumann' or bc.value == 0.0:
                continue   # its flow is counted above, or zero
            half_cell = boundary_half_cell_conductance(face, coefficients, system.geometry_3d)
            charge = rhs.astype(np.float64)
            total += float(xp.where(free[cells], charge * charge / half_cell, 0.0).sum())
        return total

    def scalars(self) -> dict:
        """PotentialPhysics.scalars (charge_<feature> [C], voltage_<feature> [V], electrolyte values) plus
        stored_energy [J]; {} before a solve."""
        if self.system.n_solves == 0:
            return {}
        return {**super().scalars(), STORED_ENERGY_SCALAR: self.stored_energy()}

    # --- snapshot solutions (FieldSnapshots) ---

    def _solution_arrays(self) -> dict:
        return {**super()._solution_arrays(), 'E_z': self.fields.E_z, 'flux_z': self.fields.flux_z}

    def _material_arrays(self) -> dict:
        return {**super()._material_arrays(), ZZ_ARRAY: self.domain.materials.eps_dc_zz}

    # --- internals ------------------------------------------------------------

    def _assemble_coefficients(self):
        """DiffusionSystem.assemble of the eps0-scaled xx / yy / zz windows (float32 temporaries, as
        PotentialPhysics._coefficients); a non-zero eps_dc_xy raises there (its array goes in unscaled: tested only)."""
        materials, window = self.domain.materials, self.system.window
        c_xx, c_yy, c_zz = (getattr(materials, name)[window] * DTYPE(EPS0)
                            for name in ('eps_dc_xx', 'eps_dc_yy', ZZ_ARRAY))
        self.system.assemble(c_xx, c_yy, materials.eps_dc_xy[window], self.bcs, 0.0, c_zz=c_zz)

    def _update_derived_fields(self):
        """D from the axis face fluxes, E = D / (eps0 eps_dc) (-grad V; continuous D across a dielectric interface) and
        rho_ion on the window (E and D 0 in held cells), edge-extended into the PML shell like V."""
        system, fields, xp = self.system, self.fields, self.xp
        window = system.window
        coefficients = (system.assembled_c_xx, system.assembled_c_yy, system.assembled_c_zz)
        for axis, flux, coefficient in zip('xyz', system.axis_flux_at_centres(), coefficients):
            conducting = coefficient > 0
            getattr(fields, f'E_{axis}')[window] = xp.where(
                conducting, flux / xp.where(conducting, coefficient, 1.0), 0.0)
            getattr(fields, f'flux_{axis}')[window] = flux
        if self.ionic_media:   # exact at the solved V (the solve used the tangent at the previous Newton iterate)
            charge, _ = self._ionic_terms(system.unknown2d)
            fields.rho_ion[window] = xp.where(system.fixed_user, 0.0, charge)
        for destination, source in self._derived_pml_copies:
            xp.copyto(destination, source)
