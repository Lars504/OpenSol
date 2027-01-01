"""Cross-section eigenmodes on a TriangleDomain (em_modes on a 'triangles' mesh): FEMModePhysics solves
physics/em/fem_modes on the host and exposes the selected mode per element (state) and as nodal / per-element
fem_field coefficients (renderer, Session); the ModePhysics table / dispersion monitors record every solve."""
import math

import numpy as np

from ....core.constants import C0
from ....core.gpu_memory import format_bytes
from ....core.wavelengths import wavelength_label
from ..cross_section_modes import GROUP_RELATIVE_STEP, tracked_betas
from ..fem_modes import (FEMModeMaterials, element_means, face_stack, fem_group_indices, fem_mode_layout,
                         mode_error_indicator, mode_index, nodal_fields, prepare_fem_modes, reshifted_fem_problem,
                         resolved_ring_layout, solve_fem_modes)
from ..harmonic import shown_phasor_fields
from ..index_sensitivity import triangle_wall_traces
from ..mode_dispersion import dispersion_lost_text, dispersion_steps
from ..mode_fields import TriangleModePoints
from ..renderer import ModeRenderer
from .fem_em_base import TriangleEMPhysics
from .modes_2d import (HOST_DIRECT_KINDS, MODE_PERMITTIVITY_ARRAYS, MODE_PERMITTIVITY_SLOTS, MODE_POLARIZATION,
                       _ModeStudyMixin, shift_text)


class FEMModePhysics(_ModeStudyMixin, TriangleEMPhysics):
    """Full-vector cross-section modes at omega on a fem.domain.TriangleDomain: n_modes modes (descending Re beta^2) of
    per-element diagonal eps and mu, solved by the study hooks solve_modes / solve_harmonic; the selected one feeds
    the per-element state and fem_field (nodal values in the element degree)."""
    # ModePhysics' attribute set and study hooks (placement / couplings / studies treat both alike), minus the tensor
    # extras (bend, Bloch, line-block batches, bend overlaps, point_materials: refused on triangles by
    # validation). State fields and source slots are per element (field_dofs: P0).

    name = 'modes'
    bend = None   # a straight guide: the bend_radius setting is refused on triangles
    type_label = 'em_modes'
    tensor_class = 'ModePhysics'
    state_fields = ('e_intensity', 'sz')   # per-element state fields of the selected mode
    permittivity_arrays = MODE_PERMITTIVITY_ARRAYS   # eps_r (= eps_zz), eps_xx, eps_yy
    permittivity_slots = MODE_PERMITTIVITY_SLOTS
    material_names = ModeRenderer.material_names
    renderer_field_infos = ModeRenderer.field_infos
    normal_e, normal_h, tangential_h = ('ex', 'ey'), ('hx', 'hy'), ('hz',)

    def __init__(self, domain, boundary_config, wavelength=1.55e-6, n_modes=4, mode_index=1, n_eff_guess=None,
                 group_index=False, eigen_solver=None, order=2, dispersion_step=None):
        self._init_triangle(domain, boundary_config, MODE_POLARIZATION, MODE_POLARIZATION, order, eigen_solver)
        self._init_mode_study(wavelength, n_modes, mode_index, n_eff_guess, group_index, dispersion_step)
        self._solve_layout = None     # layout of self.modes
        self._solved_materials = None   # FEMModeMaterials of the last solve (mu: recovery of H; error indicator)

    # --- study hooks (+ _ModeStudyMixin) ---

    def select_mode(self, number):
        """Show mode `number` (1-based, clamped to the modes found) in the per-element state and fem_field; zeros
        without modes."""
        self._nodal = None
        if not self.modes:
            self.selected_mode = None
            for values in self.element_fields.values():
                values.fill(0)
            return
        number = min(max(int(number), 1), len(self.modes))
        intensity, flow = element_means(self._solve_layout, self.modes[number - 1], self._solved_materials.mu)
        self._write_element_fields({'e_intensity': intensity, 'sz': flow})
        self.selected_mode = number

    def solve_summary(self):
        """One line on the last solve for the study log; None before."""
        if self.last_solve_seconds is None:
            return None
        info = self.last_solve_info
        degree = 'quadratic' if info['order'] == 2 else 'linear'
        kind = info.get('factor_kind', 'SuperLU')
        if kind.startswith('cuDSS') or kind.startswith(HOST_DIRECT_KINDS):
            if kind.startswith('cuDSS'):   # the eigen solver's factorization cudss / cudss_mixed
                factor = (f'{kind} on the GPU {info["factor_seconds"]:.3g} s, factor + operator '
                          f'{format_bytes(info["factor_device_bytes"])} of device memory')
            else:   # mumps / pardiso (+ _mixed: polished like cudss_mixed)
                factor = (f'{kind} factorisation {info["factor_seconds"]:.3g} s, factor '
                          f'{format_bytes(info["factor_host_bytes"])} of host memory')
            if 'single_residual' in info:
                factor += f', unrefined residual {info["single_residual"]:.2g}'
            if 'rayleigh_change' in info:
                factor += (f', loose solves + Rayleigh quotients (n_eff^2 moved by up to '
                           f'{info["rayleigh_change"]:.2g})')
        else:
            factor = (f'SuperLU factorisation {info["factor_seconds"]:.3g} s, L + U factors '
                      f'{format_bytes(info["factor_host_bytes"])} of host memory')
        return (f'{len(self.modes)} of {self.n_modes} modes at '
                f'{wavelength_label(2.0 * math.pi * C0 / self.solved_omega)}: '
                f'{info["n_unknowns"]:,} unknowns ({degree} elements on {info["n_elements"]:,} triangles), solve '
                f'{self.last_solve_seconds:.3g} s{self._stencil_text()} ({factor}; '
                f'eigs {info["eigen_seconds"]:.3g} s, {info["operator_applications"]} operator applications, '
                f'{info["eigenvalues_converged"]} of {info["eigenvalues_requested"]} eigenvalues to full accuracy, '
                f'{shift_text(info)}{info["pml_modes_dropped"]} PML modes dropped{self._ring_text()})'
                f'{self._follow_text()}')

    def _ring_text(self) -> str:
        """', layer stretch 3.7 of pml_kappa_max 15 (...)' (the lowest face) where resolved_ring_layout lowered it."""
        ring, asked = self._solve_layout.ring, float(self.boundary_config.cpml_kappa_max)
        used = min((ring.kappa_max[face] for face in ring.elements), default=asked)
        return '' if used == asked else (f', layer stretch {used:.3g} instead of pml_kappa_max {asked:g}, which its '
                                         'element layers would not resolve')

    def error_indicator(self):
        """eta^2 per element (float64 (n_elements,)) of the shown mode for mesh refinement (S7.7):
        fem_modes.mode_error_indicator; ValueError before a solve or without modes."""
        if self.selected_mode is None:
            raise ValueError('em_modes on triangles: no solved mode to estimate the mesh error of')
        return mode_error_indicator(self._solve_layout, self.modes[self.selected_mode - 1], self._solved_materials)

    def _solve_once(self, omega):
        """(modes, solve info, warnings, mode dispersions) of one solve at omega on the current materials: the group
        index by Hellmann-Feynman when enabled, or with the dispersion setting full solves at omega (1 + s h) from this
        solve's modes, each mode followed by overlap (cross_section_modes.tracked_betas), n_group from that stencil."""
        materials = self._materials(omega)
        layout, solve = self._searched(materials, omega, self.n_modes, self.n_eff_guess)
        modes = list(solve.modes)
        warnings = list(solve.info['warnings'])
        dispersions = [None] * len(modes)
        if self.dispersion_step is not None and modes:   # the pencil's layout is omega-independent (PEC fixed)
            # one shift reached every mode, or the first of those that the continued search needed
            first_guess = (self.n_eff_guess if len(solve.info['shifts']) == 1
                           else max(complex(mode.n_eff).real for mode in modes))

            def full_search(shifted_omega):
                return solve_fem_modes(layout, self._materials(shifted_omega), shifted_omega, len(modes) + 2,
                                       n_eff_guess=first_guess, start_vector=modes,
                                       eigen_solver=self.eigen_solver)

            step_betas, _infos, step_warnings = tracked_betas(modes, omega, dispersion_steps(self.dispersion_step),
                                                              full_search, lost_text=dispersion_lost_text())
            modes, dispersions = self._stencil_dispersions(modes, omega, step_betas)
            warnings.extend(step_warnings)
        elif self.group_index and modes:   # one solve: the Hellmann-Feynman form of the complex symmetric pencil
            modes, group_warnings = fem_group_indices(layout, self._materials, omega, modes, GROUP_RELATIVE_STEP)
            warnings.extend(group_warnings)
        self._solve_layout = layout
        self._solved_materials = materials
        return modes, solve.info, warnings, dispersions

    def solve_detached(self, omega, n_modes, n_eff_guess=None, mirrors=None):
        """CrossSectionSolve at omega of the current materials on the same mesh (mirrors: {face: kind} of its mirror
        faces, None as they are), leaving modes, selection and monitors untouched (the 2 omega modes of shg_overlap)."""
        omega = float(omega)
        materials, config = self._materials(omega), self._mirrored_config(mirrors)
        layout = None
        if config is not self.boundary_config:
            layout = fem_mode_layout(self.mesh, self.order, config, materials.pec)
        return self._searched(materials, omega, int(n_modes), n_eff_guess, layout, config)[1]

    def _searched(self, materials, omega, n_modes, n_eff_guess, layout=None, boundary_config=None):
        """(layout, CrossSectionSolve) of up to n_modes modes of FEMModeMaterials at omega, the guided ones complete
        (_completed); layout, boundary_config: of a solve with other walls."""
        layout = resolved_ring_layout(layout or self._current_layout(materials.pec), mode_index(materials), omega)
        problem = prepare_fem_modes(layout, materials, omega, n_eff_guess)

        def search_at(index, count):
            return solve_fem_modes(layout, materials, omega, count, eigen_solver=self.eigen_solver,
                                   problem=reshifted_fem_problem(problem, index))

        solve = solve_fem_modes(layout, materials, omega, n_modes, eigen_solver=self.eigen_solver, problem=problem)
        return layout, self._completed(solve, n_modes, omega, n_eff_guess, search_at, boundary_config)

    def wall_traces(self, mask):
        """mode -> index_sensitivity.WallTrace on the walls of a host bool per-element mask."""
        return triangle_wall_traces(self, mask)

    def _new_mode_points(self, omega):
        return TriangleModePoints(self._solve_layout, self._materials)

    def _face_stacks(self, omega):
        materials = self._materials(omega)
        return lambda face: face_stack(self.mesh, materials, face)

    def _passive(self, omega) -> bool:
        materials = self._materials(omega)
        return all(bool(np.all(values[~materials.pec].imag <= 0.0))
                   for values in (materials.eps_xx, materials.eps_yy, materials.eps_zz, materials.mu))

    def inject_source(self, name, array):
        self._index_changes()
        super().inject_source(name, array)

    def materials_changed(self, names) -> None:
        self.permittivity_writes += 1   # every solve reads the MaterialGrid afresh

    # --- TriangleEMPhysics hooks ---

    def _has_shown_field(self) -> bool:
        return self.selected_mode is not None

    def _shown_nodal_fields(self, nodal_dofs) -> dict:
        fields = nodal_fields(self._solve_layout, self.modes[self.selected_mode - 1], self._solved_materials.mu,
                              nodal_dofs)   # ModeRenderer fields: Re of the six components, moduli, S_z
        parts = {'re': np.real, 'im': np.imag, 'abs': np.abs, 'phase': np.angle}
        return {**shown_phasor_fields(fields, ('ex', 'ey', 'ez'), ('hx', 'hy', 'hz'), abs_parts=False, sz=True),
                **{f'{name}_{part}': value(values) for name, values in fields.items()
                   for part, value in parts.items()}}

    def _outline_materials(self) -> tuple:
        materials = self._solved_materials
        return (np.stack([materials.eps_xx, materials.eps_yy, materials.eps_zz], axis=1), materials.mu, materials.pec)

    def _last_unknowns(self):
        return None if self.last_solve_info is None else self.last_solve_info['n_unknowns']

    def _extra_counters(self) -> dict:
        return {'modes_found': self.n_modes_found, 'solve_seconds': self.total_solve_seconds}

    def _build_layout(self, pec):
        return fem_mode_layout(self.mesh, self.order, self.boundary_config, pec)

    def _materials(self, omega):
        """FEMModeMaterials at omega: host complex128 per-element eps_xx / eps_yy / eps_zz (sigma_e, poles) and mu
        (sigma_m), host bool PEC elements."""
        eps, mu, pec = self._element_materials(omega)
        return FEMModeMaterials(eps_xx=eps['eps_xx'], eps_yy=eps['eps_yy'], eps_zz=eps['eps_r'], mu=mu, pec=pec)
