"""WavelengthRerun: the members by which a frequency-domain EM solver takes the next value of a reused sweep build
(SweepSpec.reuse_build): a new wavelength setting, and records as a fresh build has them."""
import math

from ...core.constants import C0
from .materials import material_solution_state, restore_material_solution

# appended to the help of the `wavelength` settings that follow a reused sweep build
WAVELENGTH_RERUN_HELP = (' A reuse_build sweep over it solves every value on one build and mesh (an auto mesh sized by it '
                         'needs wavelength_min, the shortest value).')


class PerSolveRecords:
    """Mixin of a monitor, source or port that keeps records per solve: clear() drops them for a rerun of the kept
    build. record_names: its dicts / lists / sets of records, replaced by empty ones (a result read before keeps its
    own); a class that holds more of a solve extends clear()."""
    record_names = ()

    def clear(self):
        for name in self.record_names:
            setattr(self, name, type(getattr(self, name))())


class WavelengthRerun:
    """Mixin (solver_hooks.RerunSolver) of a solver with a settable `omega` that assembles eps(omega), absorbing layers,
    sources and port modes at every solve of a new omega."""
    # A monitor of such a solver has clear(): its records per omega dropped, and a port's followed mode, so that the
    # next solve selects mode_number afresh. A source with records has one too. Nothing else of a solve may stay: a
    # class that keeps more drops it in _forget_solves. Factors stay: each is keyed by omega and the materials.
    rerun_refuses_loops = True   # sweep_reuse.refused_reruns: the permittivity keeps what a coupling wrote last
    setting_omega = None         # omega of the wavelength setting (follow_wavelength_setting); None: a script's solver
    _known_port_warnings = None  # texts logged at the build, while port warnings of a rerun are to be told
    _ports_start_over = False    # True until the first port solves of a rerun (_start_ports)
    _start_materials = None      # materials.material_solution_state of the build (keep_start_materials)

    def set_wavelength(self, wavelength):
        """Vacuum wavelength [m] of the setting for the next run."""
        wavelength = float(wavelength)
        if not (math.isfinite(wavelength) and wavelength > 0.0):
            raise ValueError(f'{type(self).__name__} wavelength must be finite and > 0 [m], got {wavelength!r}')
        self.setting_omega = 2.0 * math.pi * C0 / wavelength
        self._set_omega(self.setting_omega)

    def reset_records(self):
        """RerunSolver: omega back to the setting (a frequency_domain run left its last one), the records of every
        monitor and source dropped; the next study hook solves."""
        if self.setting_omega is not None:
            self._set_omega(self.setting_omega)
        self._clear_records()
        self.solved_omega = self.eigen_solve = self.selected_resonance = None
        if self._known_port_warnings is None:
            self._known_port_warnings = set(self.finalize_warnings)
        self._ports_start_over = True
        self._forget_solves()
        if self._start_materials is not None:   # the ports start on the materials before any coupling, as at finalize
            shown = material_solution_state(self, self._start_materials['arrays'])
            restore_material_solution(self, self._start_materials)
            self._mark_system_dirty()
            self._start_ports()
            restore_material_solution(self, shown)
            self._mark_system_dirty()

    def keep_start_materials(self):
        """Before the first run of a kept build whose materials couplings write: a host copy of the arrays as they are,
        for the ports of the later reruns (their modes follow the first one, its phase too)."""
        if self._port_items():
            names = (*self.permittivity_arrays, 'sigma_e')
            registered = self.domain.materials.property_names()
            self._start_materials = material_solution_state(self, [name for name in names if name in registered])

    def rerun_refusal(self) -> str:
        """Why a rerun would not start as a new build does; '' when it does (sweep_reuse.refused_reruns)."""
        if getattr(self, 'phase_change_media', None):
            return 'its phase_change_medium keeps the crystallinity of the last run'
        return ''

    def _set_omega(self, omega):
        """New omega of the next solve."""
        self.omega = omega

    def _clear_records(self):
        """clear() of every source that has one and of every monitor."""
        for source in self.sources:
            clear = getattr(source, 'clear', None)
            if clear is not None:
                clear()
        for monitor in self.monitors:
            monitor.clear()

    def _forget_solves(self):
        """What the class keeps of a solve besides the records."""
        return

    def _port_items(self) -> list:
        """The mode sources and monitors whose modes finalize solves (none here)."""
        return []

    def _solve_ports_at(self, ports, omega):
        """Solve and judge the ports at omega as finalize does."""
        for port in ports:
            port.solve(self, omega)

    def _start_ports(self):
        """Once per rerun, before its first solve: the ports at the omega of the setting, as finalize solves them; the
        later omegas follow their cells and modes."""
        starts, self._ports_start_over = self._ports_start_over, False
        ports = self._port_items() if starts else ()
        if ports:
            self._solve_ports_at(ports, self.setting_omega or self.omega)
            self._tell_port_warnings(ports)

    def _tell_port_warnings(self, ports):
        """The warnings of the port modes of a rerun as run warnings, each text once (a build logs them at finalize)."""
        known = self._known_port_warnings
        if known is None:
            return
        for port in ports:
            for text in port.warnings:
                if text not in known:
                    known.add(text)
                    self.runtime_warnings.append(text)


def follow_wavelength_setting(ctx, physics_spec, settings_values, solver):
    """In the create of a type whose 'wavelength' setting follows_parameters: a reused sweep build re-sets it
    (solver.set_wavelength). Also in a frequency_domain study, whose own wavelengths override the setting:
    sweep_reuse.unfollowed_values expects a follower for every flagged value that a live parameter reaches."""
    if isinstance(solver, WavelengthRerun):
        solver.setting_omega = 2.0 * math.pi * C0 / float(settings_values['wavelength'])
    ctx.follow_parameters(physics_spec.settings, settings_values, ('wavelength',), solver.set_wavelength, solver,
                          f"physics '{physics_spec.name}' wavelength")
