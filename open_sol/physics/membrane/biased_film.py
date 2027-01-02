"""Electrodes and static loads of the membrane solvers (BiasedFilm, a mixin of MembraneBase): builds the RestShape, brings the
harmonic system to it, drives and records the electrodes, tables per mode, the pull-in curve."""
import math
from dataclasses import replace

import numpy as np

from ...core.model_check import model_check_of
from .electrode import (RIM_CONSEQUENCE, RIM_WARN, SIDES, WAVE_CONSEQUENCE, WAVE_WARN, Electrode, ElectrodeFilm)
from .rest_shape import RestShape

PORT_DEFLECTION = 0.01     # |w0| at a port cut / largest |w0| above which to warn
FILM_GAP_CHANGE = 0.03     # |w0| / gap of a squeeze film above which to warn
RINGING_WARN = 100.0       # ringing of the film from the start of a time run / amplitude of a wave sent in
DOUBLE_WARN = 1.0          # part of the motion at 2 omega in the Duffing coefficient / that of the steady one


class BiasedFilm:
    """The electrode side of a membrane solver; prepare (MembraneBase) sets electrodes, _static_pressure, _rest,
    _rest_tension, _rest_extension, pull_in."""

    # ---- features ----
    def add_electrode(self, name, element_mask, gap, side='below', *, dielectric=0.0, bias=0.0, ac=0.0,
                      time_function=None) -> Electrode:
        """An electrode.Electrode in front of the masked elements (field-shaped or per element)."""
        if side not in SIDES:
            raise ValueError(f"{self._label()}: electrode '{name}': side must be {' or '.join(SIDES)}, got {side!r}")
        gap, dielectric = float(gap), float(dielectric)
        if not (math.isfinite(gap) and gap > 0.0 and math.isfinite(dielectric) and dielectric >= 0.0):
            raise ValueError(f"{self._label()}: electrode '{name}': gap must be > 0 m and the dielectric >= 0, got {gap!r}, "
                             f'{dielectric!r}')
        elements = self._masked_elements(element_mask) & self._stretch_window() & ~self._read_coefficients().hole
        if not elements.any():
            raise ValueError(f"{self._label()}: electrode '{name}' faces no film")
        for other in self.electrodes:
            if other.side == side and (other.elements & elements).any():
                raise ValueError(f"{self._label()}: electrodes '{other.name}' and '{name}' lie {side} the same film: leave a "
                                 'space between electrodes of one side')
        electrode = Electrode(str(name), elements, side, gap, dielectric, float(bias), complex(ac), time_function)
        self.electrodes.append(electrode)
        self._discard_system()
        return electrode

    def add_static_pressure(self, element_mask, pressure) -> None:
        """A constant pressure [Pa] along +z on the masked elements (number or per element): the film rests deflected."""
        elements = self._masked_elements(element_mask)
        values = np.zeros(self._n_elements()) if self._static_pressure is None else self._static_pressure.copy()
        added = np.where(elements & self._stretch_window(), pressure, 0.0)
        if not np.all(np.isfinite(added)):
            raise ValueError(f'{self._label()}: static_pressure is not finite in every element')
        self._static_pressure = values + added
        if self.dynamics is not None:      # a constant load
            self._record_load(None, 'pressure', added.astype(np.complex128))
        self._discard_system()

    def _masked_elements(self, element_mask) -> np.ndarray:
        from ...core.backend import to_host
        mask = np.asarray(to_host(element_mask))
        return mask.reshape(-1) != 0 if mask.size == self._n_elements() else self._element_values(mask) != 0.0

    @property
    def has_rest_shape(self) -> bool:
        """An electrode or a static pressure: the film may rest deflected."""
        return bool(self.electrodes) or self._static_pressure is not None

    # ---- the rest shape ----
    def _guide_coefficients(self, coefficients):
        """`coefficients` with the tension of the flat film: a guide beyond a port does not rest deflected."""
        if self._rest_tension is None:
            return coefficients
        flat = self._flat_coefficients
        return replace(coefficients, tension_xx=flat.tension_xx, tension_yy=flat.tension_yy, tension_xy=flat.tension_xy,
                       tension_field=flat.tension_field, at_rest=flat.at_rest, typed=flat.typed)

    def _forget_rest(self) -> None:
        self._rest = self._rest_tension = self._rest_extension = None
        self._coefficients_dirty = True

    def _bring_to_rest(self) -> None:
        """Before a harmonic system is used: the rest shape at the bias, kept until a coefficient, condition or load
        changes; the coefficients are then those of the stretched film."""
        if self.dynamics is not None or not self.has_rest_shape or (self._rest is not None and not self._coefficients_dirty):
            return
        self._forget_rest()
        rest = self._new_rest_shape()
        rest.solve()
        self._flat_coefficients = self._read_coefficients()
        if rest.deflected and np.any(self._read_coefficients().beta) and rest.stretch is not None:
            model_check_of(self.domain).refuse(
                f'{self._label()}: rayleigh_beta of a film that rests deflected and stretches', 'the viscous damping of the '
                'stretching by the motion is left out: use rayleigh_alpha, or loss_factor and stretching_loss_factor',
                key=(self.name, 'rest shape', 'beta'))
        self._rest, self._rest_tension = rest, rest.raised(self._n_elements())
        self._coefficients_dirty = True
        self._read_coefficients()
        self._check_rest(rest)

    def _electrode_film(self, system) -> ElectrodeFilm:
        images = self._mirror_images(system)
        evaluations = [self._electrode_points(system, electrode.elements) for electrode in self.electrodes]
        factors = [1.0 if images is None else float(images[system.film_ids[matrix.indices]].max())
                   for matrix, _, _ in evaluations]
        return ElectrodeFilm(self.electrodes, evaluations, system.film_free, factors)

    def _start_shape(self, system, t, load) -> np.ndarray:
        """Free-dof equilibrium of a time run at t [s] under the free-dof load and V(t)."""
        rest = self._new_rest_shape(system, load)
        if rest.film is not None:
            rest.film.bias = np.array([electrode.voltage(t) for electrode in self.electrodes])
            rest._control_point()
        rest.solve()
        return rest.point.w

    def electrode_series(self, electrode) -> tuple:
        """(times [s], {electrode.TimeElectrodes.SERIES: array}) of a time run."""
        if self.stepper is None:
            raise ValueError(f"{self._label()}: electrode '{electrode.name}' has no record (run a time_dependent study)")
        return self.stepper.electrodes.series(electrode)

    def _new_rest_shape(self, system=None, load=None) -> RestShape:
        """The RestShape of the film on its real static system (the coefficients must be those of the flat film), or on the
        given one of a time run with its free-dof load."""
        if getattr(self, 'bloch_wavenumbers', None):
            raise ValueError(f'{self._label()}: electrodes and static_pressure need a film without periodic axes')
        if self._face_odd_mirrors or getattr(self, '_odd_edge_sets', None):
            raise ValueError(f'{self._label()}: electrodes and static_pressure deflect the film evenly about a mirror plane: '
                             'antisymmetry (and parity_sectors) cannot hold the rest shape; draw the whole film')
        system = self._static_system() if system is None else system
        free = system.film_free
        film = self._electrode_film(system) if self.electrodes else None
        if load is None:
            load = np.zeros(free.size)
        if self._static_pressure is not None and self.dynamics is None:
            values = self._static_pressure.astype(np.complex128)
            load = np.asarray(self._group_load(system, [('pressure', (values,))])).real[free]
        stretch, moduli = None, self._stretching_moduli()
        if moduli is not None:
            elements = self._stretching_elements(moduli[0])
            if (elements & self._stretch_window()).any():
                stretch = self._new_stretching(system, elements, *moduli, condense=False)
        shown = np.zeros(self._n_full(), dtype=bool)
        shown[self._displacement_dofs()] = True
        rest = RestShape(self._label(), system, film, stretch, load, self._static_factorizer(system),
                         shown[system.film_ids[free]])
        line = self._dof_points().shape[1] == 1
        rest.unit = 'F/m' if line and self._widths is None else 'F'
        return rest

    def _static_system(self):
        """The film without losses, PML stretch and ports: an absorbing ring is film held at its outer side."""
        flat = self._read_coefficients()
        zero = np.zeros(self._n_elements())
        kept = getattr(self, 'axial_wavenumber', None)
        try:
            if kept:
                self.axial_wavenumber = 0.0
            system = self._new_system(None, ports=False)
            self._apply_coefficients(system, replace(flat, loss=zero, lossy=False, alpha=zero, beta=zero, bending_loss=zero))
            system.ensure_assembled()
        finally:
            if kept:
                self.axial_wavenumber = kept
        return system

    def _extend_system(self, system) -> None:
        """Give a harmonic system the terms of the rest shape and the drive of the electrodes."""
        rest = self._rest
        if self._rest_extension is None:
            self._rest_extension = rest.extension()
        system.set_extension(self._rest_extension)
        system.ensure_assembled()
        if not (np.array_equal(system.film_free, rest.free) and np.array_equal(system.film_ids, rest.system.film_ids)):
            raise RuntimeError(f'{self._label()}: the rest shape has another numbering than the harmonic system')
        load = np.zeros(system.values.size, dtype=np.complex128)
        if self.electrodes:
            load[system.film_ids[rest.free]] = [electrode.ac for electrode in self.electrodes] @ self._transduction()
        system.set_frequency_load(load if load.any() else None)

    def _transduction(self) -> np.ndarray:
        """(electrodes, free dofs) eta [N/V] of the drawn film at rest."""
        return self._rest.film.transduction(self._rest.point.gaps, self._rest.film.bias)

    def rest_deflection(self) -> np.ndarray | None:
        """Full-numbering w [m] of the rest shape (None before a solve about one)."""
        rest = self._rest
        return None if rest is None else self._spread_rest(rest, rest.point.w)

    def vibration_rest(self):
        """The rest_shape.RestShape a nonlinear_vibration study solves about: of a film that is deflected or under a bias; None
        for one at rest flat."""
        rest = self._rest
        if rest is None or not (rest.deflected or (rest.film is not None and rest.film.bias.any())):
            return None
        return rest

    def current_unit(self) -> str:
        """Of an electrode: a 1D strip per m along y."""
        return 'A/m' if self._dof_points().shape[1] == 1 and self._widths is None else 'A'

    def motional_charges(self, vectors) -> np.ndarray:
        """(electrodes, columns) charge [C] that the motion drives, whole film, first order in it: eta . W of free-dof columns."""
        film, count = self._rest.film, self._rest.free.size
        return film.images[:, None] * (self._transduction() @ vectors[:count])

    def _spread_rest(self, rest, w) -> np.ndarray:
        return np.real(rest.system._spread(free_vector=w)).astype(np.complex128)

    # ---- checks ----
    def _check_rest(self, rest) -> None:
        check = model_check_of(self.domain)
        largest = float(np.abs(rest.point.w[rest.displacements]).max(initial=0.0))
        for electrode in self.electrodes:
            self._check_rim(electrode)
        if not largest:
            return
        for film in getattr(self, 'squeeze_films', ()):
            gap = film.inputs['gap']
            if largest > FILM_GAP_CHANGE * gap:
                check.warn(f'{self._label()}: the film rests deflected by up to {largest:.3g} m', 'the squeeze film keeps the '
                           f'gap of the flat film ({gap:.3g} m), so its damping and stiffness are off (they go with 1 / '
                           'gap^3)', key=(self.name, 'rest shape', 'squeeze film'))
        if getattr(self, '_ports', None):
            shown = np.abs(self._spread_rest(rest, rest.point.w))
            flat = np.hypot(self._flat_coefficients.tension_xx, self._flat_coefficients.tension_yy).max()
            for port in self._ports:
                edges = self._port_span(port, self._default_elements() & ~self._read_coefficients().hole)[0]
                raised = (0.0 if self._rest_tension is None else
                          float(np.abs(self._rest_tension[self.domain.mesh.edge_elements[edges].max(axis=1)]).max()))
                there = float(shown[np.unique(self.domain.mesh.edges[edges])].max())
                causes = []
                if there > PORT_DEFLECTION * largest:
                    causes.append(f'deflected there by up to {there:.3g} m, {100.0 * there / largest:.2g} % of its largest '
                                  'deflection')
                if raised > PORT_DEFLECTION * flat:
                    causes.append(f'tension raised there by up to {100.0 * raised / flat:.2g} %')
                if causes:
                    check.warn(f"{self._label()}: port '{port['name']}': the film at the port is not flat "
                               f"({'; '.join(causes)})", 'the guide beyond a port is a flat film with '
                               'its tension at rest, so the port reflects a little: draw more of the guide between the '
                               'electrode or the static pressure and the port', key=(self.name, 'rest shape', port['name']))
        if rest.stretch is not None and not rest.stretch.lossy and self._read_coefficients().bending_lossy:
            check.warn(f'{self._label()}: the film rests deflected, so that its vibration stretches it in first order, and '
                       'stretching_loss_factor is not set', 'Q factors count no loss of that stretching and come out too high: '
                       'set stretching_loss_factor (usually the value of bending_loss_factor)',
                       key=(self.name, 'rest shape', 'stretching loss'))

    def _check_rim(self, electrode) -> None:
        share = 2.0 * electrode.electrical_gap / (math.pi * self._region_width(electrode.elements))
        if share > RIM_WARN:
            model_check_of(self.domain).warn(
                f"{self._label()}: electrode '{electrode.name}' is narrow against its gap of {electrode.electrical_gap:.3g} m "
                f'(local parallel plates; field beside it about {100.0 * share:.2g} % of the force)', RIM_CONSEQUENCE,
                key=(self.name, 'electrode rim', electrode.name))

    def _judge_waves(self, omega) -> None:
        """Warn where waves at omega [rad/s] are not long against the gap of an electrode with a bias."""
        coefficients = self._read_coefficients()
        for electrode in self.electrodes:
            speed = coefficients.wave_speed(electrode.elements, omega)
            share = (omega / speed * electrode.electrical_gap) ** 2 / 3.0 if speed > 0.0 else 0.0
            if electrode.bias and share > WAVE_WARN:
                model_check_of(self.domain).warn(
                    f"{self._label()}: electrode '{electrode.name}': at {omega / (2.0 * math.pi):.4g} Hz the waves of the film "
                    f'are short against the gap of {electrode.electrical_gap:.3g} m ((q g)^2 / 3 = {share:.2g})',
                    WAVE_CONSEQUENCE, key=(self.name, 'electrode waves', electrode.name, self._reruns))

    def _judge_ringing(self, port) -> None:
        """Warn where a time run starts with a jolt far above the wave a time-domain port sends in: the film then rings at its
        own frequencies, and the port reads what of it lies near the carrier as part of the wave. Size of the ringing: the
        largest speed in front of the electrodes over the first two carrier periods / the carrier's omega."""
        if not (port.incident_mode and port.amplitude and self.electrodes and self.stepper.n_steps):
            return
        amplitude = abs(port.amplitude)
        for electrode in self.electrodes:
            times, series = self.stepper.electrodes.series(electrode)
            early = max(int(np.searchsorted(times, times[0] + 4.0 * math.pi / port.omega)), 2)
            speed = np.abs(np.diff(series['deflection'][:early]) / np.diff(times[:early])).max()
            ringing = float(speed) / port.omega
            if ringing > RINGING_WARN * amplitude:
                model_check_of(self.domain).warn(
                    f"{self._label()}: port '{port.name}' sends in a wave of {amplitude:.3g} m, and the sudden start of the "
                    f"voltages makes the film ring by about {ringing:.2g} m at electrode '{electrode.name}'",
                    'until that has died out, the ports read its part near the carrier as wave (no time step removes it): '
                    'run longer before you read the waves, send in a larger wave, or subtract outgoing_<n> of the same run '
                    'with amplitude 0',
                    key=(self.name, 'ringing', port.name))
                return

    def _judge_rest(self, solve) -> None:
        if self._rest is not None and self.electrodes and solve.resonances:
            self._judge_waves(max(abs(float(np.real(resonance.omega))) for resonance in solve.resonances))

    # ---- driven response ----
    def _record_electrodes(self, system, frequency) -> None:
        """Voltage and charge change of every electrode at a solved frequency (whole film)."""
        if self._rest is None or not self.electrodes:
            return
        self._judge_waves(2.0 * math.pi * frequency)
        film, rest = self._rest.film, self._rest
        ids = system.film_ids[rest.free]
        scale = np.real(system._physical_values(np.ones(system.values.size, dtype=np.complex128)))[ids]
        rows = self._transduction() / scale
        moved = system.linear_output(('electrodes',), lambda values: rows @ values[ids])
        capacitances = film.capacitances(rest.point.gaps)
        for index, electrode in enumerate(self.electrodes):
            motional = complex(film.images[index] * moved[index])
            electrode.records.append((float(frequency), electrode.ac, capacitances[index] * electrode.ac + motional, motional))

    def _clear_electrode_records(self) -> None:
        for electrode in self.electrodes:
            electrode.records.clear()

    # ---- tables ----
    def electrode_state(self, electrode) -> dict:
        """voltage [V], deflection [m] (largest in front of the electrode, towards it positive), charge, capacitance and
        the force towards it of the whole film at rest; {} before a solve about the rest shape."""
        if self._rest is None:
            return {}
        return self._state_at(self._rest, self._rest.point, 1.0, electrode)

    def _state_at(self, rest, point, factor, electrode) -> dict:
        film = rest.film
        index = self.electrodes.index(electrode)
        points = film.owner == index
        moved = (film.rest_gap - point.gaps)[points]
        voltages = factor * film.bias
        capacitance = float(film.capacitances(point.gaps)[index])
        force = film.images[index] * float((film.weights * film._strength(voltages) / (2.0 * point.gaps ** 2))[points].sum())
        return {'voltage': float(voltages[index]), 'deflection': float(moved[np.argmax(np.abs(moved))]),
                'charge': capacitance * float(voltages[index]), 'capacitance': capacitance, 'force': force}

    def electrode_modes(self, electrode) -> dict | None:
        """{column: array} per resonance of the last eigen solve: frequency, transduction eta [N/V] of the shape at 1 m peak
        (whole film), modal_mass, motional_capacitance eta^2 / k, motional_inductance m / eta^2, coupling_factor C_m /
        (C_0 + C_m)."""
        if self._rest is None or self.eigen_solve is None:
            return None
        system, index = self.system, self.electrodes.index(electrode)
        film, count = self._rest.film, self._rest.free.size
        eta = self._transduction()[index] * film.images[index]
        static = float(film.capacitances(self._rest.point.gaps)[index])
        mass, images = system.pencil.part('mass'), self._mirror_images(system)
        rows = []
        for resonance in self.eigen_solve.resonances:
            unit, omega = self.unit_mode(system, resonance), float(np.real(resonance.omega))
            if unit is None:
                rows.append([omega / (2.0 * math.pi)] + [math.nan] * 5)
                continue
            vector, top = unit
            whole = 1.0 if images is None else float(images[self._displacement_dofs()][top])
            modal_mass = whole * float(np.real(np.vdot(vector, mass @ vector)))
            coupling = float(np.real(eta @ vector[:count]))
            square = coupling * coupling
            motional = square / (omega * omega * modal_mass) if omega > 0.0 else math.nan
            rows.append([omega / (2.0 * math.pi), abs(coupling), modal_mass, motional,
                         modal_mass / square if square else math.inf, motional / (static + motional)])
        names = ('frequency', 'transduction', 'modal_mass', 'motional_capacitance', 'motional_inductance', 'coupling_factor')
        return dict(zip(names, np.array(rows, dtype=np.float64).reshape(-1, len(names)).T))

    def _rest_duffing(self, system):
        """(row(vector, omega > 0) -> RestShape.duffing of a free vector of the system, release)."""
        rest, count = self._rest, self._rest.free.size
        solve_static, release = rest.static_solver()

        def row(vector, omega):
            matrix = system.pencil.reduced(2.0 * omega)
            extra = system.frequency_terms(2.0 * omega)[0]
            if extra is not None:
                matrix = matrix + extra.tocsr()[system.pencil.free][:, system.pencil.free]
            factor = system.linear_solver.factorize_host(matrix, symmetric=True)

            def solve_double(load):
                full = np.zeros(system.pencil.free.size, dtype=np.complex128)
                full[:count] = load
                return factor.solve_host(full)[:count]
            try:
                return rest.duffing(vector[:count], solve_static, solve_double)
            finally:
                getattr(factor, 'release', lambda: None)()
        return row, release

    # ---- pull-in ----
    def solve_pull_in(self, options):
        """PullInSolver hook: the rest_shape.RestCurve of voltage over deflection through pull-in."""
        if not self.electrodes:
            raise ValueError(f'{self._label()}: an electrostatic_pull_in study needs an electrode feature on the membrane')
        self._forget_rest()
        self.eigen_solve = None
        rest = self._new_rest_shape()
        self._check_slack_film(self._read_coefficients())
        for electrode in self.electrodes:
            self._check_rim(electrode)
        self.pull_in = (rest, rest.curve(int(options['n_points']), float(options['deflection_range'])))
        return self.pull_in[1]

    def select_pull_in_point(self, number=None) -> int:
        """PullInSolver hook: show equilibrium `number` (1-based; None: the pull-in point, else the last one)."""
        if self.pull_in is None:
            raise ValueError(f'{self._label()}: no electrostatic_pull_in solve yet')
        rest, curve = self.pull_in
        if number is None:
            number = next((k for k, point in enumerate(curve.points, 1) if point is curve.fold), len(curve.points))
        self._show_values(self._spread_rest(rest, curve.points[number - 1].w))
        self.selected_resonance = self.response_frequency = None
        self._publish()
        return number

    def pull_in_table(self, electrode) -> dict:
        """{column: array} of electrode_state over the equilibria of the last curve, and the pull-in point's index."""
        rest, curve = self.pull_in
        rows = [self._state_at(rest, point, point.factor, electrode) for point in curve.points]
        return {name: np.array([row[name] for row in rows]) for name in rows[0]}
