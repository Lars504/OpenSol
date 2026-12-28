"""How strongly light sees each wave of a film in an eigenfrequency study: the table that comes by itself when the model
has light."""
# Every light of the film: that of its optomechanical_coupling features with their settings, else each typed resonance
# and each optical physics on its mesh with the defaults of that feature. The numbers are those of
# optomechanics.FilmOptomechanicalCoupling.evaluate, the table of an optomechanics study, on copies: a feature keeps its
# own table empty here. Overlap integrals only; the study has solved the light beside the film.
import copy
import math

from .optomechanics import (COUNTER_PROPAGATING, FORWARD, JOINT_COLUMNS, RATE_COLUMN, SEEN, TURNED_COLUMNS,
                            FilmOptomechanicalCoupling)

SHIFT_COLUMN = 'light_shift_per_nm'
COLUMNS = (('resonance_number', '1'), ('frequency', 'Hz'), ('light', ''), ('light_resonance', '1'),
           ('seen_by_light', ''), (SHIFT_COLUMN, 'Hz/nm'), ('g0', 'Hz'), ('zero_point_motion', 'm'))
HEAT_COLUMNS = (('heat_in_phase', '1'), ('heat_delayed', '1'), ('onset_photon_number', '1'))    # with light_heating
REASON = ('reason', '')                        # the last column
_TWO_PI, _NANO = 2.0 * math.pi, 1e-9


class LightCoupling:
    """solver.light_coupling. physics: () -> {name: solver}; optical: names of the optical physics that pair with this
    film; eps_helium: of a coupling that is no feature; solid_coupling(name, number, scattering) -> the
    mechanics.optomechanics.OptomechanicalCoupling with the defaults of the feature for the vibrating solid."""

    def __init__(self, solver, physics, optical, eps_helium, solid_coupling):
        self.solver, self._physics, self.optical = solver, physics, tuple(optical)
        self.eps_helium, self._solid_coupling = eps_helium, solid_coupling
        self._found = None                     # (eigen solves it was made of, table)

    # ---- the lights ----
    def _couplings(self) -> list:
        """[(name of the light, copy of its coupling, whether it is a feature)]."""
        features = self.solver.optomechanical_couplings
        found = [(coupling.optical_physics.rpartition('.')[2], copy.copy(coupling), True) for coupling in features]
        named = {coupling.optical_physics if coupling.typed_light is None else (name,) for name, coupling, _ in found}
        for name in self.solver.typed_lights:
            if (name,) not in named:
                found.append((name, FilmOptomechanicalCoupling(
                    name, name, 1, eps_helium=self.eps_helium, film_order=self.solver.azimuthal_order,
                    typed_light=lambda name=name: self.solver.typed_lights[name]), False))
        for name in self.optical:
            if name not in named:
                number, scattering = self._fitting(self._physics()[name])
                found.append((name, FilmOptomechanicalCoupling(
                    name, name, number, eps_helium=self.eps_helium, scattering=scattering,
                    film_order=self.solver.azimuthal_order), False))
        return found

    def _fitting(self, optical) -> tuple:
        """(resonance number, scattering): resonance 1, the one nearest its wavelength setting; under waves of order
        m >= 1 the first one that they turn around, if there is any."""
        order, solve = self.solver.azimuthal_order, getattr(optical, 'eigen_solve', None)
        for number, resonance in enumerate(() if solve is None else solve.resonances, 1):
            light = getattr(resonance, 'azimuthal_order', None)
            if order and light and 2 * abs(int(light)) == order:
                return number, COUNTER_PROPAGATING
        return 1, FORWARD

    # ---- the table ----
    def table(self) -> dict:
        """Of the last eigen solves, kept until one of them is new."""
        solves = [self.solver.eigen_solve, *(self._physics()[name].eigen_solve for name in self.optical)]
        if self._found is None or any(old is not new for old, new in zip(self._found[0], solves)):
            self._found = solves, self._make()
        return self._found[1]

    def _make(self) -> dict:
        parts, notes, warnings = [], [], []
        for name, coupling, is_feature in self._couplings():
            coupling.reference_point = None    # per nm of the largest height for every light
            coupling.tells_orders = False      # the reason does
            try:
                table, told = self._evaluate(name, coupling, is_feature)
                warnings += [text for level, text in told if level == 'warning']
                notes.append(self._about(name, coupling, is_feature, table))
            except ValueError as error:        # this light and this film do not go together: nobody asked for it
                table = None
                warnings.append(f"light '{name}': how strongly it sees the waves is not known: "
                                + str(error).replace(f'{coupling.label}: ', ''))
            parts.append((name, coupling, table))
        columns = self._columns([table for _, _, table in parts if table is not None])
        rows = [row for part in parts for row in self._rows(*part, [column for column, _ in columns])]
        return {'kind': 'table', 'columns': [name for name, _ in columns], 'units': [unit for _, unit in columns],
                'rows': rows, 'normalisation': 'largest thickness change' if self.solver.wall_motion is None else
                'larger of thickness change and displacement of the solid under the film',
                'warnings': list(dict.fromkeys(warnings)), 'notes': notes}

    def _evaluate(self, name, coupling, is_feature) -> tuple:
        """(table, its messages)."""
        optical, solver = coupling.typed_light or self._physics()[coupling.optical_physics], self.solver
        if coupling.typed_light is None and optical.eigen_solve is None:
            raise ValueError('its resonances are not solved in this study: add it to solved_physics')
        told = []
        if coupling.scattering == COUNTER_PROPAGATING and not self._turns(coupling, optical):
            coupling.scattering = FORWARD      # exactly 0, as is the turning; the reason names both orders
        if solver.wall_motion is not None and coupling.typed_light is None:
            solid = solver.solid_physics
            own = [copy.copy(own) for own in solid.optomechanical_couplings
                   if own.optical_physics == coupling.optical_physics and own.optical_mode == coupling.optical_mode
                   and own.counter_propagating == (coupling.scattering == COUNTER_PROPAGATING)]
            if not own:
                own = [self._solid_coupling(coupling.optical_physics, coupling.optical_mode, coupling.scattering)]
                own[0].optical_normalisation = coupling.optical_normalisation
            for one in own:
                one.evaluate(optical, solid)
                told += one.messages
                parts = one.table['columns'].index('g_om_photoelastic')
                if one.photoelastic and not any(row[parts] for row in one.table['rows']):
                    told.append(('warning', f"no photoelastic part of '{solver.solid_name}' in g0_solid: its material "
                                            'has no photoelastic_p11, _p12'))
            coupling.solid_couplings = own
        table = coupling.evaluate(optical, solver)
        return table, [*told, *coupling.mode_messages, *coupling.messages]

    def _turns(self, coupling, optical) -> bool:
        """The waves of this film have the order that turns the light around."""
        resonances = optical.eigen_solve.resonances
        if not 1 <= coupling.optical_mode <= len(resonances):
            return True                        # evaluate says what is missing
        order = getattr(resonances[coupling.optical_mode - 1], 'azimuthal_order', None)
        return not order or 2 * abs(int(order)) == self.solver.azimuthal_order

    def _about(self, name, coupling, is_feature, table) -> str:
        """The light in one line."""
        text = (f"light '{name}': {table['optical_wavelength'] * 1e9:.6g} nm"
                + (f", order {table['optical_azimuthal_order']}" if table['optical_azimuthal_order'] else '')
                + f"; a film 1 nm thicker everywhere shifts it by {table['uniform_g_om'] * _NANO / _TWO_PI:.4g} Hz")
        if coupling.typed_light is None and not is_feature:
            count = len(self._physics()[coupling.optical_physics].eigen_solve.resonances)
            if count > 1:
                text += (f'. Resonance {coupling.optical_mode} of {count} is taken: an optomechanical_coupling of the '
                         'film with another optical_mode takes that one')
        return text

    def _columns(self, tables) -> tuple:
        columns = COLUMNS
        turned = any(table['scattering'] == COUNTER_PROPAGATING for table in tables)
        if turned:
            columns += ((RATE_COLUMN, 'Hz'),)
        if self.solver.wall_motion is not None:
            columns += tuple(entry for entry in JOINT_COLUMNS if entry[0].startswith('g0'))
            columns += TURNED_COLUMNS if turned else ()
        if any(HEAT_COLUMNS[0][0] in table['columns'] for table in tables):
            columns += HEAT_COLUMNS
        return columns + (REASON,)

    def _rows(self, name, coupling, table, columns) -> list:
        rows = []
        for index, resonance in enumerate(self.solver.eigen_solve.resonances):
            values = {'resonance_number': resonance.number, 'frequency': resonance.frequency, 'light': name,
                      'light_resonance': coupling.optical_mode, 'seen_by_light': SEEN[3], 'reason': 'see the warnings'}
            if table is not None:
                found = dict(zip(table['columns'], table['rows'][index]))
                seen, reason = coupling.sight[index]
                values = {**found, **values, 'seen_by_light': seen, 'reason': reason,
                          SHIFT_COLUMN: found['g_om'] * _NANO / _TWO_PI}
            rows.append([values.get(column, math.nan) for column in columns])
        return rows
