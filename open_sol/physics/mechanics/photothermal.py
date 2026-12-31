"""Force of the absorbed light on the vibrations of a solid through heat: the light heats the solid, the heat spreads
while the solid vibrates, and thermal expansion pushes each mode (host numpy). LightHeating is the runtime of the
light_heating feature, add_heat extends the table of an optomechanical_coupling (triangles in (r, z), tetrahedra)."""
# exp(+j omega t), Q the shape of a mode as in the coupling table, x its amplitude, n photons.
#
# Radiation force. The energy hbar omega_c(x) n of the light gives F = -hbar g_om n, g_om = d omega_c / dx [rad/s/m] of
# the table: moving boundary AND photoelastic part (electrostriction belongs to the force as it belongs to the shift),
# the g_om behind g0.
# Heat force. theta [K] takes the stress beta theta from the solid (beta = C : alpha, thermoelastic.py), so the
# generalised force on x is F = + int beta : eps(Q) theta dV = b . theta, with
#   (K_T + j omega C_T) theta = P q,   P = hbar omega_L kappa_abs n the absorbed power, q the load of 1 W, hence
#
#   zeta = - omega_L kappa_abs  b^T (K_T + j omega C_T)^-1 q / g_om.
#
# A disk that heats grows, which lowers omega_c: g_om < 0, zeta(0) > 0, and Im zeta < 0: the force lags behind the
# light. No power of Q's sign or size is left in zeta. Mirror planes: b, K_T, C_T and q are integrals over the DRAWN
# part. The force on the whole body is f x b . theta, and the drawn part takes P / f of the heat (f = mirror_factor), so
# with q = 1 W in the drawn part f drops out of zeta; in the temperature it stays: theta = (P / f) (...)^-1 q.
#
# Reciprocity. K_T and C_T are symmetric, so one solve per mode, G b with G = (K_T + j omega C_T)^-1, gives zeta for any
# place of the heat. The same field is the temperature the vibration makes by itself, theta_m = -j omega T0 G b x: the
# one of thermoelastic damping (heat source -j omega T0 beta : eps).
# Second reading. That temperature also moves the resonance through the index:
#   o . theta_m x,   o . theta = -omega_L n' sum_e w_e theta_e / n_e   (n' = dn / dT at constant strain, w_e share of
# the element in the energy of the electric field, n_e = sqrt(Re eps)), so d omega_c = g_om (1 + r) x, r = o . theta_m /
# g_om. The force keeps 1 + zeta, and the damping and spring by light, which take force x shift, see (1 + zeta)(1 + r):
# the table holds zeta' = (1 + zeta)(1 + r) - 1. Left out: heat -> index without the motion (it changes the response of
# the light itself, in the second order of the power).
#
# Heat flow. The solid alone: no flux through its surface, except into the faces held cold (theta = 0, eliminated): the
# clamps and the faces the user names. They hold at every frequency. The steady rise needs them, zeta hardly: at the
# frequency of a mode heat travels sqrt(2 k / (omega rho cp)), often far less than an element. That is no error: theta
# is then q / (j omega rho cp) at each place and the integral is right on the mesh of the light.
import math

import numpy as np

from ...core.backend import to_host
from ...core.constants import HBAR, TETRAHEDRON_MESH
from ...model.definition_quantum import HEAT_STATED, LIGHT_HEATING_COLUMNS, onset_heating
from ..heat.harmonic_heat import HarmonicSolid, HeatForce
from .optomechanics import displacement_resonances
from .thermoelastic import _RING, _material_values, thermal_problem

OUTSIDE_SHARE = 0.01          # part of the heat outside the solid above which it is a warning
_LITTLE_HEAT = 0.1            # absorption rate / frequency up to which a table without light_heating says nothing
_TWO_PI = 2.0 * math.pi


class LightHeating:
    """Settings of one light_heating feature: coupling (name, '' the only one), absorption_rate [Hz] or None (from the
    losses of the light model), index_per_kelvin [1/K], temperature [K] of the solid, clamps (names of the supports that
    stay cold), cold_facets (mesh edges / faces held cold)."""

    def __init__(self, name, coupling='', absorption_rate=None, index_per_kelvin=0.0, temperature=293.15, clamps=(),
                 cold_facets=()):
        self.name, self.coupling = name, coupling
        self.absorption_rate = None if absorption_rate is None else float(absorption_rate)
        self.index_per_kelvin, self.temperature = float(index_per_kelvin), float(temperature)
        self.clamps, self.cold_facets = tuple(clamps), np.asarray(cold_facets, dtype=np.int64)

    def cold_dofs(self, solver) -> np.ndarray:
        """Sorted full-mesh dof ids held cold (header)."""
        found = [np.zeros(0, dtype=np.int64)]
        for region in solver._supports:
            if region.name in self.clamps:
                found.append(np.flatnonzero(np.asarray(to_host(region.dof_mask), dtype=bool).any(axis=-1)))
        if self.cold_facets.size:
            system = solver.system
            found.append(system.dofs_of_faces(self.cold_facets) if solver.domain.grid_kind == TETRAHEDRON_MESH
                         else system.global_ids_of_edges(self.cold_facets))
        return np.unique(np.concatenate(found))


class VibratingSolid(HarmonicSolid):
    """Heat in the solid of a solved vibration problem (thermoelastic.thermal_problem: axisymmetric on triangles, or on
    tetrahedra), cold_dofs (full-mesh ids) held at theta = 0. Unknowns, loads [W] and `push`: the drawn part, whole
    rings."""

    kept_factors = 1                                      # one frequency per mode

    def __init__(self, solver, cold_dofs=()):
        self.solver, problem = solver, thermal_problem(solver)
        self._tetrahedra = solver.domain.grid_kind == TETRAHEDRON_MESH
        if not (self._tetrahedra or solver.axisymmetric):
            raise ValueError(f"'{solver.name}': the heat of light needs an axisymmetric or a 3D solid")
        self.solid, self._source = problem.solid, problem.source
        self._dofs = solver.system.full if self._tetrahedra else solver.system.dofs
        active = problem.active
        ids = active if self._tetrahedra else np.asarray(self._dofs.global_ids)[active]
        self._free = active[~np.isin(ids, np.asarray(cold_dofs, dtype=np.int64))]
        if not self._free.size:
            raise ValueError(f"'{solver.name}': the whole solid is held cold, so no heat can push it")
        capacity, stiffness = (matrix[self._free][:, self._free] for matrix in (problem.capacity, problem.conductance))
        super().__init__(f"'{solver.name}'", capacity, stiffness, np.asarray(capacity.sum(axis=0)).ravel())

    def load(self, density) -> np.ndarray:
        """(n,) [W] of a heat density [W/m^3] per mesh element; what lies outside the solid is left out."""
        from ...fem.assembly import assemble_load
        from ...fem.assembly3d import assemble_lagrange_load_3d
        density = np.asarray(density, dtype=np.float64)
        if self._tetrahedra:
            return assemble_lagrange_load_3d(self._dofs, density, elements=self.solid)[self._free]
        return _RING * assemble_load(self._dofs, density, axisymmetric=True,
                                     elements=self.solid[self._dofs.elements])[self._free]

    def push(self, displacement) -> np.ndarray:
        """b (n,) [N/K]: b @ theta is the force of a temperature change on the mode (n_dofs, components) [1]."""
        return self._source(displacement)[self._free]

    def penetration_depths(self, omega) -> np.ndarray:
        """[m] per element of the solid (mean of the conductivities along the axes)."""
        *conductivity, cp = _material_values(self.solver, self.name)
        density = np.asarray(to_host(self.solver.domain.materials.rho), dtype=np.float64)
        axes = conductivity if self._tetrahedra else conductivity[:2]
        return np.sqrt(2.0 * (sum(axes) / len(axes))[self.solid] / (abs(omega) * (density * cp)[self.solid]))


def heat_forces(solid, light, omega_light, modes, *, index_per_kelvin=0.0, temperature=293.15, mirror_factor=1.0):
    """[HeatForce] of (omega [rad/s], g_om [rad/s/m], shape (n_dofs, components)) per mode of a VibratingSolid under
    light of an em3d.absorbed_light.ElementHeat (on the mesh of the solid) at omega_light [rad/s] (header).
    heating_per_photon NaN without a cold place, zeta 0 for a mode with g_om exactly 0 (light neither feels nor pushes
    it)."""
    power = HBAR * omega_light * light.rate
    unit = solid.load(light.density)                                     # 1 W in the drawn part
    index = None
    if index_per_kelvin:
        index = -omega_light * index_per_kelvin * solid.load(light.energy_density
                                                             / np.sqrt(np.maximum(light.permittivity, 1.0)))
    heating = math.nan
    if not solid.regions_without_sink():
        heating = float(solid.solve(0.0, unit).real.max()) * power / mirror_factor
    found = []
    for omega, rate, shape in modes:
        if rate == 0.0:
            found.append(HeatForce(0.0j, heating, power))
            continue
        response = solid.solve(omega, solid.push(shape))                 # G b
        zeta = -omega_light * light.rate * complex(unit @ response) / rate
        if index is not None:
            zeta = (1.0 + zeta) * (1.0 - 1j * omega * temperature * complex(index @ response) / rate) - 1.0
        found.append(HeatForce(zeta, heating, power))
    return found


def add_heat(table, coupling, heating, optical, solid, data) -> None:
    """Extend the table of an evaluated optomechanical_coupling (`data`: modal_overlap_data of the solid) by
    LIGHT_HEATING_COLUMNS, the key heat_stated and notes, and coupling.messages by the same texts.
    absorption_rate 0: the light heats nothing, so nothing is solved."""
    omega_light = _TWO_PI * table['optical_frequency']
    place = {name: table['columns'].index(name) for name in ('frequency', 'g_om', 'g0')}
    count = len(table['rows'])
    if heating.absorption_rate == 0.0:
        forces, messages = [HeatForce(0.0j, 0.0, 0.0)] * count, [('info', 'light that heats nothing (absorption rate '
                                                                          '0 typed)')]
    else:
        from .optomechanics_fem import scaled_mode
        _check_light(coupling, optical, solid)
        body = VibratingSolid(solid, heating.cold_dofs(solid))
        light = _light_heat(coupling, heating, optical)
        modes = [(_TWO_PI * row[place['frequency']], row[place['g_om']],
                  scaled_mode(number, resonance, int(data['components']), table['reference_node']))
                 for number, (row, resonance) in enumerate(zip(table['rows'], displacement_resonances(solid, data)),
                                                           start=1)]
        try:
            forces = heat_forces(body, light, omega_light, modes, index_per_kelvin=heating.index_per_kelvin,
                                 temperature=heating.temperature, mirror_factor=table['mirror_factor'])
        finally:
            body.release()
        messages = [*light.messages, *_messages(heating, light, body, forces, [omega for omega, *_ in modes])]
    kappa = omega_light / table['optical_q_factor']
    if forces and forces[0].power_per_photon > HBAR * omega_light * kappa * (1.0 + 1e-6):     # more than all its loss
        kappa = math.nan
        messages.append(('warning', 'the absorption rate typed is more than the linewidth of the light model, '
                                    f"{table['optical_frequency'] / table['optical_q_factor']:.4g} Hz, so "
                                    'onset_photon_number is empty. A cavity_drive needs a typed linewidth that '
                                    'contains the absorption'))
    onsets = [_onset(solid, number, kappa, row[place['frequency']], row[place['g0']], force)
              for number, (row, force) in enumerate(zip(table['rows'], forces), start=1)]
    if heating.absorption_rate != 0.0:
        messages += onset_heating(onsets, [force.heating_per_photon for force in forces], 'the solid',
                                  [f'mode {number}' for number in range(1, count + 1)], heating.temperature)
    if any(math.isnan(onset) for onset in onsets):
        messages.append(('info', 'onset_photon_number is empty where the light or the vibration has no loss of its '
                                 'own, or the typed absorption is more than the loss of the light model'))
    table['rows'] = [[*row, force.zeta.real, 0.0 - force.zeta.imag, force.power_per_photon,
                      force.heating_per_photon, onset]
                     for row, force, onset in zip(table['rows'], forces, onsets)]
    table['columns'] += [name for name, _ in LIGHT_HEATING_COLUMNS]
    table['units'] += [unit for _, unit in LIGHT_HEATING_COLUMNS]
    table[HEAT_STATED] = True
    messages = [(level, f"heat of the light ('{heating.name}'): {text}") for level, text in messages]
    coupling.messages += messages
    table['notes'] += [text for _, text in messages]


def say_heat_left_out(table, coupling, optical) -> None:
    """An info in the table of a solid without light_heating whose light is absorbed, with the size of the force left
    out. Where heat stays in place for a period, |zeta| = kappa_abs / omega x the Grueneisen number beta / (rho cp),
    within a factor of 2 (measured: disk of silica or silicon, 20 to 400 MHz)."""
    from ..em3d.absorbed_light import absorption_rate
    name = next((name for name in ('g0', 'counter_propagating_rate') if name in table['columns']
                 and any(abs(row[table['columns'].index(name)]) > 0.0 for row in table['rows'])), None)      # not nan
    rate = absorption_rate(optical, coupling.optical_mode) if name else None
    if not rate:                               # nothing couples, nothing absorbs, or not known here
        return
    place, column = table['columns'].index(name), table['columns'].index('frequency')
    row = max(table['rows'], key=lambda row: abs(row[place]) if row[place] == row[place] else 0.0)
    size = rate / (_TWO_PI * row[column]) if row[column] > 0.0 else math.inf
    if size > _LITTLE_HEAT:
        text = (f'the solid absorbs {rate / _TWO_PI:.4g} Hz of the linewidth of the light. The push of that heat is '
                f'not in this table: at {row[column]:.4g} Hz about {size:.2g} x radiation pressure x the Grueneisen '
                'number (0.04 for silica, 0.5 for silicon at room temperature). light_heating adds it for solids '
                'around an axis and 3D solids. For a solid joined to its film it is in the table of the film, with '
                'the light_heating of the film')
        if coupling.typed_light is not None:
            text += '. Light from a file heats nothing: solve it in this model for that'
        coupling.messages.append(('info', text))
        table['notes'].append(text)
        coupling.tells_heat = True


def _light_heat(coupling, heating, optical):
    """ElementHeat of the light of `coupling`, the typed absorption rate in rad/s."""
    from ..em3d.absorbed_light import element_heat
    rate = None if heating.absorption_rate is None else _TWO_PI * heating.absorption_rate
    return element_heat(optical, optical.eigen_solve.resonances[coupling.optical_mode - 1], coupling.optical_mode,
                        rate)


def _check_light(coupling, optical, solid) -> None:
    """ValueError unless light and solid share one mesh and the light does not turn around."""
    if coupling.backward or coupling.counter_propagating:
        raise ValueError(f"light_heating: the heat of light that optomechanical_coupling '{coupling.name}' turns "
                         'around is not modelled (scattering forward only)')
    fem = getattr(optical, 'fem', None)
    mesh = (fem.mesh if fem is not None else getattr(getattr(getattr(optical, 'assembly', None), 'layout', None),
                                                     'mesh', None))
    if mesh is not solid.domain.mesh:
        raise ValueError(f"light_heating: '{optical.name}' and '{solid.name}' need the same triangles or the same "
                         'tetrahedra: the heat is handed over element by element')


def _onset(solid, number, kappa, frequency, g0, force) -> float:
    """Photon number at which the light makes mode `number` oscillate (quantum_seam.heat_onset; kappa [rad/s],
    frequency and g0 [Hz]); NaN where the resonance or the vibration has no loss of its own."""
    from ...model.definition_quantum import mode_quality
    from ...model.quantum_seam import heat_onset
    try:
        quality, _ = mode_quality(solid, solid.name, number, {})
    except ValueError:                                   # undamped
        return math.nan
    if not (math.isfinite(kappa) and kappa > 0.0):
        return math.nan
    return heat_onset(kappa, _TWO_PI * frequency, _TWO_PI * frequency / quality, _TWO_PI * g0, force.zeta.real,
                      -force.zeta.imag)


def _messages(heating, light, body, forces, omegas) -> list:
    """(level, text) about where the numbers come from and what they leave out."""
    found = [('info', f'{light.rate_text}{light.place_text}')]
    outside = float(light.power[~body.solid].sum())
    if outside > OUTSIDE_SHARE:
        found.append(('warning', f'{outside:.2g} of the heat arises outside the vibrating solid, where it is left out'))
    if body.regions_without_sink():
        found.append(('warning', 'part of the solid has no way to a cold place, so steady heat warms it without limit '
                                 'and heating_per_photon is empty: hold the solid by a Fixed support that stays cold, '
                                 'or select cold faces. The columns at the frequency of the vibration hold'))
    else:
        found.append(('info', f'each photon in the resonator warms the solid by up to '
                              f'{forces[0].heating_per_photon:.4g} K. This mean heating is not in the modes and in '
                              'the resonance, which stay those of the cold solid'))
    if omegas:
        depths = body.penetration_depths(min(omegas))
        found.append(('info', f'in one vibration of the slowest mode heat travels about {float(np.median(depths)):.3g} '
                              'm in the solid'))
    index = ('the index follows the strain alone (index_per_kelvin 0)' if not heating.index_per_kelvin else
             f'index_per_kelvin {heating.index_per_kelvin:.4g} 1/K is included for the temperature the vibration makes')
    found.append(('info', 'the push is thermal expansion with heat conduction in the solid alone, linear in the '
                          f'temperature, without extra absorption at the surface; {index}'))
    return found
