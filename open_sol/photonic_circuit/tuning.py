"""Heater powers that bring the phases and resonances of a photonic circuit to given values, although every heater also
warms the parts around it.

The rises of temperature b the targets need are reached by the powers P = R^-1 b, R the matrix of thermal resistances
(temperature). A target is a phase, so b_i may grow by whole turns, 2 pi / |phase per kelvin|, and must grow until no
power is negative: a heater cannot cool. Starting from the smallest b >= 0, every component whose power comes out
negative goes up by the turns it needs at least, until none is left. R^-1 of a heat-conducting body has no positive
entry off its diagonal and no negative column sum (it is a network of heat conductances), hence
  - no step passes the smallest solution, the one that is smallest in every b_i at once, and
  - the total power sum P grows with every b_i: that solution also has the lowest total power."""
import math

import numpy as np

from .components import CHIP_TEMPERATURE, COMPONENT_TYPES
from .document import CircuitSpec, as_circuit
from .temperature import refuse_self_heating, thermal_network
from .validation import check_circuit

_SLACK = 1e-9                            # of a turn: a power this far below 0 counts as 0
_MOST_STEPS = 10_000


def tune_heaters(circuit, targets) -> CircuitSpec:
    """Copy of the circuit (CircuitSpec, dict or file path) with heat_power [W] of the components in targets set, the
    others kept. targets {component: number}: for a phase shifter, waveguide or phase modulator the phase [rad] its
    temperature adds to the given values, 0 to have it as given; for a ring its resonance wavelength [m] without voltage
    (its other resonances move along, so any of them may end there). Holds at the circuit's chip temperature. ValueError
    for a component that cannot be tuned, CircuitError for a circuit that cannot run."""
    circuit = as_circuit(circuit)
    checked = check_circuit(circuit)
    refuse_self_heating(checked, 'the tuning of heaters')
    checked.raise_errors()
    types = {item.name: COMPONENT_TYPES[item.type] for item in circuit.instances}
    if not targets:
        raise ValueError('targets: name at least one component')
    for name, target in targets.items():
        response = types[name].temperature if name in types else None
        if name not in types:
            raise ValueError(f'targets: there is no component {name!r}')
        if response is None or response.rise is None:
            raise ValueError(f'targets: {name!r} is no phase shifter, waveguide, phase modulator or ring')
        if response.phase(checked.values[name]) == 0.0:
            raise ValueError(f'targets: the temperature of {name!r} does nothing to its phase: it needs '
                             f'{response.slopes[0]}, and a guide a length')
        if checked.values[name]['thermal_resistance'] is None:
            raise ValueError(f'targets: {name!r} needs a thermal_resistance')
        if not math.isfinite(target):
            raise ValueError(f'targets: {name!r} needs a finite number, got {target!r}')
    network = thermal_network(checked, heated=tuple(targets))
    checked.raise_errors()                                                   # a place on the chip that is missing

    chosen = np.array([network.names.index(name) for name in targets])
    heat = np.array([checked.values[name].get('heat_power', 0.0) for name in network.names])
    heat[chosen] = 0.0
    values = [checked.values[name] for name in targets]
    responses = [types[name].temperature for name in targets]
    present = (checked.settings[CHIP_TEMPERATURE] - checked.settings['reference_temperature']
               + (network.between @ heat)[chosen])
    turn = np.array([2.0 * math.pi / abs(response.phase(own)) for response, own in zip(responses, values)])      # [K]
    needed = []
    for (name, target), response, own in zip(targets.items(), responses, values):
        try:
            needed.append(response.rise(own, float(target)))
        except ValueError as error:
            raise ValueError(f'targets: {name!r}: {error}') from error
    rise = np.array(needed) - present
    rise = np.maximum(rise + turn * np.ceil(-rise / turn - _SLACK), 0.0)
    resistance = network.between[np.ix_(chosen, chosen)] + np.diag([own['thermal_resistance'] for own in values])
    if np.linalg.eigvalsh(resistance)[0] <= 0.0:
        raise ValueError('targets: the thermal resistances of these heaters belong to no heat-conducting body (their '
                         'matrix is not positive definite)')
    conductance = np.linalg.inv(resistance)
    single = np.diag(conductance) * turn                                     # power of a turn with the others held
    for _ in range(_MOST_STEPS):
        power = conductance @ rise
        short = np.ceil(-power / single - _SLACK)
        if np.all(short <= 0.0):
            break
        rise += turn * np.maximum(short, 0.0)
    else:
        raise ValueError(f'targets: no powers found in {_MOST_STEPS} steps: these heaters warm each other nearly as '
                         'much as themselves')
    for name, own_power in zip(targets, np.maximum(power, 0.0)):
        circuit.instance(name).parameters['heat_power'] = float(own_power)
    check_circuit(circuit).raise_errors()                                    # the new temperatures
    return circuit
