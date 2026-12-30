"""Whether an optomechanical coupling reads the resonance its user means: the same coupling to the other resonances of
the same optical solve (post-processing only), listed in the result and compared by the largest rate."""
# optical_mode counts resonances from the wavelength setting outwards. A finer mesh or a swept size moves them, and
# another one, of the crystal around a cavity or of its end, becomes number 1: every result looks fine and is that of the
# wrong light. Nothing picks a resonance here: the largest coupling could itself be another mode on every mesh.
#
# Compared is the largest |rate| over all vibration modes, not mode by mode: a single vibration is often exactly what one
# light mode does not see (another symmetry). STRONGER: modes of one cavity differ by a factor of a few; light spread over
# a crystal N cells long sees the vibration of a cavity of a few cells about N / few times less, < 0.1 where confinement
# matters; the case this was written for had 1800. RATE_FLOOR x f x_zpf / lambda, the rate of a cavity one wavelength
# long: a coupling that vanishes by symmetry keeps the asymmetry of the mesh, ~1e-5 to 1e-4 of that, and two such
# leftovers say nothing about each other. ABSORBED: a mode of the absorbing layer raises no warning (its energy there is
# left out of the norm, so its rate looks large).
import copy
import math

from ..em.eigenfrequency import PML_WARN_FRACTION

STRONGER = 10.0
RATE_FLOOR = 1e-4
ABSORBED = 0.1                # pml_fraction
_NOTED = 6                    # resonances a note names; the table entry 'other_resonances' holds all


def largest_rate(table) -> tuple:
    """(largest |rate| [Hz], number of its vibration mode, its x_zpf [m]) of a coupling table; (nan, None, nan)
    without one."""
    rate, number, motion = (table['columns'].index(name) for name in
                            (table.get('rate_column', 'g0'), 'mechanical_mode', 'zero_point_motion'))
    known = [row for row in table['rows'] if not math.isnan(row[rate])]
    if not known:
        return math.nan, None, math.nan
    row = max(known, key=lambda entry: abs(entry[rate]))
    return abs(row[rate]), int(row[number]), row[motion]


def with_optical_mode(coupling, number):
    """Copy of a coupling to optical resonance `number` that leaves the heat of the light out (it may cost a solve)."""
    other = copy.copy(coupling)
    other.optical_mode, other.light_only = int(number), True
    return other


def _unfit(coupling, chosen, other) -> str:
    """Why the coupling cannot read resonance `other` ('' when it can)."""
    if coupling.table['scattering'] == 'forward':
        return ''
    orders = [getattr(resonance, 'azimuthal_order', None) for resonance in (chosen, other)]
    if None not in orders and abs(orders[0]) != abs(orders[1]):
        return f'azimuthal order {orders[1]} needs vibrations of another order'
    return ''


def compare_resonances(coupling, optical, solver, other_coupling, read=()) -> bool:
    """Add to the table of an evaluated coupling 'other_resonances' (a dict per other resonance of the solve: number,
    wavelength, q_factor, pml_fraction, rate [Hz], mechanical_mode, or 'left_out': why it has none) and a note, and to
    its messages a warning where one couples STRONGER times as much -> whether it warned. other_coupling(number): the
    coupling to it, ready to evaluate; read: resonances that need no warning, since another coupling reads them.
    Nothing for cross-section modes (em_modes: numbered by n_eff), typed light and backward scattering (the vibrations
    were solved for this mode)."""
    solve = getattr(optical, 'eigen_solve', None)
    if solve is None or len(solve.resonances) < 2 or coupling.typed_light is not None \
            or coupling.table['scattering'] == 'backward':
        return False
    table, own = coupling.table, solve.resonances[coupling.optical_mode - 1]
    own_rate, own_mode, motion = largest_rate(table)
    found = []
    for number, resonance in enumerate(solve.resonances, start=1):
        if number == coupling.optical_mode:
            continue
        entry = {'number': number, 'wavelength': resonance.wavelength, 'q_factor': resonance.q_factor,
                 'pml_fraction': resonance.pml_fraction, 'rate': math.nan, 'mechanical_mode': None}
        reason = _unfit(coupling, own, resonance)
        if not reason:
            try:
                entry['rate'], entry['mechanical_mode'], _ = largest_rate(
                    other_coupling(number).evaluate(optical, solver))
            except ValueError as error:                                  # this one does not fit: the asked one did
                reason = str(error)
        if reason:
            entry['left_out'] = reason
        found.append(entry)
    table['other_resonances'] = found
    name = table.get('rate_column', 'g0')
    table['notes'].append(_note(found, name, optical))
    floor = RATE_FLOOR * table['optical_frequency'] * motion / table['optical_wavelength']
    stronger = [entry for entry in found if entry['rate'] > STRONGER * own_rate and entry['rate'] > floor
                and not entry['pml_fraction'] > ABSORBED and entry['number'] not in read]
    if not stronger:
        return False
    best = max(stronger, key=lambda entry: entry['rate'])
    number, other = best['number'], solve.resonances[best['number'] - 1]
    times = f"{best['rate'] / own_rate:.3g} times as much" if own_rate else 'against nothing'
    remedy = (f"a resonance_table of '{optical.name}' with the objects of the cavity as its selection and a "
              'min_region_fraction keeps modes outside it off the list on every mesh; optical_mode '
              f'{number} is right for this mesh only' if hasattr(optical, 'set_resonance_region') else
              f"set optical_mode {number}, and move the wavelength of '{optical.name}' to that resonance so that it "
              'stays the nearest')
    text = (f"optical_mode {coupling.optical_mode} may be the wrong light: resonance {coupling.optical_mode} of "
            f"'{optical.name}' ({own.text()}) reaches |{name}| / 2 pi = {own_rate:.3g} Hz (mechanical mode {own_mode}), "
            f"resonance {number} ({other.text()}) {best['rate']:.3g} Hz (mechanical mode {best['mechanical_mode']}), "
            f'{times}. Resonances are numbered from the wavelength setting outwards, so another mesh or size can give a '
            f'number to another mode. If you mean resonance {number}: {remedy}')
    coupling.messages.append(('warning', text))
    table['notes'].append(text)
    return True


def _note(found, name, optical) -> str:
    """The other resonances in one line, those with the largest rates."""
    rated = sorted((entry for entry in found if not math.isnan(entry['rate'])), key=lambda entry: -entry['rate'])
    parts = [f"{entry['number']} ({entry['wavelength'] * 1e9:.6g} nm, Q {entry['q_factor']:.3g}"
             + (f', pml_fraction {entry["pml_fraction"]:.2g}' if entry['pml_fraction'] > PML_WARN_FRACTION else '')
             + f"): {entry['rate']:.3g} Hz" for entry in rated[:_NOTED]]
    text = f"largest |{name}| / 2 pi with the other resonances of '{optical.name}': " + ('; '.join(parts) or 'none')
    if len(rated) > _NOTED:
        text += f'; {len(rated) - _NOTED} more with less'
    left = [entry for entry in found if 'left_out' in entry]
    if left:
        text += f". Not compared: {', '.join(str(entry['number']) for entry in left)} ({left[0]['left_out']})"
    return text
