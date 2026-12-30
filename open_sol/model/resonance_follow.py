"""One resonance followed through the parameter sweep of an eigenfrequency study (settings follow_resonance and
follow_physics): the resonance whose field has the largest share of the field followed so far. The search target is
predicted from the values before; the row it has at each value and its share go to the resonance_table."""
import math
from dataclasses import dataclass, field

import numpy as np

from .analytic import FOLLOWED_ROW
from .resonance_window import OTHER_SHAPE, SAME_SHAPE, field_overlaps, frequency_of, moved_values, near_partners
from .schema import Issue, Param
from .solver_hooks import ModeShapeSolver, MultiShiftEigenSolver
from .study import LogEvent

FOLLOWED_SHARE = ('followed_share', '1')   # last column of the resonance_table while a resonance is followed
MOST_CHANGE = 2.0          # a predicted frequency stays within this factor of the last one found
LEAST_NAMED = 0.05         # share from which a second resonance is named beside the followed one
ALIKE_Q = 1.1              # resonances at one frequency that share the followed field: told where their Q differ more


def follow_params() -> tuple:
    return (
        Param('follow_resonance', 'int', 0, label='Follow resonance', min=0,
              help='0: off. k >= 1: resonance number k of the first sweep value is followed through the parameter '
                   'sweep by its field: at every later value it is the resonance whose field has the largest share of '
                   'the field followed so far (|<a, b>|^2 / (|a|^2 |b|^2), the energy or, in solids, the mass as '
                   'weight; sampled where the mesh changed). With search nearest the target of a later value is the '
                   'frequency extrapolated from the last two values, on types that have search targets (else it stays '
                   'the setting: ask for enough resonances). The resonance_table then has the row of the followed '
                   f"resonance as '{FOLLOWED_ROW}' and the share of every row as last column {FOLLOWED_SHARE[0]} "
                   '(resonances within 1e-3 of the frequency of the followed one, as the pair of a round body: their '
                   'common share, since a solver gives any mix of them); a '
                   f"derived value with operation 'at' and at = {FOLLOWED_ROW} plots its wavelength, Q or share over "
                   'the sweep, and it is the resonance shown after each value. '
                   f'Below a share of {SAME_SHAPE:g} two resonances are mixing (warning naming both); below '
                   f'{OTHER_SHAPE:g} it is lost: that value fails (NaN in the sweep table) and the next ones look for '
                   'the last field that was found, never for another one. Take steps of the parameter that change the '
                   'field little. Not with parity_sectors or a parameter study. Physics: optics but em_fdfd_sphere, '
                   'solid_mechanics, solid_mechanics_3d on tetrahedra, membrane and superfluid films.',
              tip='Follows one resonance through a parameter sweep, also where others cross it: it is recognised by '
                  'its field.\n\n0: off. Otherwise the number of the resonance at the first value of the sweep.\n\n'
                  f"To plot it: a derived value of the resonance table with operation 'at' and at = {FOLLOWED_ROW}."),
        Param('follow_physics', 'ref', '', label='Followed resonance of', ref_kind='physics', optional=True,
              help='Physics whose resonance is followed; may stay empty when the study solves one.',
              tip='The physics whose resonance is followed. Leave empty when only one is solved.'))


def follow_issues(vctx, values, solved) -> list:
    """Errors of the follow settings; solved [physics name] of the study."""
    number, name = values['follow_resonance'], values['follow_physics'] or ''
    if not number:
        return []
    texts = []
    if name and name not in solved:
        texts.append(f"follow_physics '{name}' is not solved by this study for its resonances: choose "
                     f"{' or '.join(solved) or 'one that is'}")
    elif not name and len(solved) > 1:
        texts.append(f"follow_physics: choose whose resonance is followed: {' or '.join(solved)}")
    if values['search'] != 'band' and number > values['n_resonances']:
        texts.append(f"follow_resonance {number} is above n_resonances ({values['n_resonances']}): compute more")
    if values['parity_sectors']:
        texts.append('follow_resonance does not go with parity_sectors: each sector has other resonances. Set the '
                     'symmetry faces of one sector instead')
    if vctx.spec.study.parameter_study is not None:
        texts.append('follow_resonance needs a parameter sweep: the values of a parameter study have no order in '
                     'which a field changes little')
    return [Issue('error', ('study',), text) for text in texts]


@dataclass
class _Track:
    """What is known of the followed resonance: the values it was found at [(parameter value, frequency)], its number
    and field (points, values, weights) at the last one, and its azimuthal order (None: the solver has none)."""
    points: list = field(default_factory=list)
    number: int = 0
    shape: tuple = ()
    order: object = None


def begin(session, values, solved, emit):
    """Follow of this run, None where the study follows nothing. ValueError where it cannot be done."""
    session.followed_resonance = None
    if not values['follow_resonance']:
        return None
    name = values['follow_physics'] or solved[0]
    solver = session.runner.physics[name]
    if not isinstance(solver, ModeShapeSolver):
        raise ValueError(f"follow_resonance: the solver of '{name}' ({type(solver).__name__}) does not give the field "
                         'to recognise a resonance by: set follow_resonance 0 (the help lists the physics that do)')
    track = session.followed_modes.get(name)
    if session.sweep_point is None:
        if track is not None:
            raise ValueError('follow_resonance follows a resonance through a parameter sweep only')
        emit(LogEvent('info', 'follow_resonance: no parameter sweep, so there is nothing to follow'))
    elif track is None and session.sweep_point[0] > 0:
        emit(LogEvent('warning', f"follow_resonance: the values before this one gave no result, so resonance "
                                 f"{values['follow_resonance']} of '{name}' is counted here"))
    return Follow(session, name, solver, int(values['follow_resonance']), track or _Track(),
                  'targets' in session._physics_type(name).eigen_searches and isinstance(solver, MultiShiftEigenSolver))


@dataclass
class Follow:
    session: object
    name: str
    solver: object
    asked: int
    track: _Track
    movable: bool            # the solver searches about a given frequency
    predicted: float = math.nan

    def target(self):
        """[Hz] where to search now (straight line through the last two values), None: no value before, or a solver
        that has its own target only."""
        known = self.track.points
        if not known or not self.movable:
            return None
        value, (last_value, last) = self.session.sweep_point[1], known[-1]
        self.predicted = last
        if len(known) > 1:
            before_value, before = known[-2]
            line = last + (last - before) * (value - last_value) / (last_value - before_value)
            self.predicted = min(max(line, last / MOST_CHANGE), last * MOST_CHANGE)
        return self.predicted

    def recognise(self, eigen_solve, emit) -> None:
        """Finds the resonance in the solve: session.followed_resonance and the track. ValueError when it is lost."""
        resonances, track = list(eigen_solve.resonances), self.track
        orders = [getattr(resonance, 'azimuthal_order', None) for resonance in resonances]
        if not track.points:
            if self.asked > len(resonances):
                raise ValueError(f"follow_resonance {self.asked} of '{self.name}', but {len(resonances) or 'none'} "
                                 f"{'was' if len(resonances) == 1 else 'were'} found: move the target near the "
                                 'resonance or compute more of them')
            shape = self.solver.mode_shape(resonances[self.asked - 1])
            shares, _ = self._shares(shape, resonances, orders, orders[self.asked - 1])
            index, share = self.asked - 1, 1.0
        else:
            shares, overlaps = self._shares(track.shape, resonances, orders, track.order)
            index = int(np.argmax(shares)) if len(shares) else 0
            partners = (near_partners(resonances, index + 1) & (shares > 0.0) if len(shares)
                        else np.zeros(0, dtype=bool))
            share = min(float(shares[partners].sum()), 1.0)
            self._judge(resonances, shares, index, partners, share, emit)
            shape = self.solver.mode_shape(resonances[index])
            if np.count_nonzero(partners) > 1:   # one frequency: the solver gives any mix of the fields there
                joined = sum(overlaps[other] * self.solver.mode_shape(resonances[other])[1]
                             for other in np.flatnonzero(partners))
                shape = (shape[0], joined, shape[2])
                shares = np.where(partners, share, shares)
        resonance = resonances[index]
        found = frequency_of(resonance)
        point = self.session.sweep_point
        if point is not None:
            # refinement passes: the last one of a value stays
            points = [entry for entry in track.points if entry[0] != point[1]] + [(point[1], found)]
            self.session.followed_modes[self.name] = _Track(points[-2:], index + 1, shape, orders[index])
        self.session.followed_resonance = {
            'physics': self.name, 'number': index + 1, FOLLOWED_ROW: index, 'share': share, 'frequency': found,
            'predicted_frequency': None if math.isnan(self.predicted) else self.predicted,
            'shares': [float(value) for value in shares]}
        emit(LogEvent('info', f"{self.name}: the followed resonance is number {index + 1} ({resonance.text()}), "
                              f'{share:.1%} of the field followed so far'
                              + ('' if math.isnan(self.predicted) else
                                 f'; predicted f = {self.predicted:.6g} Hz, found {found:.6g} Hz')))

    def _shares(self, old, resonances, orders, order) -> tuple:
        """(share of the field `old` in each resonance, complex factor of each in it); 0 for another azimuthal order
        while the followed one is among them (a swept order: the same family of the next order counts)."""
        shares, factors, moved = np.zeros(len(resonances)), np.zeros(len(resonances), dtype=np.complex128), None
        for index, resonance in enumerate(resonances):
            if order in orders and orders[index] != order:
                continue
            points, values, weights = self.solver.mode_shape(resonance)
            if moved is None or len(moved) != len(values):   # one mesh for all: sampled once
                moved = moved_values(old, (points, values, weights))
            shares[index], factors[index] = field_overlaps(moved, values, weights)
        return shares, factors

    def _judge(self, resonances, shares, index, partners, share, emit) -> None:
        value = f' at {self.session.sweep_point[1]:.6g}' if self.session.sweep_point is not None else ''
        if not len(resonances) or share < OTHER_SHAPE:
            best = ('no resonance was found' if not len(resonances) else
                    f'the most similar one, number {index + 1} ({resonances[index].text()}), has {share:.0%} of its '
                    'field')
            raise ValueError(f"the followed resonance of '{self.name}' is lost{value}: {best}. Take smaller steps of "
                             'the parameter, or compute more resonances (n_resonances, or search band)')
        others = np.where(partners, 0.0, shares)
        second = int(np.argmax(others))
        text = None
        if share < SAME_SHAPE:
            text = f'has only {share:.0%} of the field followed so far'
            if others[second] > LEAST_NAMED:
                text += f', number {second + 1} ({resonances[second].text()}) has {others[second]:.0%}'
            text += ': resonances may be mixing here, and which one goes on is a matter of the step'
        elif shares[index] < SAME_SHAPE:
            qualities = [resonances[other].q_factor for other in np.flatnonzero(partners)]
            qualities = np.array([math.nan if quality is None else float(quality) for quality in qualities])
            if np.isfinite(qualities).all() and qualities.max() > ALIKE_Q * qualities.min():
                named = ', '.join(str(other + 1) for other in np.flatnonzero(partners))
                text = (f'has {shares[index]:.0%} of the field followed so far: resonances {named} lie at the same '
                        f'frequency and share it, with Q from {qualities.min():.3g} to {qualities.max():.3g}')
        if text is not None:
            emit(LogEvent('warning', f"the followed resonance of '{self.name}'{value}, number {index + 1} "
                                     f'({resonances[index].text()}), {text}. Take smaller steps of the parameter or '
                                     'compute more resonances'))


def with_followed(result, record, physics) -> dict:
    """The resonance_table `result` of a physics with the followed row of `record` (Session.followed_resonance) and the
    shares as last column."""
    if record is None or record['physics'] != physics or len(result['rows']) != len(record['shares']):
        return result
    return {**result, 'columns': [*result['columns'], FOLLOWED_SHARE[0]],
            'units': [*result['units'], FOLLOWED_SHARE[1]],
            'rows': [[*row, share] for row, share in zip(result['rows'], record['shares'])],
            FOLLOWED_ROW: record[FOLLOWED_ROW]}
