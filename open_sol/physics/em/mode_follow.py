"""One mode of em_modes followed by its field through the solves of a study (setting follow_mode): a parameter sweep of
the wavelength or the geometry, a frequency_domain run. The followed mode keeps its number k in every solve, so the
mode table, dispersion, second-harmonic overlap, losses, scalars and snapshots of mode k belong to one mode."""
# Share of the field followed so far (a) in a mode b: |c_ab c_ba| / |c_aa c_bb|, c_ab = 1/2 int (E_a x H_b*).z dA, the
# power overlap of cross_section_modes.mode_overlap, taken at the points of mode_fields: there the modes of any two
# meshes and wavelengths compare. Where the mesh changed, a is read at the nearest of its own points (same position in
# the model): an error of second order in the distance of the points, next to the change of the mode itself; points
# outside the window of a hold 0.
from dataclasses import dataclass

import numpy as np

SAME_MODE = 0.8        # share below which the followed mode may be mixing with another: a warning
OTHER_MODE = 0.5       # share below which it is lost: an error
PARTNER_INDEX = 1e-6   # relative n_eff distance within which a solver gives any mix of two modes: their common share
KEPT_FIELDS = 16       # fields of the sweep values nearest to the present one that are kept
TRANSVERSE = ('ex', 'ey', 'hx', 'hy')


@dataclass
class ModeFollowRecord:
    """Outcome of one solve: `order` (the modes of the solve in the order they are numbered), rank (place by effective
    index) and share of the followed field of every numbered mode; share of the followed one."""
    number: int
    order: list
    ranks: list
    shares: list
    share: float


@dataclass(eq=False)
class _Found:
    value: float          # of the swept parameter (0 without a sweep)
    omega: float
    points: np.ndarray    # (n, 2) [m]
    fields: dict          # TRANSVERSE -> complex64 (n,)


class ModeFollow:
    """Follows mode `number` of the first solve. store: the fields found so far, kept by the study for all its builds
    (attach); without it those of this solver."""

    def __init__(self, number):
        self.number = int(number)
        self._store, self._key, self._value_of = {}, 'modes', lambda: None
        self.record = None

    def attach(self, store, key, value_of):
        """Use the study's store under `key`; value_of() -> the value of the swept parameter (None without a sweep)."""
        self._store, self._key, self._value_of = store, key, value_of

    def recognise(self, modes, points, omega):
        """(ModeFollowRecord, warning text or None) of the solved modes (by effective index) at mode_fields points.
        ValueError when the followed mode is not among them."""
        value = self._value_of()
        value = 0.0 if value is None else float(value)
        found = self._store.setdefault(self._key, [])
        positions, warning = np.column_stack([points.x, points.y]), None
        fields = [{name: values for name, values in points.read(mode).items() if name in TRANSVERSE} for mode in modes]
        if not found:
            if self.number > len(modes):
                raise ValueError(f'follow_mode {self.number}: only {len(modes)} mode(s) were found here, where the '
                                 'followed mode is chosen: raise n_modes, or start the sweep where the mode exists')
            index, share = self.number - 1, 1.0
            shares = np.array([_share(fields[index], other, points.weights) for other in fields])
            kept = fields[index]
        else:
            last = min(found, key=lambda entry: (abs(entry.value - value), abs(entry.omega - omega)))
            moved = _moved(last, positions)
            shares = np.array([_share(moved, other, points.weights) for other in fields])
            index = int(np.argmax(shares)) if modes else 0
            partners = self._partners(modes, index)
            share = min(float(shares[partners].sum()), 1.0) if modes else 0.0
            warning = self._judged(modes, shares, index, partners, share)
            kept = fields[index] if len(partners) < 2 else _joined(moved, [fields[other] for other in partners],
                                                                   points.weights)
        place = min(self.number, len(modes)) - 1
        order = [other for other in range(len(modes)) if other != index]
        order.insert(place, index)
        found[:] = [entry for entry in found if (entry.value, entry.omega) != (value, omega)]
        found.append(_Found(value, omega, positions, {name: np.asarray(field, dtype=np.complex64)
                                                      for name, field in kept.items()}))
        found.sort(key=lambda entry: (abs(entry.value - value), abs(entry.omega - omega)))
        del found[KEPT_FIELDS:]
        self.record = ModeFollowRecord(place + 1, order, [other + 1 for other in order],
                                       [float(shares[other]) for other in order], share)
        return self.record, warning

    def text(self) -> str:
        """', followed mode 1: rank 2 by effective index, 99.8 % of the field followed' of the last solve."""
        record = self.record
        return '' if record is None else (f'; followed mode {record.number}: number {record.ranks[record.number - 1]} '
                                          f'by effective index, {record.share:.1%} of the field followed so far')

    @staticmethod
    def _partners(modes, index):
        indices = np.array([complex(mode.n_eff) for mode in modes])
        if not len(indices):
            return np.zeros(0, dtype=np.int64)
        return np.flatnonzero(np.abs(indices - indices[index]) <= PARTNER_INDEX * abs(indices[index]))

    def _judged(self, modes, shares, index, partners, share):
        """Warning text of a small share (None: recognised); ValueError when the mode is lost."""
        if share < OTHER_MODE:
            best = ('no mode was found' if not modes else
                    f'the most similar of the {len(modes)} modes, number {index + 1} (n_eff = '
                    f'{complex(modes[index].n_eff).real:.6g}), has {share:.0%} of its field')
            raise ValueError(f'the followed mode {self.number} is lost: {best}. Take smaller steps of the sweep, or '
                             'compute more modes (n_modes; n_eff_guess near it); below its cutoff it no longer exists')
        if share >= SAME_MODE:
            return None
        text = (f'the followed mode {self.number} (number {index + 1} by effective index, n_eff = '
                f'{complex(modes[index].n_eff).real:.6g}) has only {share:.0%} of the field followed so far')
        others = np.array(shares)
        others[partners] = 0.0
        second = int(np.argmax(others))
        if others[second] > 0.05:
            text += (f', number {second + 1} (n_eff = {complex(modes[second].n_eff).real:.6g}) has '
                     f'{others[second]:.0%}')
        return text + (': the two are mixing (an avoided crossing), and which one goes on is a matter of the step. '
                       'Take smaller steps of the sweep')


def _power(a, b, weights) -> complex:
    return complex(np.sum(weights * (a['ex'] * np.conj(b['hy']) - a['ey'] * np.conj(b['hx']))))


def _share(a, b, weights) -> float:
    own = abs(_power(a, a, weights) * _power(b, b, weights))
    return 0.0 if own == 0.0 else min(abs(_power(a, b, weights) * _power(b, a, weights)) / own, 1.0)


def _joined(followed, partners, weights) -> dict:
    """The part of the followed field in modes of one effective index, of which the solver gives any mix."""
    factors = [_power(followed, mode, weights) / (_power(mode, mode, weights) or 1.0) for mode in partners]
    return {name: sum(factor * mode[name] for factor, mode in zip(factors, partners)) for name in TRANSVERSE}


def _moved(found, positions) -> dict:
    """The fields of _Found at other positions: the nearest point, 0 outside the box of its points."""
    if found.points.shape == positions.shape and np.array_equal(found.points, positions):
        return found.fields
    from scipy.spatial import cKDTree   # changed meshes only
    nearest = cKDTree(found.points).query(positions)[1]
    low, high = found.points.min(axis=0), found.points.max(axis=0)
    margin = 0.05 * (high - low)   # the points lie inside the outer cells
    inside = np.all((positions >= low - margin) & (positions <= high + margin), axis=1)
    return {name: np.where(inside, values[nearest], 0.0) for name, values in found.fields.items()}
