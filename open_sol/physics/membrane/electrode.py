"""Electrodes beside the membrane as local parallel plates: pressure, its slope and curvatures in the deflection,
capacitance, charge and field energy at the quadrature points of the film in front of them, and the electrical records of
each (Electrode)."""
# The film is the other plate: a conductor at 0 V (metal, graphene, a metal coat). Every point sees its own plate pair: gap to
# the electrode g = gap - s w + sum t / eps_r, s = +1 for an electrode above the film (+z), -1 below; vacuum in the gap, any
# dielectric between the two conductors (on the electrode, or the film itself under a coat on its far side) in t / eps_r.
# Pressure towards the electrode p = eps0 V^2 / (2 g^2), along +z s p. With c = eps0 V^2:
#     s p = s c / (2 g^2), slope c / g^3 (a negative spring: bias softening), second derivative 3 s c / g^4, third 12 c / g^5.
# Capacitance C = int eps0 / g dA, charge C V, field energy 1/2 C V^2. A small voltage v beside V: force eta v with eta = int s eps0
# V / g^2 phi dA (the transduction factor of a shape phi) and charge C v + eta a.
# Left out: the fields at the rim of an electrode (share of the force about 2 g / (pi W)) and the tilt of the film (waves
# with q g not small: a film moved as cos(q x) has the electrostatic spring of plates x q g coth(q g), about 1 + (q g)^2 / 3).
#
# A time run: V(t) = bias_voltage + ac_voltage x time_function(t). A frequency response: bias and the complex ac_voltage.
import math
from dataclasses import dataclass, field

import numpy as np

from ...core.constants import EPS0

SIDES = {'below': -1.0, 'above': 1.0}
RIM_WARN = 0.03            # share of the force in the rim field, 2 g / (pi W), above which to warn
WAVE_WARN = 0.03           # (q g)^2 / 3 above which to warn
RIM_CONSEQUENCE = ('the field beside the electrode adds about this share to its force and capacitance, and acts on the film '
                   'next to it: pull-in and frequency shifts are too small by about this share')
WAVE_CONSEQUENCE = 'local parallel plates then make the softening by the bias too small by about this share'


@dataclass(eq=False)
class Electrode:
    """One electrode: bool elements of the film in front of it, side (SIDES), gap [m] from the flat film to it or to the
    dielectric on it, dielectric [m] = sum t / eps_r, bias [V], ac [V] complex, time_function(t) of the ac part or None.
    records: (frequency, voltage, charge, its motional part) per driven frequency."""
    name: str
    elements: np.ndarray
    side: str
    gap: float
    dielectric: float = 0.0
    bias: float = 0.0
    ac: complex = 0.0
    time_function: object = None
    records: list = field(default_factory=list)

    def voltage(self, t) -> float:
        """V(t) of a time run."""
        if self.time_function is None or self.ac == 0.0:
            return self.bias
        return self.bias + float(np.real(self.ac)) * float(self.time_function(t))

    @property
    def electrical_gap(self) -> float:
        return self.gap + self.dielectric


class ElectrodeFilm:
    """The electrodes of a film at the quadrature points: values(matrix CSR (points, dofs of a system)), weights [m^2; a line:
    m x width], each electrode's points together. evaluations: per electrode (matrix, weights, mesh element of each
    point). images: per electrode the factor drawn film -> whole film of its electrical values."""

    def __init__(self, electrodes, evaluations, free, images):
        import scipy.sparse
        self.electrodes = list(electrodes)
        counts = [len(weights) for _, weights, _ in evaluations]
        self.owner = np.repeat(np.arange(len(counts)), counts)
        self.every = scipy.sparse.vstack([matrix for matrix, _, _ in evaluations]).tocsr()    # held dofs too
        self.matrix = self.every[:, free].tocsr()
        self.transposed = self.matrix.T.tocsr()
        self.weights = np.concatenate([weights for _, weights, _ in evaluations])
        self.elements = np.concatenate([elements for _, _, elements in evaluations])
        self.side = np.array([SIDES[electrode.side] for electrode in electrodes])[self.owner]
        self.rest_gap = np.array([electrode.electrical_gap for electrode in electrodes])[self.owner]
        self.dielectric = np.array([electrode.dielectric for electrode in electrodes])[self.owner]
        self.images = np.asarray(images, dtype=np.float64)
        self.bias = np.array([electrode.bias for electrode in electrodes])

    # ---- at a deflection ----
    def gaps(self, w) -> np.ndarray:
        """Electrical gap [m] at the points for free-dof values w."""
        return self.rest_gap - self.side * (self.matrix @ w)

    def closed(self, gaps) -> np.ndarray:
        """Bool per point: the film touches the electrode (or the dielectric on it)."""
        return gaps <= self.dielectric

    def _strength(self, voltages):
        return (EPS0 * np.asarray(voltages) ** 2)[self.owner]

    def force(self, gaps, voltages) -> np.ndarray:
        """Free-dof force of the voltages (per electrode) [V]."""
        return self.transposed @ (self.weights * self.side * self._strength(voltages) / (2.0 * gaps ** 2))

    def spring(self, gaps, voltages) -> np.ndarray:
        """c / g^3 at the points: what the field takes off the stiffness [N / m^3]."""
        return self._strength(voltages) / gaps ** 3

    def stiffness(self, spring, every=False):
        """CSR of int spring u v (free dofs; every: all dofs of the system)."""
        import scipy.sparse
        matrix = self.every if every else self.matrix
        return (matrix.T @ (scipy.sparse.diags(spring * self.weights) @ matrix)).tocsr()

    def curvatures(self, gaps, voltages) -> tuple:
        """(second, third) derivative of the pressure along +z in w at the points."""
        strength = self._strength(voltages)
        return 3.0 * self.side * strength / gaps ** 4, 12.0 * strength / gaps ** 5

    def capacitances(self, gaps) -> np.ndarray:
        """Per electrode, whole film [F; a line: F/m]."""
        return self.images * np.bincount(self.owner, self.weights * EPS0 / gaps, len(self.electrodes))

    def transduction(self, gaps, voltages) -> np.ndarray:
        """(electrodes, free dofs) eta of the drawn film [N/V]: force per volt, charge per metre."""
        import scipy.sparse
        density = self.weights * self.side * EPS0 * np.asarray(voltages)[self.owner] / gaps ** 2
        split = scipy.sparse.csr_matrix((density, (self.owner, np.arange(self.owner.size))),
                                        shape=(len(self.electrodes), self.owner.size))
        return np.asarray((split @ self.matrix).todense())


class TimeElectrodes:
    """The electrodes of a time run (transient.MembraneStepper): the pull of V(t) at a deflection, and per step of each
    (values of SERIES, whole film). Arrays on the backend of place(xp)."""

    SERIES = ('deflection', 'voltage', 'charge', 'capacitance', 'force', 'source_work')

    def __init__(self, film, label):
        self.film, self.label = film, label
        ends = np.searchsorted(film.owner, np.arange(len(film.electrodes) + 1))
        self.parts = [slice(int(a), int(b)) for a, b in zip(ends[:-1], ends[1:])]
        self.xp = None
        self.rows = []

    def place(self, xp) -> None:
        film, self.xp = self.film, xp
        self.matrix, self.transposed = film.matrix, film.transposed
        if xp is not np:
            import cupyx.scipy.sparse
            self.matrix, self.transposed = (cupyx.scipy.sparse.csr_matrix(m) for m in (film.matrix, film.transposed))
        self.pressing = xp.asarray(0.5 * EPS0 * film.weights * film.side)
        self.rest_gap, self.side = xp.asarray(film.rest_gap), xp.asarray(film.side)
        self.dielectric, self.weights = xp.asarray(film.dielectric), xp.asarray(EPS0 * film.weights)
        self.owner = xp.asarray(film.owner)
        self.rows = []

    def pull(self, w, t):
        """Free-dof force at V(t) and w (one sync: the smallest gap); ValueError where the film touches."""
        xp = self.xp
        self.voltages = np.array([electrode.voltage(t) for electrode in self.film.electrodes])
        self.gaps = self.rest_gap - self.side * (self.matrix @ w)
        room = self.gaps - self.dielectric
        if not float(room.min()) > 0.0:
            owner = int(self.film.owner[int(room.argmin())]) if bool(xp.all(xp.isfinite(room))) else 0
            raise ValueError(f"{self.label}: the film snaps to electrode '{self.film.electrodes[owner].name}' at t = {t:.6g} s "
                             '(dynamic pull-in: the gap closes, and the contact is not modelled): lower the voltage')
        return self.transposed @ (self.pressing * xp.asarray(self.voltages ** 2)[self.owner] / (self.gaps * self.gaps))

    def record(self, t) -> None:
        """A row of the series from the gaps of the last pull."""
        xp, film = self.xp, self.film
        inverse = self.weights / self.gaps
        moved = self.rest_gap - self.gaps
        forces = 0.5 * inverse / self.gaps
        found = xp.stack([value for part in self.parts for value in
                          (moved[part].max(), moved[part].min(), inverse[part].sum(), forces[part].sum())])
        found = np.asarray(found if xp is np else found.get()).reshape(-1, 4)
        row = []
        for index, (high, low, capacitance, force) in enumerate(found):
            voltage, image = self.voltages[index], film.images[index]
            charge, work = image * capacitance * voltage, 0.0
            if self.rows:
                before = self.rows[-1][1][index]
                work = before[5] + 0.5 * (before[1] + voltage) * (charge - before[2])
            row.append((high if high >= -low else low, voltage, charge, image * capacitance, image * force * voltage ** 2, work))
        self.rows.append((t, row))

    def series(self, electrode) -> tuple:
        """(times, {SERIES: array}) of an electrode."""
        index = self.film.electrodes.index(electrode)
        table = np.array([row[index] for _, row in self.rows], dtype=np.float64)
        return np.array([t for t, _ in self.rows]), dict(zip(self.SERIES, table.T))


def admittance_table(electrode) -> dict:
    """{column: array} over the driven frequencies, as the electrostatic_transducer: voltage, current j omega q, admittance
    and its motional part (without ac voltage: no admittances)."""
    frequency = np.array([record[0] for record in electrode.records], dtype=np.float64)
    voltage, charge, motional = (np.array([record[k] for record in electrode.records], dtype=np.complex128)
                                 for k in (1, 2, 3))
    rate = 2j * math.pi * frequency
    table = {'frequency': frequency, 'voltage': voltage, 'current': rate * charge}
    if electrode.ac != 0.0:
        table['admittance'] = rate * charge / voltage
        table['motional_admittance'] = rate * motional / voltage
    return table
