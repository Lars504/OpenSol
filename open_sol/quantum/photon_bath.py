"""The bath of a vibration against the light in the resonator: a measured table of the occupation the vibration settles
at, and of the damping the light adds, over the intracavity photon number (PhotonBath)."""
# The table is measured, never derived here: the light absorbed by the structure (surface states, metal of an electrode,
# a superconductor broken by stray light) makes phonons at rates no field solver of the package knows.
#   occupation n_b(n_cav): what the vibration itself reaches in all its baths together, the direct action of the light
#     through radiation pressure taken out: from the ratio of the two motional sidebands (or their area) at weak
#     cooperativity, or n_f (Gamma + Gamma_opt) / Gamma less the back-action.
#   added linewidth Gamma_p / (2 pi) (n_cav) [Hz]: the energy damping Gamma - Gamma_0 beside that of the unlit
#     vibration, again without the optical damping (ring-down or linewidth against the photon number).
# The vibration then has the damping Gamma = Gamma_0 + Gamma_p and one bath of occupation n_b: noise input Gamma n_b.
# Literature that gives a hot bath (n_p, Gamma_p) beside the cold one (n_0, Gamma_0):
#   n_b = (Gamma_0 n_0 + Gamma_p n_p) / (Gamma_0 + Gamma_p).
# Between the points ln n_b and ln Gamma_p are linear in ln n_cav: two points give a power law, exactly.
import math

import numpy as np


class PhotonBath:
    """Occupation of the bath of one vibration and the linewidth [Hz] the light adds against the intracavity photon
    number (header). rows: (photon number, occupation, added linewidth) or (photon number, occupation), at least two,
    photon numbers > 0 and increasing, occupations > 0, the linewidths all 0 (none) or all > 0; else ValueError."""

    def __init__(self, rows):
        rows = [tuple(float(value) for value in row) for row in rows]
        if len(rows) < 2 or len({len(row) for row in rows}) != 1 or len(rows[0]) not in (2, 3):
            raise ValueError('needs at least two rows of photon number, bath occupation and added linewidth')
        table = np.array(rows, dtype=np.float64)
        if not np.all(np.isfinite(table)):
            raise ValueError('holds a value that is not finite')
        if not (np.all(table[:, 0] > 0.0) and np.all(np.diff(table[:, 0]) > 0.0)):
            raise ValueError('the photon numbers must be > 0 and increase from row to row (read on logarithmic axes)')
        if not np.all(table[:, 1] > 0.0):
            raise ValueError('the bath occupations must be > 0 (read on logarithmic axes)')
        added = table[:, 2] if table.shape[1] == 3 else np.zeros(len(rows))
        if np.any(added != 0.0) and not np.all(added > 0.0):
            raise ValueError('the added linewidths must be all 0 (the light adds no damping) or all > 0 (read on '
                             'logarithmic axes)')
        self.photon_numbers, self._log_photons = table[:, 0], np.log(table[:, 0])
        self._log_occupations = np.log(table[:, 1])
        self._log_linewidths = np.log(added) if np.all(added > 0.0) else None

    def covers(self, photon_number) -> bool:
        """Whether every one of the photon numbers lies in the table."""
        numbers, slack = np.asarray(photon_number, dtype=np.float64), 1e-9
        return bool(np.all(numbers >= self.photon_numbers[0] * (1.0 - slack))
                    and np.all(numbers <= self.photon_numbers[-1] * (1.0 + slack)))

    def at(self, photon_number) -> tuple:
        """(occupation, added linewidth [Hz]) at one photon number; outside the table those of its nearest end, so ask
        `covers` first."""
        place = math.log(max(float(photon_number), 1e-300))
        occupation = math.exp(np.interp(place, self._log_photons, self._log_occupations))
        added = 0.0 if self._log_linewidths is None else math.exp(np.interp(place, self._log_photons,
                                                                            self._log_linewidths))
        return occupation, added
