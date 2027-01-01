"""Windings made of several coils (numpy only): the connection of coils in series and in parallel paths, the winding
impedance matrix from the coil matrix and the leakage of winding pairs, and the fields of given coil currents with their
loss forms (DrivenFields, LossObjects), which the AC solvers fill (solver_ac, solver_ac_fem, solver_ac_fem3d).

A winding is a list of parallel paths, a path a list of (coil, sign) in series: sign -1 is a coil entered at its other
end. With C (paths, coils) the signs, path currents i_p give the coil currents C^T i_p and the path voltages C V, so the
path matrix is Z_p = C Z C^T. Paths of one winding share their voltage and add their currents: with B (paths, windings)
the membership, Z_w = (B^T Z_p^-1 B)^-1 and i_p = Z_p^-1 B Z_w I (`Connection.reduce`).

Loss forms: R Hermitian in Ohm (Ohm/m planar) with the time-average loss P = (1/2) Re(I^H R I) of peak phasors I
(I^H R I of rms ones). Summed over every lossy object they give the Hermitian part of Z."""
import math
from dataclasses import dataclass

import numpy as np

PATH_SEPARATOR = '|'
# |sum of the loss matrices - Re Z| / max |Re Z| above which the result warns: the triangles and tetrahedra meet the
# power balance to the solver's round-off; on rectangular cells mu_dc_loss at an interface is a mean of two cells
LOSS_BALANCE_TOLERANCE = 1e-3
LOSS_CHUNK = 4096   # elements whose point fields of every pattern are formed at once (loss_forms)


@dataclass(frozen=True, eq=False)
class Winding:
    """One winding: name and its parallel paths, each ((coil name, +1 / -1), ...) in series; spectrum: the complex
    peak phasors (orders,) of its periodic current [A] (order 0: the mean; harmonic_analysis.periodic_coefficients),
    None without one; corners: positions in the period (0..1) where the current bends."""
    name: str
    paths: tuple
    spectrum: np.ndarray | None = None
    corners: np.ndarray = ()

    @property
    def coils(self) -> tuple:
        return tuple(coil for path in self.paths for coil, _ in path)


def parse_paths(entries) -> tuple:
    """Paths ((coil, sign), ...) of a coil list: names in series, a leading '-' reverses a coil, the entry '|' starts
    a parallel path. ValueError: an empty list or path, a coil named twice."""
    paths, path = [], []
    for entry in [*entries, PATH_SEPARATOR]:
        text = str(entry).strip()
        if text == PATH_SEPARATOR:
            if not path:
                raise ValueError(f"no coil in a path: list the coils in series, with '{PATH_SEPARATOR}' between two "
                                 'parallel paths')
            paths.append(tuple(path))
            path = []
            continue
        sign = -1 if text.startswith('-') else 1
        name = text[1:].strip() if text[:1] in ('-', '+') else text
        if not name:
            raise ValueError(f'an entry without a coil name: {entry!r}')
        path.append((name, sign))
    names = [name for path in paths for name, _ in path]
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise ValueError(f"{', '.join(twice)}: a coil stands more than once in the winding")
    return tuple(paths)


def connection_problems(windings, coil_names) -> tuple:
    """(errors, the coils of no winding) of windings over the coils: unknown coils, coils in two windings."""
    errors, owner = [], {}
    for winding in windings:
        for coil in winding.coils:
            if coil not in coil_names:
                errors.append(f"winding '{winding.name}': no coil or conductor '{coil}' (there are: "
                              f"{', '.join(coil_names) or 'none'})")
            elif coil in owner:
                errors.append(f"coil '{coil}' stands in two windings, '{owner[coil]}' and '{winding.name}': a turn "
                              'belongs to one winding')
            owner.setdefault(coil, winding.name)
    return errors, [name for name in coil_names if name not in owner]


class Connection:
    """The windings over coils in a given order: names, patterns C (paths, coils) of the signs, owner (paths,) the
    winding of each path and `open_coils`, those of no winding. ValueError for connection_problems' errors."""

    def __init__(self, windings, coil_names):
        errors, self.open_coils = connection_problems(windings, coil_names)
        if errors:
            raise ValueError('; '.join(errors))
        self.names = tuple(winding.name for winding in windings)
        position = {name: index for index, name in enumerate(coil_names)}
        paths = [(index, path) for index, winding in enumerate(windings) for path in winding.paths]
        self.owner = np.array([index for index, _ in paths], dtype=np.int64)
        self.patterns = np.zeros((len(paths), len(coil_names)))
        for row, (_, path) in enumerate(paths):
            for coil, sign in path:
                self.patterns[row, position[coil]] = sign

    @property
    def parallel(self) -> bool:
        return self.owner.size > len(self.names)

    def reduce(self, path_impedance) -> tuple:
        """(path currents per ampere of each winding (paths, windings), winding matrix Z_w) of the path matrix."""
        count = len(self.names)
        if not self.parallel:
            return np.eye(count, dtype=np.complex128), np.asarray(path_impedance, dtype=np.complex128)
        member = np.zeros((self.owner.size, count))
        member[np.arange(self.owner.size), self.owner] = 1.0
        try:
            shared = np.linalg.solve(path_impedance, member)
            matrix = np.linalg.inv(member.T @ shared)
        except np.linalg.LinAlgError:
            matrix = np.full((count, count), np.nan)
        if not np.isfinite(matrix).all():
            raise ValueError('the parallel paths have no resistance and no impedance between them, so how the current '
                             'divides is not defined: give the coils a sigma_dc') from None
        return shared @ matrix, matrix

    def coil_currents(self, path_currents) -> np.ndarray:
        """(windings, coils) coil currents of path currents (paths, windings) per ampere of each winding."""
        return np.asarray(path_currents).T @ self.patterns


def coupling_and_leakage(impedance, omega) -> tuple:
    """((n, n) coupling factor L_ij / sqrt(L_ii L_jj), (n, n) leakage inductance L_ii - L_ij L_ji / L_jj: what
    port i shows with port j shorted, both without resistance); the diagonal 1 and 0; nan beside a non-positive L."""
    inductance = np.asarray(impedance).imag / float(omega)
    own = np.diag(inductance)
    with np.errstate(invalid='ignore', divide='ignore'):
        mutual = inductance * inductance.T
        coupling = np.where(np.outer(own, own) > 0.0,
                            inductance / np.sqrt(np.maximum(np.outer(own, own), 0.0)), np.nan)
        leakage = np.where(own[None, :] > 0.0, own[:, None] - mutual / own[None, :], np.nan)
    np.fill_diagonal(leakage, 0.0)
    return coupling, leakage


@dataclass(frozen=True, eq=False)
class DrivenFields:
    """The fields of m current patterns on one factorised operator, every other source off: currents (m, coils) [A] of
    the unfolded coils, potential (m, ...) the solver's unknown, drives (m, coils) the applied fields v of the solid
    conductors in the solver's own unit (0 for stranded coils). steady: the direct-current limit, E = the applied field
    alone and potential 0 (its magnetic field is not computed, it loses nothing). passive: (m, pieces) the v of the
    isolated passive pieces (passive_pieces), None without any."""
    currents: np.ndarray
    potential: np.ndarray
    drives: np.ndarray
    steady: bool = False
    passive: np.ndarray | None = None

    def combined(self, factors) -> 'DrivenFields':
        """The fields of the patterns' combinations: factors (m, n) per pattern and new field."""
        factors = np.asarray(factors, dtype=np.complex128).T
        return DrivenFields(factors @ self.currents, np.tensordot(factors, self.potential, 1), factors @ self.drives,
                            self.steady, None if self.passive is None else factors @ self.passive)


@dataclass(frozen=True, eq=False)
class LossObjects:
    """What a loss is listed by: names, the coils first, then the materials of the other lossy regions; labels (items,)
    the object of every element / cell, -1 outside all of them. Thin layers and impedance boundaries come on top, by
    their own names (the solver's surface_loss_forms)."""
    names: tuple
    labels: np.ndarray


def loss_objects(solver, regions) -> LossObjects:
    """LossObjects of the solver's devices (winding_devices()) over the materials `regions` ((name, bool mask of
    the solver's items), later ones over earlier ones)."""
    devices = solver.winding_devices()
    names = [name for name, _, _ in devices]
    labels = np.full(solver.n_loss_items, -1, dtype=np.int64)
    for name, mask in regions:
        labels[solver.loss_item_mask(mask)] = len(names)
        names.append(f'{name} (material)')
    for index, (_, mask, _) in enumerate(devices):
        labels[np.asarray(mask, dtype=bool).reshape(-1)] = index
    return LossObjects(tuple(names), labels)


def add_products(total, labels, left, right) -> None:
    """Add sum_p conj(left_p) right_p of every item, left and right (items, p, m), to total (objects, m, m) at the
    item's label (-1: dropped): per object one matrix product, or per item where every item is its own object."""
    found = np.unique(labels[labels >= 0])
    if 4 * found.size > labels.size:
        rows = np.flatnonzero(labels >= 0)
        np.add.at(total, labels[rows], np.matmul(np.conj(left[rows]).swapaxes(-1, -2), right[rows]))
        return
    patterns = left.shape[-1]
    for label in found:
        rows = labels == label
        total[label] += np.conj(left[rows].reshape(-1, patterns)).T @ right[rows].reshape(-1, patterns)


def add_resistance(total, labels, resistance, currents) -> None:
    """Add conj(I_a) I_b R of the items' resistances [Ohm] (items,) carrying currents (m,) at their labels."""
    kept = labels >= 0
    share = np.bincount(labels[kept], weights=resistance[kept], minlength=total.shape[0])
    found = np.flatnonzero(share)
    total[found] += share[found, None, None] * np.outer(np.conj(currents), currents)


def anti_hermitian_loss(products) -> np.ndarray:
    """(G - G^H) / 2j of form products G (..., m, m) = conj(a) K a: the loss part of a complex symmetric K."""
    return (products - np.conj(np.swapaxes(products, -1, -2))) / 2j


def common_mirror_factor(solver, what) -> float:
    """The images every coil counts; ValueError when they differ (Z is then no symmetric matrix of one network)."""
    factors = {factor for _, _, factor in solver.winding_devices()}
    if len(factors) > 1:
        raise ValueError(f'{what}: some coils reach a mirror plane (or sector cut) and some do not, so they differ in '
                         'the number of images they count, and one matrix cannot hold both. Draw the whole model, or '
                         'put every coil on or off the planes')
    return factors.pop()


def loss_matrices(solver, objects, fields) -> tuple:
    """(names, R (objects, m, m)) of every object with a loss for the patterns of `fields`, its images counted with the
    coils' mirror factor (as in Z); ValueError when the coils have different ones."""
    factor = common_mirror_factor(solver, 'loss matrices')
    volume = sum(solver.loss_forms(fields, objects.labels, len(objects.names)))
    surface = solver.surface_loss_forms(fields)
    forms = np.concatenate([volume, *(form[None] for form in surface.values())])
    names = (*objects.names, *surface)
    kept = [index for index in range(len(names)) if np.any(forms[index] != 0.0)]
    return tuple(names[index] for index in kept), factor * forms[kept]


def quadratic_loss(forms, currents) -> np.ndarray:
    """(1/2) Re(I^H R I) of forms (..., m, m) and peak phasors (m,)."""
    currents = np.asarray(currents, dtype=np.complex128)
    return 0.5 * np.einsum('a,...ab,b->...', currents.conj(), forms, currents).real


def balance_error(forms, impedance) -> float:
    """max |sum R_k - Hermitian part of Z| / max |Re Z| (0 for a lossless matrix without forms)."""
    impedance = np.asarray(impedance)
    resistive = 0.5 * (impedance + impedance.conj().T)
    scale = float(np.abs(resistive).max(initial=0.0))
    total = forms.sum(axis=0) if len(forms) else np.zeros_like(resistive)
    difference = float(np.abs(total - resistive).max(initial=0.0))
    return 0.0 if difference == 0.0 else difference / scale if scale > 0.0 else math.inf


class WindingList:
    """Mixin of the AC solvers: the winding features, by name over the coils (checked where they are used),
    and the materials' (name, mask) a loss is listed by (loss_objects)."""
    windings = ()
    loss_regions = ()
    moving = ()   # moving conductors (the solvers that have them)

    def add_winding(self, winding) -> Winding:
        if any(other.name == winding.name for other in self.windings):
            raise ValueError(f"{self._label()}: two windings named '{winding.name}'")
        self.windings = (*self.windings, winding)
        return winding


class CoilSuperposition(WindingList):
    """Mixin of the 2D AC solvers: coil matrices and loss forms by superposition on the kept factor. The solver gives
    `coils`, omega, _ring(), _label(), driven_fields, _coil_linkages, _stranded_resistance and loss_forms;
    harmonics: the harmonic_losses feature (harmonic_losses.HarmonicLosses), None without one."""
    harmonics = None

    def winding_devices(self) -> list:
        """[(name, bool mask of the coil's items, mirror_factor)] in the order of the matrices."""
        return [(coil.name, coil.elements, coil.mirror_factor) for coil in self.coils]

    def _check_superposition(self, what) -> None:
        """The refusals of a superposition solve: no solve of the current model yet, no coil, a voltage drive."""
        if self._n_harmonic_solves == 0 or self._host_dirty or self.system.operator_dirty:
            raise RuntimeError(f'{self._label()}: {what} needs a solve of the current model first')
        if not self.coils:
            raise ValueError(f'{self._label()}: {what} needs at least one coil')
        for coil in self.coils:
            if coil.drive == 'voltage':
                raise ValueError(f"{self._label()}: {what} drives every coil by its current; solid conductor "
                                 f"'{coil.name}' is voltage-driven: set its drive to current")

    def unit_fields(self) -> DrivenFields:
        """The fields of each coil alone at 1 A (unfolded), one back-substitution each on the kept factor."""
        self._check_superposition('the impedance matrix')
        return self.driven_fields(np.eye(len(self.coils)))

    def coil_voltages(self, fields) -> np.ndarray:
        """(m, coils) complex terminal voltages of the unfolded coils [V/m planar, V axisymmetric] (coil_results)."""
        ring = self._ring()
        voltages = ring * fields.drives
        linkages = None if fields.steady else self._coil_linkages(fields.potential)
        for index, coil in enumerate(self.coils):
            if coil.conductor == 'stranded':
                voltage = self._stranded_resistance(coil, fields.steady) * fields.currents[:, index]
                if linkages is not None:
                    voltage = voltage + 1j * self.omega * ring * linkages[:, index]
                voltages[:, index] = coil.mirror_factor * voltage
        return voltages

    def check_winding_sources(self, what) -> None:
        """ValueError when anything but the windings drives the field: `what` sums the losses of the windings' currents
        alone (the definition refuses the features; this is the coupled or computed rest)."""
        if self._foreign_sources():
            raise ValueError(f'{self._label()}: {what} sums the losses of the winding currents, but a held potential, '
                             'an applied field or a coupled current density other than 0 drives the field too: remove '
                             'it, or use the transient physics magnetic_fields_transient with periodic_steady_state')

    def _carry(self, currents) -> None:
        """The unfolded coil currents (coils,) [A] as the coils' drives (a solid one: its drawn part)."""
        for coil, current in zip(self.coils, currents):
            coil.value = complex(current) / (coil.mirror_factor if coil.conductor == 'solid' else 1.0)
