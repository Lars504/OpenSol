"""Columns of the membrane's resonance_table beside those of fem: the force of each mode on the clamps that have a
mobility and the Q of the loss into them (clamp_columns), and how localised each mode is (extent_columns)."""
# Clamp loss, first order in the mobility. At peak amplitude a the film pulls on a clamp with the total transverse force F a
# exp(j omega t), F = |sum of (K - omega^2 M) u over the held dofs of the clamp| at 1 m peak (consistent nodal forces: the
# shear of a plate included). The clamp moves with the velocity Y F a,
# the support takes the power Re Y (F a)^2 / 2, the mode holds m omega^2 a^2 / 2: 1 / Q = Re Y F^2 / (m omega^3).
# A clamp is one rigid pad: where the film ends on it at several separate places each is a pad of its own (sum of the F^2).
# Forces that cancel along one pad (a drum mode with a node line) tilt or bend the support, which Y does not know:
# warned about. Mirror planes: one that cuts a pad doubles its force (even) or cancels it (odd); one that does not
# gives a second pad and twice the mass, the same Q.
#
# Extent: e = rho_s |u|^2 (kinetic energy per area; a line with ribbon_width: per length), P = (int e)^2 / int e^2, which is
# the length or area itself for a mode spread evenly over it, and the centre of e.
import math
from dataclasses import dataclass

import numpy as np

from ...core.model_check import model_check_of
from .solver_common import _modes_text

CLAMP_FORCE, CLAMP_Q, TOTAL_Q = '_F_z', '_q_factor', 'total_q_factor'   # the first two after the name of the clamp
CANCELLED_WARN = 0.5      # |total force| / sum of its parts along a clamp below which its loss is doubted
_NAMED_SHARE = 0.01       # of 1 / Q: the loss such a clamp would have if all its parts pulled alike, below it nobody is told
MOVED_WARN = 0.05         # motion of a clamp / peak of the mode above which first order is doubted


@dataclass(frozen=True, eq=False)
class ClampPad:
    """A clamp with a mobility: column name, Re Y [m/(s N)] as f(frequency [Hz]) and where it holds the film: an outer
    face, or mesh edges."""
    name: str
    mobility: object
    face: str = ''
    edges: object = None


@dataclass(frozen=True, eq=False)
class _Place:
    """One connected piece of a clamp: positions among the held dofs, force factor of the whole pad and copies of the
    drawn film (module header: cut, and mass / mass of the drawn part, over the number of pads)."""
    held: np.ndarray
    cut: float
    loss: float
    parts: float


def _places(physics, system, pad) -> list:
    """The _Place pieces of a pad on the solved film."""
    fixed = system.global_ids[system.pencil.fixed]
    odd = physics._face_odd_mirrors
    planes = [(face in odd, physics._face_dofs(system, face)) for face in physics.mirror_planes()]
    places = []
    for dofs in physics._pad_pieces(system, pad):
        held = np.flatnonzero(np.isin(fixed, dofs))
        if not held.size:
            continue
        cuts = [is_odd for is_odd, on_plane in planes if np.isin(dofs, on_plane).any()]
        whole, count = 0.0 if any(cuts) else 2.0 ** len(cuts), 2.0 ** len(cuts)
        places.append(_Place(held, whole, whole ** 2 / count, count))   # parts: as if nothing cancelled, count^2 / count
    return places


def clamp_columns(physics):
    """(names, units, rows) for every resonance of the last eigen solve: force [N per m of peak amplitude] and Q of each
    clamp with a mobility, and the Q of everything together; None without such a clamp."""
    system = physics.system
    if not physics.clamp_pads or physics.eigen_solve is None or system is None or system.pencil is None:
        return None
    pencil = system.pencil
    stiffness, mass = (pencil.coupling_part(name).T.tocsr() for name in ('stiffness', 'mass'))
    inertia = pencil.part('mass')
    pads = [(pad, _places(physics, system, pad)) for pad in physics.clamp_pads]
    bare = [pad.name for pad, places in pads if not places]
    if bare:
        raise ValueError(f"{physics._label()}: clamp {', '.join(bare)} has a mobility but holds no film")
    rows, cancelled, moved = [], {pad.name: [] for pad in physics.clamp_pads}, []
    for resonance in physics.eigen_solve.resonances:
        unit = physics.unit_mode(system, resonance)
        if unit is None:
            rows.append([math.nan] * (2 * len(pads) + 1))
            continue
        vector, omega = unit[0], float(np.real(resonance.omega))
        frequency = omega / (2.0 * math.pi)
        modal_mass = float(np.real(np.vdot(vector, inertia @ vector)))
        nodal = stiffness @ vector - omega * omega * (mass @ vector)
        row, losses, doubted = [], [], []
        for pad, places in pads:
            mobility = _mobility(physics, pad, frequency)
            squares = np.array([abs(nodal[place.held].sum()) ** 2 for place in places])
            force = math.sqrt(float(squares @ [place.cut ** 2 for place in places]))
            per_loss = mobility / (modal_mass * omega ** 3)
            loss = per_loss * float(squares @ [place.loss for place in places])
            uncancelled = per_loss * sum(place.parts * np.abs(nodal[place.held]).sum() ** 2 for place in places)
            row += [force, 1.0 / loss if loss > 0.0 else math.inf]
            losses.append(loss)
            doubted.append((pad.name, loss, uncancelled))
            if mobility * force / omega > MOVED_WARN:
                moved.append((frequency, mobility * force / omega))
        total = 1.0 / float(resonance.q_factor) + math.fsum(losses)
        for name, loss, uncancelled in doubted:
            if loss < CANCELLED_WARN ** 2 * uncancelled and uncancelled > _NAMED_SHARE * max(total, uncancelled):
                cancelled[name].append((frequency, math.sqrt(loss / uncancelled)))
        rows.append([*row, 1.0 / total if total != 0.0 else math.inf])
    _warn(physics, {name: found for name, found in cancelled.items() if found}, moved)
    names = [name for pad in physics.clamp_pads for name in (pad.name + CLAMP_FORCE, pad.name + CLAMP_Q)]
    return [*names, TOTAL_Q], ['N/m', '1'] * len(pads) + ['1'], rows


def _mobility(physics, pad, frequency) -> float:
    value = float(pad.mobility(frequency))
    if not 0.0 <= value < math.inf:
        raise ValueError(f"{physics._label()}: the mobility of clamp '{pad.name}' is {value:.4g} m/(s N) at {frequency:.6g} "
                         'Hz: it must be >= 0 (its real part: the power that the support takes)')
    return value


def _warn(physics, cancelled, moved) -> None:
    check = model_check_of(physics.domain)
    for name, found in cancelled.items():
        check.warn(f"{physics._label()}: clamp '{name}': the forces along it pull in opposite directions and mostly cancel "
                   f'(in brackets what is left of them): {_modes_text(found)}',
                   'mobility counts the total force alone, so the loss of these modes by tilting or bending the support is '
                   'missing and their Q too high; give each part of the clamp that moves on its own an outline of its own',
                   key=(physics.name, 'clamp forces cancel', name, physics._reruns))
    if moved:
        check.warn(f'{physics._label()}: a clamp moves by much of the motion of the film (in brackets, of its peak): '
                   f'{_modes_text(moved)}',
                   'clamp Q factors hold for clamps that hardly move; draw the support in a solid model instead',
                   key=(physics.name, 'clamp moves', physics._reruns))


def extent_columns(physics):
    """(names, units, rows) for every resonance of the last eigen solve: participation length [m] (1D) or area [m^2] of
    the whole film, and the centre [m] of the kinetic energy in the drawn part; None before a solve."""
    system = physics.system
    if physics.eigen_solve is None or system is None or system.pencil is None:
        return None
    fields = [resonance.field for resonance in physics.eigen_solve.resonances]
    if not fields:
        return None
    total, squared, first = 0.0, 0.0, 0.0
    for values, weights, density, points in physics._shape_samples(system, fields):
        energy = density * np.abs(values) ** 2                       # (modes, points)
        total = total + energy @ weights
        squared = squared + energy ** 2 @ weights
        first = first + (energy * weights) @ points
    images = physics._mirror_images(system)
    rows = []
    for mode, field in enumerate(fields):
        if not total[mode] > 0.0:
            rows.append([math.nan] * (1 + first.shape[1]))
            continue
        shown = physics._displacement_dofs()
        whole = 1.0 if images is None else float(images[shown][int(np.argmax(np.abs(field[shown])))])
        rows.append([whole * total[mode] ** 2 / squared[mode], *(first[mode] / total[mode])])
    line = physics._dof_points().shape[1] == 1
    names = ['participation_length', 'centre_x'] if line else ['participation_area', 'centre_x', 'centre_y']
    return names, ['m' if line else 'm^2'] + ['m'] * (len(names) - 1), [list(map(float, row)) for row in rows]
