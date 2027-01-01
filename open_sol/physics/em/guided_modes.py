"""Which cross-section modes are guided: the index where radiation starts (leak_index), the guided mark, and the
search that goes on below the first shift until the guided modes asked for are found (complete_search; em_modes on
both meshes)."""
# Radiation: a mode leaves through a cpml face when a wave of the same beta exists in the medium behind that face, which
# the layer continues outward unchanged. Behind an x face it is a stack of layers along y (claddings, the film of a
# ridge): its waves reach up to the largest slab mode index of that stack (k_x = 0), behind a y face along x likewise.
# So guided <=> Re n_eff > leak index, over the cpml faces; walls and periodic faces let nothing out. The index of the
# stack (fields uniform across the face, exp(-j beta z)):
#   E along the layers:      d/ds (1/mu dE/ds) + k0^2 eps_along E = beta^2 / mu E
#   H along the layers:      d/ds (1/eps_zz dH/ds) + k0^2 mu H = beta^2 / eps_normal H
# by linear elements with a lumped mass (a symmetric tridiagonal matrix; the interface conditions are natural ones).
# A cpml end of the stack continues by OPEN_END_WAVELENGTHS of its last medium with a free end, so a uniform cladding
# gives its own index exactly. A bend shifts the limit along x (every bent mode radiates a little): the straight stack
# is taken, and the layer share tells the strongly leaking ones.
# Search: one shift-invert solve has seen every mode within |beta^2 - shift| <= search_radius (its smallest |theta|), or
# only those ranked above its last mode when it returned all it was asked for. While guided modes are missing and the
# seen range ends above the limit, another solve is shifted to that end (same assembly and basis size, one factor).
import math
from dataclasses import replace

import numpy as np

from ...core.constants import C0

GUIDED_LAYER_SHARE = 0.1    # a mode with more of its |H_t|^2 in the absorbing layer is marked as not guided
MAX_EXTRA_SHIFTS = 6        # further shifts of one search
NEGATIVE_LOSS_DB_PER_CM = 1e-3   # gain above this in a passive cross-section is reported (rounding: ~1e-9)
OPEN_END_WAVELENGTHS = 1.0  # vacuum wavelengths of the last medium added beyond a cpml end of the stack
_STEPS_PER_WAVELENGTH = 100   # nodes per wavelength in the densest medium of the stack
_SAME_MODE_GAP = 1e-6       # two solves' beta^2 / k0^2 this close may be one mode (then its overlap decides)
_SAME_MODE_OVERLAP = 0.5
_SHIFT_STEP = 1e-4          # of k0^2: the next shift lies this far below the end of the seen range


# ---- where radiation starts ----
def _stack_index(steps, stiffness, mass, potential, fixed_lo, fixed_hi, k0):
    """Largest Re beta / k0 of d/ds (stiffness du/ds) + k0^2 potential u = beta^2 mass u on cells `steps` [m] with
    per-cell coefficients (0 when no wave propagates); fixed ends: u = 0."""
    from scipy.linalg import eigh_tridiagonal
    n_nodes = steps.size + 1
    conductance = stiffness / steps
    lumped_mass, diagonal = np.zeros(n_nodes, mass.dtype), np.zeros(n_nodes, mass.dtype)
    for side in (slice(0, -1), slice(1, None)):
        lumped_mass[side] += 0.5 * steps * mass
        diagonal[side] += 0.5 * steps * k0 ** 2 * potential - conductance
    keep = slice(int(fixed_lo), n_nodes - int(fixed_hi))
    lumped_mass, diagonal, coupling = lumped_mass[keep], diagonal[keep], conductance[1 * fixed_lo:steps.size - fixed_hi]
    if diagonal.size == 0:
        return 0.0
    if np.all(np.isreal(lumped_mass)) and np.all(lumped_mass.real > 0.0):
        scale = 1.0 / np.sqrt(lumped_mass.real)
        last = diagonal.size - 1
        beta_squared = eigh_tridiagonal(diagonal.real * scale ** 2, coupling.real * scale[:-1] * scale[1:],
                                        eigvals_only=True, select='i', select_range=(last, last))[-1]
    else:   # a metal in the stack (negative permittivity): no definite mass
        matrix = np.diag(diagonal) + np.diag(coupling, 1) + np.diag(coupling, -1)
        values = np.linalg.eigvals(matrix / lumped_mass[:, None])
        beta_squared = np.max(values.real)
    return math.sqrt(max(float(beta_squared), 0.0)) / k0


def stack_leak_index(thicknesses, eps_along, eps_normal, eps_zz, mu, pec, omega, open_ends=(True, True),
                     magnetic_ends=(False, False)) -> float:
    """Largest index of a wave running in a stack of layers (thicknesses [m], complex relative permittivity along the
    layers across z, normal to them and along z, mu, bool pec per layer): open_ends: the stack goes on beyond this end
    (a cpml face); magnetic_ends: a pmc / symmetric wall there, else an electric one. 0 when nothing propagates."""
    k0 = float(omega) / C0
    thicknesses = np.asarray(thicknesses, dtype=np.float64)
    columns = [np.asarray(values, dtype=np.complex128) for values in (eps_along, eps_normal, eps_zz, mu)]
    pec = np.asarray(pec, dtype=bool)
    if all(np.all(values[~pec].real > 0.0) for values in columns):   # losses move no limit
        columns = [values.real for values in columns]
    largest = 0.0
    edges = np.flatnonzero(np.diff(np.concatenate(([True], pec, [True])).astype(int)))   # runs between conductors
    for first, last in zip(edges[::2], edges[1::2]):
        layers = slice(first, last)
        ends = [open_ends[side] and at_end for side, at_end in ((0, first == 0), (1, last == pec.size))]
        magnetic = [magnetic_ends[side] and at_end for side, at_end in ((0, first == 0), (1, last == pec.size))]
        along, normal, axial, permeability = (values[layers] for values in columns)
        index = float(np.sqrt(np.max(np.abs(np.concatenate([along * permeability, normal * permeability,
                                                            axial * permeability])))))
        step = 2.0 * math.pi / k0 / (max(index, 1e-3) * _STEPS_PER_WAVELENGTH)
        lengths, cell = thicknesses[layers], np.arange(last - first)
        if ends[0]:
            lengths, cell = np.concatenate(([2.0 * math.pi / k0 * OPEN_END_WAVELENGTHS], lengths)), np.append(0, cell)
        if ends[1]:
            lengths = np.append(lengths, 2.0 * math.pi / k0 * OPEN_END_WAVELENGTHS)
            cell = np.append(cell, cell[-1])
        counts = np.maximum(np.ceil(lengths / step), 1).astype(int)
        cell, steps = np.repeat(cell, counts), np.repeat(lengths / counts, counts)
        # E along the layers vanishes at electric ends, H along them at magnetic ones; a free end elsewhere
        electric = [not end and not wall for end, wall in zip(ends, magnetic)]
        largest = max(largest,
                      _stack_index(steps, 1.0 / permeability[cell], 1.0 / permeability[cell], along[cell], *electric, k0),
                      _stack_index(steps, 1.0 / axial[cell], 1.0 / normal[cell], permeability[cell], *magnetic, k0))
    return largest


def faces_leak_index(stacks, boundary_config, omega) -> float | None:
    """Largest stack_leak_index over the cpml faces, None without one. stacks(face) -> (thicknesses, eps_along,
    eps_normal, eps_zz, mu, pec) of the cells behind a face, along it in rising coordinate."""
    magnetic = ('pmc', 'symmetric')
    kinds = {face: getattr(boundary_config, face).value for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')}
    found = []
    for face, kind in kinds.items():
        if kind == 'cpml':
            ends = [kinds[f"{'y' if face[0] == 'x' else 'x'}_{side}"] for side in ('lo', 'hi')]
            # periodic ends: the free ends of the lowest Bloch wave of the stack
            found.append(stack_leak_index(*stacks(face), omega, open_ends=[end == 'cpml' for end in ends],
                                          magnetic_ends=[end in magnetic or end in ('periodic', 'bloch')
                                                         for end in ends]))
    return max(found) if found else None


# ---- the guided mark ----
def is_guided(mode, leak_index) -> bool:
    """Whether a mode carries power without radiating: Re n_eff above leak_index (None: closed walls, every propagating
    mode) and at most GUIDED_LAYER_SHARE of its |H_t|^2 in the absorbing layer."""
    index = complex(mode.n_eff)
    return (index.real > (leak_index or 0.0) and index.real > abs(index.imag)
            and float(mode.pml_fraction) <= GUIDED_LAYER_SHARE)


def _numbers_text(numbers):
    """'2', '2 and 4', '2 to 5' of ascending mode numbers."""
    if len(numbers) > 2 and numbers[-1] - numbers[0] == len(numbers) - 1:
        return f'{numbers[0]} to {numbers[-1]}'
    return ' and '.join(filter(None, (', '.join(map(str, numbers[:-1])), str(numbers[-1]))))


def _joined(modes, found):
    """`modes` plus those of `found` that are not among them (same beta^2 and overlap)."""
    from .cross_section_modes import mode_overlap
    joined = list(modes)
    for mode in found:
        k0_squared = (mode.omega / C0) ** 2
        same = any(abs(mode.beta ** 2 - other.beta ** 2) <= _SAME_MODE_GAP * k0_squared
                   and mode_overlap(mode, other) > _SAME_MODE_OVERLAP for other in modes)
        if not same:
            joined.append(mode)
    return joined


def complete_search(solve, n_modes, leak_index, search_at, guess=None, guided_only=True):
    """(CrossSectionSolve, messages): `solve` continued at lower shifts by search_at(n_eff_guess, count) ->
    CrossSectionSolve of up to count modes until n_modes guided modes are known or nothing above leak_index is left unseen; the guided modes
    first, each group by descending Re beta^2, at most n_modes. messages: fewer guided modes than asked for and why
    (guess: the user's index guess, above which nothing was searched on purpose). Info of the result: of the first
    solve, the seconds, applications and dropped modes of all of them, 'shifts' (their indices), 'warnings'.
    guided_only False (wave ports, which also take evanescent and leaky modes): every mode counts, by Re beta^2."""
    n_modes = int(n_modes)
    info, modes = dict(solve.info), list(solve.modes)
    shifts, warnings = [complex(info['shift_index']).real], list(info['warnings'])
    limit = 0.0 if leak_index is None else float(leak_index)
    k0_squared = (float(info['omega']) / C0) ** 2

    def seen_down_to(result, count):   # Re beta^2 / k0^2
        end = (float(np.real(result.info['shift'])) - float(result.info['search_radius'])) / k0_squared
        if len(result.modes) >= count:   # the rest of the seen disk was cut off
            end = max(end, min(complex(mode.beta ** 2).real for mode in result.modes) / k0_squared)
        return end

    def counts(mode):
        return not guided_only or is_guided(mode, leak_index)

    reached, count = seen_down_to(solve, n_modes), n_modes
    while sum(map(counts, modes)) < n_modes and reached > limit ** 2 and len(shifts) <= MAX_EXTRA_SHIFTS:
        shifts.append(math.sqrt(max(reached - _SHIFT_STEP, 1e-6)))
        result = search_at(shifts[-1], count)
        modes = _joined(modes, result.modes)
        warnings += [warning for warning in result.info['warnings'] if warning not in warnings]
        for name in ('seconds', 'assembly_seconds', 'factor_seconds', 'eigen_seconds', 'operator_applications',
                     'pml_modes_dropped'):
            info[name] += result.info[name]
        lower = seen_down_to(result, count)
        if lower >= reached:   # a crowd of leaky modes fills the answer: look past it
            count *= 2
        reached = min(reached, lower)
    order = sorted(range(len(modes)), key=lambda index: (not counts(modes[index]),
                                                         -round(complex(modes[index].beta ** 2).real / k0_squared, 12),
                                                         -complex(modes[index].beta ** 2).imag))
    if leak_index is None and len(shifts) == 1:
        order = range(len(modes))   # closed walls: the solve's own order, evanescent modes included
    modes = [modes[index] for index in order][:n_modes]
    guided = [is_guided(mode, leak_index) for mode in modes]
    info.update(shifts=shifts, warnings=warnings)
    messages = []
    if leak_index is None:
        if len(modes) < n_modes:
            messages.append(f'{len(modes)} of the {n_modes} modes asked for were found')
    elif sum(guided) < n_modes:
        text = f'{sum(guided)} guided mode(s) found of the {n_modes} modes asked for'
        if reached > limit ** 2:
            text += (f': the search stopped at n_eff = {math.sqrt(reached):.4g} after {len(shifts)} shifts, above n_eff '
                     f'= {limit:.5g} where radiation starts; set n_eff_guess near the wanted modes')
        elif guess is not None and shifts[0] <= limit:
            text += f': the index guess {guess:.5g} lies below n_eff = {limit:.5g}, where radiation starts'
        else:
            above = '' if guess is None else f' and below the index guess {guess:.5g}'
            text += f': no more exist above n_eff = {limit:.5g}, where radiation into the surroundings starts{above}'
        leaky = [number for number, mark in enumerate(guided, start=1) if not mark]
        if leaky:
            text += (f'. Mode(s) {_numbers_text(leaky)} are leaky or sit in the absorbing layer (guided = 0 in the mode '
                     'table): their index and loss depend on the window and the layer')
        touching = [number for number, (mode, mark) in enumerate(zip(modes, guided), start=1)
                    if not mark and complex(mode.n_eff).real > limit]
        if touching:
            text += (f'; mode(s) {_numbers_text(touching)} lie above that limit but have more than '
                     f'{GUIDED_LAYER_SHARE:.0%} of their energy in the layer: a larger window tells whether they are '
                     'guided')
        messages.append(text)
    return replace(solve, modes=modes, info=info), messages


def passive_gain_message(modes, losses_db_per_cm, leak_index) -> str | None:
    """Text on modes of a passive cross-section that gain power (losses below -NEGATIVE_LOSS_DB_PER_CM), None without
    one: the discretised absorbing layer, not the guide."""
    growing = [number for number, loss in enumerate(losses_db_per_cm, start=1) if loss < -NEGATIVE_LOSS_DB_PER_CM]
    if not growing:
        return None
    worst = min(range(len(modes)), key=lambda index: losses_db_per_cm[index])
    return (f'mode(s) {_numbers_text(growing)} show a negative loss (down to {losses_db_per_cm[worst]:.2g} dB/cm) '
            f'although no material amplifies: {modes[worst].pml_fraction:.2g} of the energy of mode {worst + 1} lies in '
            'the absorbing layer, whose cells are too coarse for it. Take the size of this number as the error of the '
            'loss; a larger window or more layer cells reduce it')
