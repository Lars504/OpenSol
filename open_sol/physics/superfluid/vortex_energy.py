"""Steps back to the energy: what keeps vortices that move for long on the lines the energy of their flow allows, on flat
films and on the faces of solids. Host numpy."""
# Without friction the energy H of vortices over a film at rest stays the same, with it H falls by what friction takes. A
# velocity read from a mesh is off by a small share e of itself, across the way too, and in part always to the same side:
# the error adds up and moves a vortex like a friction coefficient of about e would (e = 1e-4 on faces of solids, 1e-5 on
# flat films, while friction at low temperatures is 1e-6). The energy read from the mesh is off by an amount that depends
# on the place alone, about 1 nm of way or less, and does not add up. So from time to time the free vortices take the smallest
# step along the gradient of H,
#   d x_i = -(H + losses - release_work - their value before) G_i / sum |G|^2,   G_i = grad_i H = kappa n_i D_i N x c_i,
# with the c_i (sites included) that the solve before gave: one more solve.
# One energy decides the way of one vortex. Of several it leaves how they share it: there the errors of the velocity go on.
#
# Booked: mesh_work = what these steps changed in H [J], mesh_work_sum: the sum of the absolute values, mesh_work_largest:
# the largest one, turnover = int sum kappa |n_i| D_i c_i^2 dt [J], what friction would take at a = 1. mesh_work_sum /
# turnover is about the share e of the velocity that the mesh gets wrong across the way.
import math

import numpy as np

from .vortex_pinning import FREE

LARGEST = 0.01                 # x the way to the next vortex or edge: a longer step is not taken
DOUBTFUL = 0.1                 # x what friction took: mesh errors above it bring a warning


def steps_back(gradient, missing, room) -> tuple:
    """(steps [m] like gradient [N], (n,) complex or (n, 2), that change the energy by -missing [J], the longest one / room
    (n,) [m]); (None, inf) where no vortex can change it."""
    size = float((np.abs(gradient) ** 2).sum())
    if not size > 0.0 or not math.isfinite(missing):
        return None, math.inf
    steps = -missing / size * gradient
    return steps, float((np.abs(steps).reshape(len(room), -1).max(axis=1) / room).max())


def book(ledger, change) -> None:
    """A step that changed the energy by `change` [J]."""
    ledger['mesh_work'] += change
    ledger['mesh_work_sum'] += abs(change)
    ledger['mesh_work_largest'] = max(ledger['mesh_work_largest'], abs(change))


def mesh_share(ledger, energy) -> float:
    """What the mesh got wrong across the ways / the energy that the ways turned over and hold; does not grow with time."""
    scale = abs(energy) + ledger['turnover']
    return ledger['mesh_work_sum'] / scale if scale else 0.0


def friction_doubts(history, ledger, friction) -> list:
    """Warning where the errors of the mesh are not small against what friction took; history: with balance(), held (t, n) and
    positions (t, n, ..) of all vortices, ledger: its last one."""
    there = np.isfinite(np.asarray(history.positions)[:, :, 0])
    alone = (there & (np.asarray(history.held) == FREE)).sum(axis=1).max(initial=0) < 2
    left = float(np.ptp(history.balance()))                                  # not taken back; NaN: vortices went, not booked
    took = ledger['friction_loss']
    wrong = (left if math.isfinite(left) else 0.0) + ledger['mesh_work_largest' if alone else 'mesh_work_sum']
    if not (friction > 0.0 and took > 0.0 and wrong > DOUBTFUL * took):
        return []
    much = f'{100.0 * wrong / took:.2g} % of what' if wrong < took else f'{wrong / took:.2g} times what'
    what = (f'the energy that decides how far a vortex drifts across the flow is known only to about {much} friction took'
            if alone else f'the film mesh moved the vortices across the flow by up to {much} friction did (series mesh_work_sum: '
            'taken back for all of them together, not for each)')
    return [f'{what}: that part of their ways is uncertain by about as much. Refine the film mesh, or take a larger friction '
            'and a time shorter by the same factor: while friction is small, the drift depends on friction x time only']
