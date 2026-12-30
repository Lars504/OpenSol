"""How long and how often each vortex of a planar film is inside drawn areas (vortex_motion.areas). Host numpy."""
# Between the ends of a step of the mover the way is the cubic with the velocities of both ends, the error of which is
# that of the step (fourth order). It is looked at in POINTS places or, where that is wider than the narrowest side of the
# area / FINE, in more; a change between two of them is halved until its time is known to EXACT of the step. A visit
# shorter than that spacing is not seen: a corner cut by less than about 1 / FINE of the side.
# Where a vortex jumps (into the centre of a pin that catches it), it crosses at that instant.
import copy

import numpy as np

POINTS, FINE, MOST = 5, 40.0, 4000
EXACT = 40                     # halvings
COLUMNS = ('area', 'vortex', 'time_inside', 'entries', 'exits', 'first_inside', 'inside_at_the_end')


class AreaClock:
    """areas: [(name, f(x, y) -> bool array, bounding box (x0, y0, x1, y1))]."""

    def __init__(self, areas):
        self.areas = areas
        self.reset()

    def reset(self) -> None:
        self._books = {}                       # (area index, number of a vortex): _Book

    def state(self) -> dict:
        return copy.deepcopy(self._books)

    def restore(self, state) -> None:
        self._books = copy.deepcopy(state)

    def begin(self, vortices, time) -> None:
        """Vortices that no step has moved yet."""
        for index, (_, inside, _) in enumerate(self.areas):
            for number, there in zip(vortices.numbers.tolist(), inside(*vortices.positions.T).tolist()):
                self._books.setdefault((index, number), _Book(there, time))

    def step(self, numbers, start, end, before, after, first, last) -> None:
        """A step of vortices (n,) from places before to after (n, 2) [m] with the velocities first and last there."""
        span = end - start
        length = np.maximum(np.linalg.norm(after - before, axis=1),
                            0.5 * span * (np.linalg.norm(first, axis=1) + np.linalg.norm(last, axis=1)))

        def places(rows, share):
            t = np.asarray(share)[..., None]
            return (before[rows] * (1.0 + 2.0 * t) * (1.0 - t) ** 2 + after[rows] * t ** 2 * (3.0 - 2.0 * t)
                    + span * t * (1.0 - t) * (first[rows] * (1.0 - t) - last[rows] * t))
        for index, (_, inside, box) in enumerate(self.areas):
            books = [self._books.setdefault((index, number), _Book(None, start)) for number in numbers.tolist()]
            low, high = np.array(box[:2]), np.array(box[2:])
            reached = ((before + length[:, None] >= low) & (before - length[:, None] <= high)).all(axis=1)
            for row, book in enumerate(books):
                book.last = end
                if not reached[row]:                           # the whole way is outside
                    book.cross(False, start)
                    continue
                count = int(np.clip(np.ceil(length[row] * FINE / (high - low).min()), POINTS - 1, MOST)) + 1
                shares = np.linspace(0.0, 1.0, count)
                found = inside(*places(row, shares).T)
                book.cross(bool(found[0]), start)
                for k in np.flatnonzero(found[1:] != found[:-1]):
                    book.cross(bool(found[k + 1]), start + span * self._crossing(
                        lambda share: inside(*places(row, np.array([share])).T)[0], shares[k], shares[k + 1], found[k]))

    @staticmethod
    def _crossing(inside, low, high, was) -> float:
        for _ in range(EXACT):
            middle = 0.5 * (low + high)
            if not low < middle < high:
                break
            low, high = (middle, high) if inside(middle) == was else (low, middle)
        return 0.5 * (low + high)

    def rows(self, present, time) -> list:
        """[COLUMNS] per area and vortex that ever was, at a time [s]; present: numbers of the vortices still there."""
        found = []
        for (index, number), book in sorted(self._books.items(), key=lambda entry: entry[0]):
            there = number in present
            since = (time if there else book.last) - book.since if book.inside else 0.0
            found.append([self.areas[index][0], number, book.total + since, book.entries, book.exits, book.first,
                          bool(book.inside and there)])
        return found


class _Book:
    """One vortex and one area. inside: None before anybody looked; since [s]: of the visit now; last [s]: seen."""

    def __init__(self, inside, time):
        self.inside, self.since, self.last = inside, time, time
        self.total, self.entries, self.exits, self.first = 0.0, 0, 0, time if inside else None

    def cross(self, inside, time) -> None:
        if inside == self.inside:
            return
        if inside:
            self.since, self.first = time, time if self.first is None else self.first
            self.entries += self.inside is not None
        elif self.inside:
            self.exits += 1
            self.total += time - self.since
        self.inside = inside
