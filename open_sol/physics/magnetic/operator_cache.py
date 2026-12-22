"""Keyed step-operator cache of the magnetic transient solvers (magnetic_fields_transient on triangles,
magnetic_fields_transient_3d on tetrahedra): the c0 / dt key (scale_key, rounded so a landing dt a few ulps off its
ladder rung reuses the operator) and OperatorCache, a small LRU of (key -> entry with a .factor) that drops the factors
it evicts; the external circuit's port responses are keyed alike (core.circuit FieldCircuit.operator_changed(key)).
Numpy-free, no cupy."""
from collections import OrderedDict

from ...core.circuit import RESPONSE_CACHE_SIZE

# c0 / dt operator keys carry SCALE_KEY_DIGITS significant digits: a landing dt (end - start) differs from its
# ladder rung by ulps, which must not refactorise
SCALE_KEY_DIGITS = 13
OPERATOR_CACHE_SIZE = RESPONSE_CACHE_SIZE   # c0 / dt operators (matrix + factor) a linear model beside a circuit
                                           # keeps on a host back end (LRU, as the circuit's port responses)


def scale_key(scale) -> float:
    """c0 / dt rounded to SCALE_KEY_DIGITS significant digits: the operator / port-response cache key."""
    return float(f'{float(scale):.{SCALE_KEY_DIGITS - 1}e}')


class OperatorCache:
    """LRU of at most `size` step operators: key -> entry (any object with a `factor` that has drop()). get() moves a
    hit to the newest end; put() evicts (and drops the factor of) the oldest beyond `size`; clear(keep) drops every factor
    but `keep` (the solver's current one, which refactorises at its next solve on a new revision). make_room(recurring):
    keys of a cycle that fills the cache (one per rotor position) are not evicted for one that comes up once."""

    def __init__(self, size=OPERATOR_CACHE_SIZE):
        if int(size) < 1:
            raise ValueError(f'OperatorCache needs size >= 1, got {size}')
        self.size = int(size)
        self._entries = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key):
        """The entry of `key` (now the newest), None when not kept."""
        entry = self._entries.get(key)
        if entry is not None:
            self._entries.move_to_end(key)
        return entry

    def make_room(self, recurring=None) -> None:
        """Evict the oldest entries (their factors dropped) until one more fits; recurring(key) -> bool: the oldest
        entry without it goes first (LRU alone would drop the next key of a cycle for every key outside it)."""
        while len(self._entries) >= self.size:
            key = next(iter(self._entries))
            if recurring is not None:
                key = next((kept for kept in self._entries if not recurring(kept)), key)
            self._entries.pop(key).factor.drop()

    def put(self, key, entry) -> None:
        """Keep `entry` under `key` as the newest (make_room first)."""
        if key in self._entries:
            raise ValueError(f'OperatorCache: key {key!r} is kept already')
        self.make_room()
        self._entries[key] = entry

    def clear(self, keep=None) -> None:
        """Forget every entry, dropping their factors but `keep`."""
        for entry in self._entries.values():
            if entry.factor is not keep:
                entry.factor.drop()
        self._entries.clear()
