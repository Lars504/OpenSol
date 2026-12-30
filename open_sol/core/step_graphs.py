"""StepGraphCache: the CUDA graph cache of the launch-bound steppers (fixed-argument launch blocks replayed as graphs
after one eager run per key; a failed capture warns and stays eager)."""
import warnings

import numpy as np

from . import run_times


class StepGraphCache:
    """key -> [CUDA graph or None after its eager run, kept inputs] of one engine (gpu only; numpy xp: always eager).
    The engine builds the keys: the ids of every replaceable array a block reads (`kept` holds them alive with the
    entry, so an id is never reused while its graph lives) and every scalar not fixed for the engine's life; all other
    arrays are rewritten in place, never reassigned (root "Performance"). A block launches fixed arguments only: no
    host sync, no allocation, no per-step scalar, no span of the run times but step_part. At max_entries the whole
    cache is dropped (stale keys belong to replaced tables)."""

    __slots__ = ('xp', 'max_entries', 'label', 'what', 'stacklevel', '_enabled', 'n_captured', '_entries')

    def __init__(self, xp, max_entries, label, *, enabled=True, what='the step kernels', stacklevel=5):
        """label / what name the engine and its launches in the capture-failure warning; stacklevel counts from
        `_capture` (5 = the caller of the engine method that calls `run`)."""
        if max_entries < 1:
            raise ValueError(f'StepGraphCache: max_entries must be >= 1, got {max_entries}')
        self.xp = xp
        self.max_entries = int(max_entries)
        self.label = label
        self.what = what
        self.stacklevel = stacklevel
        self._enabled = bool(enabled) and xp is not np   # False for good after a failed capture
        self.n_captured = 0                              # graph captures made
        self._entries = {}

    @property
    def enabled(self) -> bool:
        """Whether blocks replay as graphs; not at level 'split' of the run times (every kernel launched alone)."""
        return self._enabled and run_times.level() != 'split'

    def run(self, key, kept, block) -> None:
        """Run block(): eagerly when disabled, at the first use of key (compiles / loads the kernels outside a
        capture) and when capture failed, else replayed from its CUDA graph (captured at the second use)."""
        if not self.enabled:
            block()
            return
        entry = self._entries.get(key)
        if entry is None:
            if len(self._entries) >= self.max_entries:
                self._entries.clear()
            self._entries[key] = [None, kept]
            block()
            return
        if entry[0] is None:
            entry[0] = self._capture(block)
            if entry[0] is None:
                block()
                return
        entry[0].launch(self.xp.cuda.get_current_stream())

    def drop_kept(self, predicate) -> None:
        """Drop the entries whose kept inputs satisfy predicate(kept), e.g. those holding an array about to be freed
        (its graph would replay on the freed pointer)."""
        for key in [key for key, entry in self._entries.items() if predicate(entry[1])]:
            del self._entries[key]

    def _capture(self, block):
        """CUDA graph of block() (None, with a warning naming the first error and eager launches from now on, when
        capture fails; a deterministic bug in block then raises from the eager run right after)."""
        stream = self.xp.cuda.Stream(non_blocking=True)
        error = None
        graph = None
        with stream:
            try:
                stream.begin_capture()
            except Exception as begin_error:
                error = begin_error
            if error is None:
                try:
                    block()
                except Exception as block_error:   # the cause: end_capture's own failure would hide it
                    error = block_error
                try:
                    graph = stream.end_capture()
                except Exception as end_error:
                    error = error if error is not None else end_error
        if error is not None:   # capture unsupported here: the same kernels launched one by one
            self._enabled = False
            self._entries.clear()
            warnings.warn(f'{self.label}: CUDA graph capture of {self.what} failed ({type(error).__name__}: {error}); '
                          'launching them one by one from now on', RuntimeWarning, stacklevel=self.stacklevel)
            return None
        self.n_captured += 1
        run_times.count_graph_capture()
        return graph
