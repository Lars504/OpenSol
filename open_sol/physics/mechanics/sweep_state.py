"""What a FEM solid keeps between the runs of a reused sweep build (model.sweep_reuse): a new Bloch wave vector on the
kept assembly (set_bloch_k) and, for the linear solids, the static state while none of its inputs changes. Mixin of
FEMSolidCommon."""
# The static state of a periodic cell is relaxed at phase 1 (bloch3d header), so it does not depend on bloch_k: a band
# sweep solves it once. Every load, hold, input and material setter marks it stale (_loads_dirty, _drop_prestress);
# a coupled input or traction that a rerun hands over unchanged (kept_input) marks nothing.
import math

import numpy as np

from ...core.backend import to_host


class SweptSolid:
    """The hooks of a reused sweep build; the solver gives periodic, bloch_k, system, prestressed and the flags of its
    shown solution, and re-phases its cell in _set_cell_phases."""

    bloch_follows = False    # bloch_k follow a sweep (set by the create): what is equal at every k is kept (_per_sweep)
    _reruns_kept = False     # inside a rerun that may keep the static state (reset_static)
    _static_shown = None     # what solve_static_state left shown: (unknown, {attribute: value})
    _static_attributes = ()  # attributes of the shown static solution beside system.unknown
    effective_cell = None

    # ---- the Bloch wave vector ----
    def set_bloch_k(self, bloch_k) -> None:
        """New Bloch wave vector [rad/m] (one entry per axis of `periodic`) for the next modal or driven solves: the
        phases of the kept periodic pairs, the count of free rigid motions and (piezoelectric) the ground rule; the
        stiffness and the static state (phase 1) stay. ValueError for a k that is not finite and, as an assembly, for a
        cell left free to move or without a ground at this k."""
        values = tuple(float(value) for value in bloch_k)
        if len(values) != len(self.periodic) or not all(math.isfinite(value) for value in values):
            raise ValueError(f'{self._label()}: set_bloch_k needs {len(self.periodic)} finite wavenumbers [rad/m], got '
                             f'{bloch_k!r}')
        if values == self.bloch_k:
            return
        self.bloch_k = values
        self.eigen_solve = None   # modes of the previous k
        if any(self.periodic):
            self._set_cell_phases()

    def _set_cell_phases(self) -> None:
        """Hook: bloch_k into the system's periodic cell."""
        raise NotImplementedError

    def _per_sweep(self, key, compute):
        """compute(), kept until a material, an input or the assembly changes when bloch_k follows a sweep: a matrix
        that is the same at every k."""
        return self._host_input(key, compute) if self.bloch_follows else compute()

    # ---- the static state ----
    def _keeps_static(self) -> bool:
        """Whether a rerun may keep the static solve: the linear solid, all of whose inputs mark it stale."""
        return not (self.geometric_nonlinearity or self.dynamic or self.electrostatic_bias is not None
                    or self.process_steps is not None or self.effective_cell is not None
                    or self.transient_coupling is not None)

    def _shows_static(self) -> bool:
        return not any(getattr(self, flag) for flag in self._dynamic_shown_flags)

    def reset_static(self) -> None:
        """Part of reset_records: the next run keeps the static state of an unchanged linear solid, else solves it
        afresh."""
        self._reruns_kept = self._keeps_static()
        if self._reruns_kept and self.prestressed and self._prestress is not None:
            return   # solve_static_state shows it again
        if self.prestressed:
            self._drop_prestress()
        if not (self._reruns_kept and self._shows_static()):
            self._loads_dirty = True

    def _keep_static(self, with_loads) -> None:
        """End of solve_static_state: what it left shown (with_loads: the static solve)."""
        self._static_shown = None
        if with_loads and self._keeps_static():
            self._static_shown = (self.system.unknown.copy(),
                                  {name: getattr(self, name) for name in self._static_attributes})

    def _kept_static(self, with_loads):
        """A log text for solve_static_state(with_loads) when the state of the last run still holds, shown again; else
        None."""
        kept = self._prestress
        if (not (self._reruns_kept and self.prestressed) or kept is None or kept[0] != bool(with_loads)
                or self.system.operator_dirty or (with_loads and (self._loads_dirty or self._static_shown is None))):
            return None
        if with_loads:
            unknown, attributes = self._static_shown
            self.system.unknown = unknown.copy()
            self._show_static()
            for name, value in attributes.items():
                setattr(self, name, value)
        return 'the static state of the previous sweep value stays (none of its inputs changed)'

    def kept_input(self, current, new) -> bool:
        """Whether a rerun hands over the values an input holds already (nothing to mark stale)."""
        return self._reruns_kept and np.array_equal(to_host(current), to_host(new))
