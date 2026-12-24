"""Prescribed support displacements (settlements) of beams and frames (beam.py, frame.py): the displacement vector the
held dofs take at a time. Static states only: K_ff u_f = f_f - K_fh u_h; the loads of a settled support are the
reactions."""
import numpy as np


def settled_displacement(label, n_dofs, holds, t) -> np.ndarray | None:
    """(n_dofs,) prescribed values of the held dofs at time t, 0 on the free ones; None when no support prescribes any
    (every value None). holds: (support name, dofs (k,), value(t) or None for zero) items. ValueError for a non-finite
    value and for two supports that hold a dof at different values."""
    holds = list(holds)
    if all(value is None for _, _, value in holds):
        return None
    displacement, owner = np.full(n_dofs, np.nan), {}
    for name, dofs, value in holds:
        amount = 0.0 if value is None else float(value(t))
        if not np.isfinite(amount):
            raise ValueError(f"{label}: support '{name}' prescribes {amount!r} at t = {t:g} s")
        for dof in np.asarray(dofs).tolist():
            if owner.setdefault(dof, name) != name and displacement[dof] != amount:
                raise ValueError(f"{label}: supports '{owner[dof]}' and '{name}' hold the same displacement at "
                                 f'different values ({displacement[dof]:g} and {amount:g}): merge them')
            displacement[dof] = amount
    return np.nan_to_num(displacement, nan=0.0)


def static_only(label, name, values, dynamic) -> None:
    """ValueError for a support with prescribed values in a dynamic run."""
    if dynamic and any(value is not None for value in values):
        raise ValueError(f"{label}: support '{name}' prescribes a displacement: a moving support in the newmark / "
                         'generalized_alpha steps is not built (use quasi_static)')
