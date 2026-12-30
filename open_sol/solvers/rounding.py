"""What the rounding of a host SuperLU with its default pivoting does to a resonance, and when a run says so.

An operator K - lambda M (lambda ~ omega^2) factorised in double precision is that of a slightly different matrix: its
eigenvalues are off by EIGENVALUE_ERROR relative. Two results feel that Q times as much:
- Q itself: Im lambda = lambda / Q, so the relative error of the decay is Q x EIGENVALUE_ERROR (not so the frequency);
- a driven amplitude: a real frequency is never closer to the complex resonance than lambda / Q, and an amplitude ~ 1 /
  distance is off by EIGENVALUE_ERROR / distance, at most Q x EIGENVALUE_ERROR.
So one limit serves both: HIGH_Q is where that reaches ERROR_LIMIT.
Measured on a disk (P2 triangles with an absorbing layer, 3250 unknowns, complex): a mode search finds the eigenvalue to
2e-14 - 4e-14 with threshold 0.1 and 0.01 alike; a driven solve at the relative distance 1e-6 is off by 4e-8 (0.1:
2.9e-9), at 1e-10 by 6.3e-5 (1.0e-5), all of it along the mode. EIGENVALUE_ERROR grows with |A| / lambda, so it is a
lower estimate: a clamped 10:1 block of 21360 unknowns driven at its lowest bending resonance (no row swaps, so the same
factor at 0.1) is off by 3.7e-5 at Q = 1e5, 1.5e-3 at 1e7 and 0.27 at 1e10, where the residual below is the one to tell.

The first solve of a factor shows the closeness of a driven run itself, no Q needed: ||b - A x|| / ||b|| = backward
error x ||A|| ||x|| / ||b||, 10 to 100 times the true error at a resonance (more off it). Ten matrices of ten kinds:
1.5e-15 - 6.4e-11, the disk at 1e-10 from its resonance 6.6e-4; the block 4e-4 at Q = 1e5, 2e-6 beside its resonance.
Only for driven solves at one frequency: a mode search is meant to sit close."""
import math

EIGENVALUE_ERROR = 4e-14   # relative, of lambda ~ omega^2 (module header)
ERROR_LIMIT = 1e-4         # relative error of a Q or an amplitude worth a warning
HIGH_Q = ERROR_LIMIT / EIGENVALUE_ERROR   # 2.5e9


def default_superlu(runtime) -> bool:
    """Whether a solver runtime factorised by host SuperLU with the pivoting nobody chose."""
    return getattr(runtime, 'pivoting', '') == 'auto' and runtime.n_superlu_factors > 0


def high_quality(qualities) -> float:
    """The largest finite Q above HIGH_Q, else 0 (an infinite one is no computed decay; None or NaN: no Q, a failed
    fit)."""
    return max((float(q) for q in qualities if q is not None and HIGH_Q < q < math.inf), default=0.0)


def quality_text(quality, role, runtime) -> str:
    """Warning of a Q above HIGH_Q computed by the solver `runtime` of `role`."""
    return (f'Q = {quality:.3g} was computed by SuperLU with its default (fast) pivoting: rounding makes this Q, and '
            f'an amplitude driven on the resonance, uncertain by about {quality * EIGENVALUE_ERROR:.1g} (relative) or '
            f'more. {_remedy(role, runtime)}')


def closeness_text(runtime, quality=0.0) -> str:
    """Warning of driven solves whose residual (runtime.superlu_residual) shows a resonance close by; quality: the
    fitted Q when there is a high one."""
    fitted = f' (Q = {quality:.3g})' if quality else ''
    return (f'a driven solve lies very close to a resonance{fitted}: rounding in SuperLU, used with its default (fast) '
            'pivoting, makes the amplitude uncertain by up to about '
            f'{min(runtime.superlu_residual, 1.0):.1g} (relative), often 10 times less. {_remedy("linear", runtime)}')


def _remedy(role, runtime) -> str:
    if runtime.superlu_rows_swapped:
        return (f"Set 'pivoting' of the {role} solver to 'careful' (0.1) or 'strict' (1), or take another direct "
                'solver, and compare.')
    return ("SuperLU swapped no rows, so pivoting 'careful' (0.1) gives the same factor: this is double precision on "
            f"this mesh. 'strict' (1) or another direct solver as the {role} solver shows the size of the error; a "
            'coarser mesh has less.')
