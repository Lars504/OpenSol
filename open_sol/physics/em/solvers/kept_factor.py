"""KeptFactor (a direct factor no longer solved with, kept only so the next factorisation of the same pattern
refactorises it in place: its cuDSS plan / host direct analysis) and is_cudss, shared by the FDFD physics."""


def is_cudss(factorization) -> bool:
    """Whether a factor is a cudss_factor.CudssFactorization (both precisions: back_end 'cudss')."""
    return getattr(factorization, 'back_end', None) == 'cudss'


class KeptFactor:
    """At most one kept factor. Its memory lies outside the cupy pool / numpy (root "GPU memory and session
    lifetime"), so it is either handed on by take_previous (as `previous=` of the next factorisation) or released,
    never dropped: keep releases an older kept factor first."""
    __slots__ = ('factor',)

    def __init__(self):
        self.factor = None

    def keep(self, factorization) -> None:
        """Keep factorization (None: nothing); a different factor kept before is released first."""
        if factorization is None or factorization is self.factor:
            return
        self.release()
        self.factor = factorization

    def take_previous(self):
        """The kept factor (None without one), no longer held here: the caller refactorises it or releases it."""
        factor, self.factor = self.factor, None
        return factor

    def release(self) -> None:
        """Release the kept factor (nothing without one)."""
        factor, self.factor = self.factor, None
        if factor is not None:
            factor.release()
