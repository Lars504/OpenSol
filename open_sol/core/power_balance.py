"""Power balance of the driven solves of a frequency-domain solver: work in = power out + losses, the worst solve kept
for the run summary (conservation check driven_power_balance)."""
# Time averages of exp(+j omega t) phasors. A solver adds one balance per driven solve from products it has at hand (no
# extra solve): fem.harmonic power_products gives the terms of a complex symmetric operator, whose losses come from its
# imaginary parts alone, so nothing cancels. The scale is the gross power: the magnitudes of the terms, or the larger
# apparent power of the loads (sum |force x velocity| over the dofs), which keeps the check quiet far from resonance,
# where hardly any power flows and only the reactive part is large. What is left is the error of the linear solver
# projected on the solution; it grows with the quality factor, and so does the error of the response itself there.
import math

DRIVEN_POWER_CHECK = 'driven_power_balance'   # model.conservation.CHECKS name
NO_FIELD_REASON = 'no frequency of the sweep kept its whole field (sweep fields setting), which the balance reads'
DRAWN_PART = 'drawn part (without mirror images); a plane model: per metre of depth'   # a note


class DrivenPowerBalance:
    """The worst power balance of the driven solves of one solver. note: what the powers count (unit, drawn part)."""

    def __init__(self, note=DRAWN_PART):
        self.note = note
        self.clear()

    def clear(self) -> None:
        """Forget the solves and what was skipped."""
        self._worst, self._solutions, self._skipped = None, 0, None

    def skip(self, reason) -> None:
        """A driven solve that cannot be judged, and why (told when none is judged)."""
        self._skipped = str(reason)

    def add(self, frequency, power_in, power_out, apparent=0.0) -> None:
        """One solve at frequency [Hz]: {name: power} into the model and out of it (losses, outgoing waves), apparent
        power of the loads; kept when its residual is the largest so far (not finite: the worst)."""
        powers = [float(value) for value in (*power_in.values(), *power_out.values())]
        gross = max(sum(abs(value) for value in powers), 2.0 * float(apparent))
        difference = sum(map(float, power_in.values())) - sum(map(float, power_out.values()))
        residual = abs(difference) / gross if gross > 0.0 else 0.0 if gross == 0.0 else math.nan
        self._solutions += 1
        if self._worst is None or not residual <= self._worst['residual']:
            terms = {f'{name}_power': float(value) for name, value in (*power_in.items(), *power_out.items())}
            self._worst = {'residual': residual,
                           'terms': {**terms, 'gross_power': gross, 'frequency': float(frequency)}}

    def records(self) -> list:
        """ConservationSolver records: the worst balance, the reason none was judged, or [] without a driven solve."""
        if self._worst is not None:
            return [{'check': DRIVEN_POWER_CHECK, 'residual': self._worst['residual'], 'note': self.note,
                     'terms': {**self._worst['terms'], 'solutions': self._solutions}}]
        return [] if self._skipped is None else [{'check': DRIVEN_POWER_CHECK, 'skipped': self._skipped}]


class DrivenPowerRecords:
    """Mixin of a frequency_response solver: conservation_records (solver_hooks.ConservationSolver) of _power_balance,
    which reset_frequency_response makes anew."""

    _power_balance = None

    def conservation_records(self) -> list:
        """The power balance of the worst driven frequency; [] before one."""
        return [] if self._power_balance is None else self._power_balance.records()
