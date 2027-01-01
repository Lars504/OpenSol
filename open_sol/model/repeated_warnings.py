"""The warnings that the later runs of a study (sweep values, builds) repeat with other numbers, such as the wavelength
of the value: kept back and told at the end as one line that names the range of each number."""
import re
from dataclasses import dataclass, field

_NUMBER = re.compile(r'(?<![\w.])[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?(?!\w)')   # a number that stands alone in a text


@dataclass
class _Family:
    """The warnings equal but for their numbers."""
    first_run: int
    told: list = field(default_factory=list)     # lines of the first run: in the log
    numbers: list = field(default_factory=list)  # number texts of every line
    runs: set = field(default_factory=set)


class RepeatedWarnings:
    """Judges every warning of one study in the order they come; next_run() between two values or builds."""

    def __init__(self):
        self._run = 0
        self._families = {}   # text with its numbers blanked -> _Family

    def next_run(self) -> None:
        self._run += 1

    def holds_back(self, message) -> bool:
        """True for a line that an earlier run said with other numbers (the first run's lines all go to the log)."""
        numbers = _NUMBER.findall(message)
        family = self._families.setdefault(_NUMBER.sub('#', message), _Family(self._run))
        if family.first_run == self._run:
            family.told.append(message)
        elif message in family.told:
            return False
        family.numbers.append(numbers)
        family.runs.add(self._run)
        return family.first_run != self._run

    def merged(self) -> list:
        """[(one line for all, the told lines it replaces)] of the families with lines held back; forgets them."""
        lines = []
        for family in self._families.values():
            if len(family.runs) > 1:
                ranges = iter([_range_text(texts) for texts in zip(*family.numbers)])
                text = _NUMBER.sub(lambda _match: next(ranges), family.told[0])
                lines.append((f'{text} (said {len(family.runs)} times in the study)', tuple(family.told)))
        self._families.clear()
        return lines


def _range_text(texts) -> str:
    """'1.5 .. 1.6' of number texts, the text itself when all are equal."""
    low, high = min(texts, key=float), max(texts, key=float)
    return low if float(low) == float(high) else f'{low} .. {high}'
