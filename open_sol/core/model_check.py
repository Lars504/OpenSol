"""Refusals of models that could still be computed, and their override. solver_defaults.model_check (a level of
MODEL_CHECKS) decides: 'error' raises, 'warning' runs the model and reports what may be wrong with its result.

Rules:
- Every such refusal goes through ModelCheck.refuse (numerics, builds) or model.schema.refusal_issue (validation), so
  its text names the override and an overridden one is never silent. Nothing to continue with (arrays of the wrong
  shape, no solve yet, non-finite constants) stays a plain exception.
- A model whose result is only approximate, however strict the level, goes through ModelCheck.warn (validation: a
  'warning' Issue): it never raises, and the text says what is approximated and what that does to the result.
- The consequence says what the overridden run computes instead and what is unreliable in it.
- A function without a build or domain (circuit, materials formulas) takes model_check=SCRIPT_STRICT, whose refusals
  name the argument instead of the solver setting.
- A step that may be taken back reports nothing before it is accepted: hold() keeps the reports, discard() forgets those
  of a step taken back (told anew when they come again), release() makes the others.
- The builder hangs one ModelCheck per build on every mesh's domain (domain.model_check): each text once per build, in
  the build / run log and summary()['warnings']. model_check_of(domain) is STRICT without a build; a script sets
  domain.model_check = ModelCheck('warning') (reported as RuntimeWarning)."""
import warnings

ERROR, WARNING = 'error', 'warning'
MODEL_CHECKS = (ERROR, WARNING)
OVERRIDE_TEXT = ("To run it anyway with a warning set solver_defaults.model_check to 'warning' (GUI: Solvers, "
                 "'Override model checks')")
SCRIPT_OVERRIDE_TEXT = "To run it anyway with a warning pass model_check=ModelCheck('warning') (core.model_check)"


def refusal_text(level, message, consequence, override=OVERRIDE_TEXT) -> str:
    """Text of a refusal at a level: the message and how to override it, or the message and the consequence of having
    overridden it."""
    message = message.rstrip('. ')
    return (f'{message}. {override}' if level == ERROR
            else f"{message}. Running anyway (model_check 'warning'): {consequence}")


def _warn(text) -> None:
    warnings.warn(text, RuntimeWarning, stacklevel=4)


class ModelCheck:
    """The override policy of one build: level of MODEL_CHECKS and where overridden refusals are reported (report(text);
    default a RuntimeWarning); remember False: every report is made (a ModelCheck shared by builds: STRICT); override:
    how the text of a refusal says to override it."""

    def __init__(self, level=ERROR, report=_warn, remember=True, override=OVERRIDE_TEXT):
        if level not in MODEL_CHECKS:
            raise ValueError(f"model_check must be one of {', '.join(MODEL_CHECKS)}, got {level!r}")
        self.level = level
        self._report = report
        self._remember = remember
        self._override = override
        self._reported = set()
        self._held = None   # [(text, key)] while hold() is on

    def hold(self) -> None:
        self._held = []

    def discard(self) -> None:
        self._reported.difference_update(key for _, key in self._held)
        self._held.clear()

    def release(self) -> None:
        held, self._held = self._held, None
        for text, _ in held:
            self._report(text)

    def refuse(self, message, consequence, key=None) -> None:
        """Raise ValueError (level 'error'), or report message and consequence once per key (default: the text; give
        one when the text holds values that change during a run) and return, so the caller computes what consequence
        says."""
        text = refusal_text(self.level, message, consequence, self._override)
        if self.level == ERROR:
            raise ValueError(text)
        self._report_once(text, key)

    def warn(self, message, consequence='', key=None) -> None:
        """Report message (and consequence: what it does to the result) once per key (default: the text) at every level;
        never raises."""
        text = f"{message.rstrip('. ')}: {consequence}" if consequence else message
        self._report_once(text, key)

    def _report_once(self, text, key) -> None:
        key = text if key is None else key
        if key in self._reported:
            return
        if self._remember:
            self._reported.add(key)
        if self._held is None:
            self._report(text)
        else:
            self._held.append((text, key))


STRICT = ModelCheck(remember=False)
SCRIPT_STRICT = ModelCheck(remember=False, override=SCRIPT_OVERRIDE_TEXT)


def reported_elsewhere() -> ModelCheck:
    """An overriding ModelCheck without a report, for a second evaluation of a model whose refusal another check raises
    or reports (estimates, the build after its validation)."""
    return ModelCheck(WARNING, report=lambda text: None)


def model_check_of(domain) -> ModelCheck:
    """The ModelCheck the builder (or a script) hung on a domain, STRICT without one."""
    check = getattr(domain, 'model_check', None)
    return STRICT if check is None else check
