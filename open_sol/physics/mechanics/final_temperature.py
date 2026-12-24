"""Last solve of a quasi-static time run of beam, frame, plate, shell and the nonlinear solids on the final temperature
of the heat physics (nonlinear solids: also the final swelling of the moisture physics) that feeds them (called by
coupling.StrainTerm)."""


class FinalTemperature:
    """Mixin of BeamPhysics, FramePhysics, MindlinPlatePhysics, ShellPhysics and NonlinearSolidPhysics. Its solver has
    stepping, dynamic, time, _solved, _record_probes(t, replace_same_time) and either temperature and _static_solve(t)
    or its own _temperature_changed and _solve_last_step."""

    def solve_final_temperature(self) -> None:
        """quasi_static: solve the last step again when the temperature has changed since (a step takes the temperature
        at its start) and replace its samples. Nothing in the steps with inertia: a static solve would drop their
        motion. A solve that fails raises, as in a step."""
        if not (self.stepping and self._solved and self._temperature_changed()) or self.dynamic:
            return
        self._solve_last_step()
        self._record_probes(self.time, True)

    def _temperature_changed(self) -> bool:
        """A temperature was injected since the last solve."""
        return self.temperature.changed

    def _solve_last_step(self) -> None:
        self._static_solve(self.time)
