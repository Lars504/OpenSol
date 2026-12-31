"""Coupling type solid_heat_inelastic_work: the heat of plastic work, creep and relaxation of the nonlinear solids, an
E13 'sum' contributor into heat volumetric_power; discovered and registered by definitions.register.

Source of a transfer: q = beta (w_now - w_last) / (t_now - t_last) per element, w the inelastic work int sigma :
d eps_in [J per m^3 of the undeformed body, the volume heat integrates over], beta the Taylor-Quinney fraction. The
time between two transfers is the time heat applies q for, so beta x the work of every window reaches heat whole
(MeanInelasticPower keeps the last work and time; the solver is not touched, so several readers do not disturb each
other)."""
import numpy as np

from ..model.schema import TIME_DEPENDENT_STUDY, CouplingType, Issue, Param, effective_coupling_every, valid_every
from ..physics.mechanics.constitutive import LAWS
from ..physics.mechanics.definition_material_laws import used_laws
from .coupling_term import CouplingTerm, _lookup
from .definitions import HEAT_SOURCE_SUM_TEXT, HEAT_TYPE_NAME, one_mesh_issues, writes_heat_source
from .index_terms import after_source_step, physics_and_type

INELASTIC_HEAT_TYPE_NAME = 'solid_heat_inelastic_work'
NONLINEAR_SOLIDS = ('nonlinear_solid', 'nonlinear_solid_3d')   # = physics.mechanics' names (not imported)
_WORK = 'inelastic_work'                      # history array of the laws
_WORK_OUTPUT = 'inelastic_work_density'       # its per-element output
DEFAULT_FRACTION = 0.9


class MeanInelasticPower(CouplingTerm):
    """'sum' contributor of fraction x the mean inelastic power [W/m^3] per element since the previous transfer, from
    the solid's element_history (float64) and time; None (the slot keeps its value) when
    the solid has not advanced since."""

    def __init__(self, coupling_spec, slot, fraction, xp, every, after_source):
        super().__init__(coupling_spec.source, _WORK_OUTPUT, coupling_spec.target, slot, every=every,
                         name=coupling_spec.name, contribution='sum', after_source_step=after_source)
        self.fraction = float(fraction)
        self.xp = xp
        self._work, self._time = 0.0, 0.0   # of the last transfer (the solid starts at t = 0 without inelastic work)
        self._power, self._again = 0.0, False   # what it handed over; put back into the slot after a step taken back

    def step_state(self) -> tuple:
        """For restore_step (coupling.threshold_switch takes a step of the solid back)."""
        return self._work, self._time, self._power

    def restore_step(self, state) -> None:
        self._work, self._time, self._power = state
        self._again = True

    def transfer_value(self, physics_by_name, transform=None):
        solid = _lookup(physics_by_name, self.source, self)
        window = solid.time - self._time
        if window < 0.0:
            raise RuntimeError(f"coupling '{self.name}': the time of '{self.source}' went back from {self._time:g} s "
                               f'to {solid.time:g} s: its inelastic work cannot be followed')
        if window == 0.0:
            again, self._again = self._again, False
            return self.xp.asarray(self._power * np.ones(solid.domain.n_elements)) if again else None
        work = solid.element_history(_WORK_OUTPUT)
        power = self.fraction * (work - self._work) / window
        self._work, self._time, self._power, self._again = work, solid.time, power, False
        return self.xp.asarray(power)


def _create(ctx, coupling_spec, values, every):
    if ctx.study_type != TIME_DEPENDENT_STUDY:
        raise ValueError(f"coupling '{coupling_spec.name}': the heat of inelastic work needs a {TIME_DEPENDENT_STUDY} "
                         'study')
    return MeanInelasticPower(coupling_spec, 'volumetric_power', values['taylor_quinney_fraction'], ctx.xp, every,
                              after_source_step(ctx, coupling_spec, every))


def _validate(vctx, coupling_spec, values):
    """Errors: the shared mesh and geometry rules, a study without time, a second coupling of the same pair (the heat
    would count twice), transfers more frequent than the heat steps; warning: no law with inelastic work."""
    path = ('coupling', coupling_spec.name)
    issues = one_mesh_issues(vctx, coupling_spec, path)
    if issues is None:
        return []
    solid, _ = physics_and_type(vctx, coupling_spec.source)
    heat, _ = physics_and_type(vctx, coupling_spec.target)
    if vctx.study_type != TIME_DEPENDENT_STUDY:
        issues.append(Issue('error', path, f'the heat of inelastic work is a power: it needs a {TIME_DEPENDENT_STUDY} '
                                           'study (a stationary solve gives a work, but not how fast it was done)'))
    twins = [other.name for other in vctx.spec.couplings
             if other.enabled and other.type == coupling_spec.type
             and (other.source, other.target) == (coupling_spec.source, coupling_spec.target)]
    if len(twins) > 1 and twins[0] != coupling_spec.name:
        issues.append(Issue('error', path, f"'{twins[0]}' already heats '{heat.name}' with the inelastic work of "
                                           f"'{solid.name}': the heat would count twice"))
    every = effective_coupling_every(coupling_spec, solid, heat)
    if every is not None and valid_every(heat.every) and every < heat.every:
        issues.append(Issue('error', path, f"every = {every} is below the every = {heat.every} of '{heat.name}': the "
                                           'heat of the transfers between two of its steps would be lost; leave every '
                                           f'empty or set it to {heat.every}'))
    models = dict.fromkeys(model for model, _, _ in used_laws(solid, solid.settings))
    if not any(model not in LAWS or any(name == _WORK for name, _ in LAWS[model].history) for model in models):
        issues.append(Issue('warning', path, f"'{solid.name}' uses {', '.join(models)} only, which does no inelastic "
                                             'work: this coupling adds no heat'))
    return issues


INELASTIC_HEAT_TYPE = CouplingType(
    INELASTIC_HEAT_TYPE_NAME, 'Heat of plastic work (solid mechanics -> heat)', NONLINEAR_SOLIDS, HEAT_TYPE_NAME,
    params=(Param('taylor_quinney_fraction', 'float', DEFAULT_FRACTION, label='Fraction turned into heat', unit='1',
                  min=0.0, max=1.0,
                  help='Taylor-Quinney coefficient beta: heat = beta x the inelastic work int sigma : d eps_in; the '
                       'rest stays in the material (dislocations). About 0.9 is the usual assumption for metals at '
                       'large strain; measured values lie between about 0.2 and 1 and depend on strain and strain '
                       'rate. Use 1 for viscoelastic laws (their inelastic work is the dissipated energy alone) and '
                       'for steady creep.',
                  tip='Share of the plastic work that heats the material; the rest is stored in it as defects. 0.9 is '
                      'the usual choice for metals, 1 for the losses of polymers and for creep.'),),
    summary='Heats a part by its own permanent deformation, for example metal that is formed or crushed quickly, or a '
            'polymer that is deformed again and again.',
    description='Each transfer takes the gain of the inelastic work density (plastic, creep and, for viscoelastic, the '
                'dissipated energy; per volume of the undeformed body, element means) since the previous transfer, '
                'divided by the time between them and times taylor_quinney_fraction, as a heat source: the heat put in '
                'over a run is that fraction of the work, whatever the steps. ' + HEAT_SOURCE_SUM_TEXT + ' With equal '
                'steps heat gets the power of the step before (first order in the step; the work of the last step is '
                'not in the temperature yet); a transient heat physics with every > 1 gets the power of its own step. '
                'With kinematic hardening the work includes the energy its back stress stores and gives back: on '
                'reversed loading the source can be negative for a while. Not included: friction, the heat of cure, the '
                'reversible thermoelastic cooling and the volume change of the body in heat. Add '
                'heat_solid_thermal_strain back for thermal expansion and temperature-dependent constants. '
                'time_dependent studies only; triangles or tetrahedra, one mesh for both physics.',
    create=_create,
    validate=_validate,
    writes=writes_heat_source,
    mesh_transfer=None)


def _selftest_cases():
    """The inelastic heat SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_inelastic_heat import INELASTIC_HEAT_CASES
    return INELASTIC_HEAT_CASES


def register(registry, physics):
    """The coupling and its selftest loader when heat and both nonlinear solids are registered."""
    if {HEAT_TYPE_NAME, *NONLINEAR_SOLIDS} <= set(physics.names):
        registry.register_coupling(INELASTIC_HEAT_TYPE)
        registry.register_selftests(_selftest_cases)
