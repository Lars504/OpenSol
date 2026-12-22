"""What the periodic_steady_state study of magnetic_fields_transient_3d (periodic_fem3d) refuses, in one table: read by
the validation on the spec (definition_periodic3d) and by the build backstop on the built solver
(PeriodicSteadyState3D._refuse). An extension drops its entry here once the harmonic balance solves it. Standard library
only."""
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Refusal:
    """One refused modelling choice. subject / instead: what it is and what to do instead (error text); built(solver) ->
    truthy when the built MagneticTransientFEMPhysics3D has it. On the spec it is any of the feature types `features`
    (with `param` = (name, value) only features with that raw value), one of the material properties `materials` set to
    anything but 0 / None, or the physics setting `setting` switched on (with `value` only at that value). `beside`: the
    material property without which it has no effect (materials: of the same material; setting: of any). A device driven
    by an external circuit does not read its waveform (definition_periodic3d skips it there)."""
    subject: str
    built: Callable
    instead: str = 'run the time-dependent study (a harmonic_analysis can stop it at the steady state)'
    features: tuple = ()
    param: tuple = ()
    materials: tuple = ()
    setting: str = ''
    value: object = None
    beside: str = ''

    def message(self, where='') -> str:
        return (f'{self.subject}{where} in a periodic steady-state study of the 3D transient magnetics is not '
                f'supported: {self.instead}')


PERIODIC_3D_REFUSALS = (
    Refusal("hysteresis_model 'vector'",
            lambda solver: solver._hysteresis is not None and solver._hysteresis.kind != 'component',
            setting='hysteresis_model', value='vector', beside='ja_ms',
            instead="the closed loops are those of the 'component' model (x, y and z separately): choose it, or run "
                    'the time-dependent study with a harmonic_analysis (stop_at_steady_state)'),
    Refusal('an initial Jiles-Atherton magnetisation (ja_initial_m_*)',
            lambda solver: solver._hysteresis is not None and solver._ja_initial is not None,
            materials=('ja_initial_m_x', 'ja_initial_m_y', 'ja_initial_m_z'), beside='ja_ms',
            instead='the steady cycle has forgotten its start state: remove it (a magnet: a remanence, with '
                    'magnet_coercivity where it demagnetises), or run the time-dependent study'),
    Refusal('a moving conductor', lambda solver: solver.moving, features=('moving_conductor',)),
    Refusal('a sliding interface', lambda solver: solver._sliding is not None, features=('sliding_interface',)),
    Refusal('an infinite-element layer', lambda solver: solver._infinite is not None, features=('infinite_elements',),
            instead='draw the air around the model, or run the time-dependent study'),
    Refusal('a BEM exterior', lambda solver: solver._exterior is not None, features=('bem_exterior',),
            instead='draw the air around the model, or run the time-dependent study'),
    Refusal('a thin layer or impedance boundary', lambda solver: solver._surface_terms,
            features=('thin_layer', 'impedance_boundary')),
    Refusal('a thin gap', lambda solver: solver.gaps, features=('thin_gap',),
            instead='mesh the gap, or run the time-dependent study'),
    Refusal('a laminated core', lambda solver: solver.laminations, features=('laminated_core',),
            instead='use an anisotropic sigma_dc, or run the time-dependent study'),
    Refusal('a litz winding', lambda solver: any(coil.winding_model == 'litz' for coil in solver.coils),
            features=('coil',), param=('winding', 'litz'),
            instead="use winding 'uniform' with its fill factor, or run the time-dependent study"),
    Refusal('displacement_current', lambda solver: solver.displacement, setting='displacement_current',
            instead='switch it off, use magnetic_fields_ac_3d, or run the time-dependent study'),
    Refusal('a core-loss post-process', lambda solver: solver._core_losses.regions, features=('core_loss',)),
    Refusal('a per-step recorder (machine outputs, force series)', lambda solver: solver.step_recorders,
            features=('machine_outputs', 'machine_series')),   # force_calculation: body_force refuses the study itself
    Refusal("an 'expression' waveform",
            lambda solver: any(item.waveform.kind == 'expression' and getattr(item, 'drive', '') != 'circuit'
                               for item in (*solver.coils, *solver.conductors, *solver.boundaries,
                                            *solver.external_fields)),
            features=('coil', 'solid_conductor', 'magnetic_field', 'external_field'), param=('waveform', 'expression'),
            instead="it has no harmonic spectrum; use 'sine', 'sum_of_sines' or 'constant'"),
)
