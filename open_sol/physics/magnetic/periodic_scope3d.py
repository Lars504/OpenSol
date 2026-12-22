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
    (with `param` = (name, value) only features with that raw value), the material property `material` set to anything
    but 0 / None, or the physics setting `setting` switched on."""
    subject: str
    built: Callable
    instead: str = 'run the time-dependent study (a harmonic_analysis can stop it at the steady state)'
    features: tuple = ()
    param: tuple = ()
    material: str = ''
    setting: str = ''

    def message(self, where='') -> str:
        return (f'{self.subject}{where} in a periodic steady-state study of the 3D transient magnetics is not '
                f'supported: {self.instead}')


PERIODIC_3D_REFUSALS = (
    Refusal('Jiles-Atherton hysteresis (ja_ms)', lambda solver: solver._hysteresis is not None, material='ja_ms',
            instead='use a saturating curve (saturation_polarization or bh_curve), or run the time-dependent study'),
    Refusal('a nonlinear magnet (magnet_coercivity)', lambda solver: solver._magnet is not None,
            material='magnet_coercivity',
            instead='use a linear remanence (remanence_x / _y / _z), or run the time-dependent study'),
    Refusal('an external circuit',
            lambda solver: solver.circuit is not None or any(coil.drive == 'circuit' for coil in solver.coils),
            features=('external_circuit', 'circuit_probe'),
            instead="drive the coils by a current or voltage waveform ('sum_of_sines' with the harmonics of a PWM "
                    'voltage), or run the time-dependent study'),
    Refusal('a solid conductor with terminals', lambda solver: solver.conductors, features=('solid_conductor',),
            instead='use magnetic_fields_ac_3d for a linear one, or run the time-dependent study (a conducting object '
                    'without this feature carries eddy currents and is solved)'),
    Refusal('a moving conductor', lambda solver: solver.moving, features=('moving_conductor',)),
    Refusal('a sliding interface', lambda solver: solver._sliding is not None, features=('sliding_interface',)),
    Refusal('a periodic or sector condition',
            lambda solver: solver._periodic is not None or solver._reduction is not None,
            features=('periodic_condition',),
            instead='use symmetry / antisymmetry planes or the whole model, or run the time-dependent study'),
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
            lambda solver: any(item.waveform.kind == 'expression'
                               for item in (*solver.coils, *solver.boundaries, *solver.external_fields)),
            features=('coil', 'magnetic_field', 'external_field'), param=('waveform', 'expression'),
            instead="it has no harmonic spectrum; use 'sine', 'sum_of_sines' or 'constant'"),
)
