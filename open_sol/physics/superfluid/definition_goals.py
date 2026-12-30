"""What to combine to detect and to hold vortices in a helium film: the goal table of the superfluid film types
(describe goals)."""
# Times that go as 1 / friction, measured (time of a single vortex x friction, constant where the rule holds): round
# disk on a post, friction 2e-6 .. 1: constant to 3e-7; ellipse 1 : 0.6, even film, against friction 0.01: 0.3 -1.8 %,
# 0.1 +0.1 %, 1 +30 %; two vortices of one sense on a round disk, friction 0.1 against 0.01: 30 % off.
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, OPTOMECHANICS_STUDY, QUANTUM_NOISE_STUDY,
                             STATIONARY_STUDY, TIME_DEPENDENT_STUDY, Goal, GoalStep, GoalTable)
from .definition_common import AXISYMMETRIC_TYPE_NAME, FILM_TYPE_NAME

VORTEX_GOALS = GoalTable(
    'helium_vortices', 'Detecting and holding vortices in a helium film',
    'A film seen from above is `superfluid_film`. `superfluid_film_axisymmetric` is the round one, with rim, '
    'underside and post; `superfluid_film_3d` has features of the same names (no `vortex_count`) for any other shape '
    'and is slow.',
    (Goal('signal_by_place', 'What signal a vortex gives at each place (detection by the splitting of the waves)',
          (GoalStep((FILM_TYPE_NAME,), (EIGENFREQUENCY_STUDY,), ('vortex_splitting',)),),
          'Read the field `vortex_signal` [Hz]: by how much one vortex at each place would split the shown wave. No '
          'vortex has to be drawn. Hold a vortex where it is large, watch one move where it is steep.',
          ('fluid/analytic_superfluid_vortex_splitting',)),
     Goal('many_places', 'Many vortices, or many places, in one run',
          (GoalStep((FILM_TYPE_NAME,), (EIGENFREQUENCY_STUDY,), ('vortex', 'vortex_splitting')),),
          'All places go into `positions` of `vortex`: `first_order_splitting` then has a row for each vortex alone '
          'and one for the `total`. Where two pairs of waves nearly coincide, the rows of single vortices leave out '
          'what the other pair mixes in: there only `solved_splitting` of the row `total` counts.',
          ('fluid/analytic_superfluid_vortex_splitting',)),
     Goal('time_held', 'How to hold a vortex and how long it stays (dwell time, lifetime, residence)',
          (GoalStep((FILM_TYPE_NAME,), (STATIONARY_STUDY, EIGENFREQUENCY_STUDY),
                    ('vortex', 'vortex_motion', 'trap_table', 'light_pattern', 'pin_site')),),
          'With a `duration`, `vortex_motion` follows the vortex over the film at rest; `light_pattern` or `pin_site` '
          'holds it. `trap_table` gives `depth`, `escape_speed` and `time_held`, the time until heat lifts it out. A '
          'small `friction` makes long runs: follow it with a larger one and scale the times by 1 / `friction`. For '
          'ONE vortex drifting on a film that is round about its middle this holds for every value; on an ellipse it '
          'was 2 % off at 0.3 and 0.1 % at 0.1, so try two values on another shape. Do not scale with several '
          'vortices, pins, `release_velocity`, `pair_velocity` or waves in time. `time_held` goes as 1 / `friction` '
          'only while `loss_over_kt` is below 1. Name drawn objects in `areas` of `vortex_motion` for the time each '
          'vortex spends inside them (`time_inside`), e.g. under a spot of light.',
          ('fluid/superfluid_vortex_light_trap', 'fluid/superfluid_vortex_pinning')),
     Goal('round_disk', 'The same on a round disk, also on a post (takes seconds)',
          (GoalStep((AXISYMMETRIC_TYPE_NAME,), (STATIONARY_STUDY,),
                    ('vortex', 'vortex_motion', 'trap_table', 'vortex_energy_curve')),
           GoalStep((AXISYMMETRIC_TYPE_NAME,), (EIGENFREQUENCY_STUDY,), ('vortex', 'vortex_splitting'))),
          'The film goes on over the rim and the underside, so depth and drift are right there; one vortex costs next '
          'to nothing for any `duration`. The splitting is that of the waves of one `azimuthal_order`.',
          ('fluid/superfluid_vortex_rim_trap',)),
     Goal('light_around', 'Readout of a vortex by light that runs around the disk (whispering gallery)',
          (GoalStep(('em_fdfd_bor', AXISYMMETRIC_TYPE_NAME), (OPTOMECHANICS_STUDY,),
                    ('vortex', 'vortex_splitting', 'optomechanical_coupling')),
           GoalStep(('em_fdfd_bor', AXISYMMETRIC_TYPE_NAME), (QUANTUM_NOISE_STUDY,),
                    ('cavity_drive', 'sideband_spectrum', 'optomechanical_coupling', 'mechanical_bath'))),
          'Light of `azimuthal_order` M, film of `azimuthal_order` 2 M, `scattering` `counter_propagating`: '
          '`counter_propagating_rate` tells how strongly each wave turns the light around, `vortex_splitting` how far '
          'the vortex moves the two waves apart. `sideband_spectrum` shows the two lines in the light.',
          ('multiphysics/analytic_superfluid_sphere_brillouin', 'multiphysics/analytic_superfluid_sphere_sidebands')),
     Goal('light_spot', 'Readout of a vortex by a spot of light',
          (GoalStep((FILM_TYPE_NAME,), (OPTOMECHANICS_STUDY,),
                    ('vortex', 'vortex_motion', 'vortex_splitting', 'typed_optical_resonance',
                     'optomechanical_coupling')),),
          '`light_profile` of `typed_optical_resonance` is the spot, an expression of x and y; `typed_resonance` of '
          '`optomechanical_coupling` names it. Its `g0` says which waves this light sees; an even ring sees none that '
          'has crests around the disk. With a `duration`, `vortex_motion` also gives how far the dent of the vortex '
          'shifts the light along its path: the series `light_shift_` + name of the coupling.'),
     Goal('shaken_disk', 'Mechanical detection of a vortex, with its sense',
          (GoalStep(('solid_mechanics', AXISYMMETRIC_TYPE_NAME), (FREQUENCY_RESPONSE_STUDY,),
                    ('solid_superfluid_motion', 'spread_vortices', 'response_tensor')),
           GoalStep(('solid_mechanics', FILM_TYPE_NAME), (FREQUENCY_RESPONSE_STUDY,),
                    ('solid_superfluid_motion', 'vortex', 'response_tensor'))),
          'Series `chi_odd`: the motion of the solid across the force. It is 0 without vortices and changes its sign '
          'with their sense. The second pair takes a vortex anywhere on the disk, not on the axis only.',
          ('multiphysics/superfluid_vortex_shaken_disk',)),
     Goal('made_by_light', 'Light makes a vortex, then the motion of the disk shows it',
          (GoalStep((FILM_TYPE_NAME,), (TIME_DEPENDENT_STUDY,),
                    ('typed_optical_resonance', 'light_heating', 'light_drive', 'vortex_motion', 'surface_pinning')),
           GoalStep(('solid_mechanics', FILM_TYPE_NAME), (EIGENFREQUENCY_STUDY,),
                    ('solid_superfluid_motion', 'earlier_vortices', 'vortex_splitting', 'swing'))),
          '`release_velocity` with `edge_nucleation`, or `pair_velocity`, lets vortices in. `earlier_vortices` starts '
          'from those the first run leaves behind; `swing` shows how they turn the direction in which the disk '
          'swings.',
          ('multiphysics/superfluid_light_vortex_1_pulse', 'multiphysics/superfluid_light_vortex_2_swing')),
     Goal('number_of_vortices', 'How many vortices there are, from measured splittings',
          (GoalStep((FILM_TYPE_NAME,), (EIGENFREQUENCY_STUDY,), ('vortex_count',)),),
          'Type `measured_splittings` and read `net_number` with `net_number_error`. It is the difference of both '
          'senses: vortices that cancel are not seen.',
          ('fluid/superfluid_vortex_count',))),
    ('vortex', 'helium', 'film', 'superfluid'))
