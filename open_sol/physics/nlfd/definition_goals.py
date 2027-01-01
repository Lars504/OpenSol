"""What to combine for nonlinear optics: the goal table of second-harmonic generation and of the heating of a ring by
its own light (describe goals)."""
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_DOMAIN_STUDY, MODE_ANALYSIS_STUDY,
                             NONLINEAR_STUDY, OPTIMIZATION_STUDY, Goal, GoalStep, GoalTable)

_PLANAR = ('em_fdfd_nonlinear',)
NONLINEAR_OPTICS_GOALS = GoalTable(
    'nonlinear_optics', 'Second harmonic in waveguides, rings and metasurfaces; a ring heated by its light',
    'The cheap way first: cross-section modes with `em_modes`. `em_fdfd_nonlinear` solves the light at every frequency '
    'in a 2D drawing (powers per metre of depth); `em_fdfd_3d` does so in 3D on tetrahedra and is slow.',
    (Goal('shg_waveguide', 'Second harmonic in a waveguide: phase matching, poling period, efficiency',
          (GoalStep(('em_modes',), (MODE_ANALYSIS_STUDY, FREQUENCY_DOMAIN_STUDY), ('shg_overlap',)),
           GoalStep(_PLANAR, (NONLINEAR_STUDY,),
                    ('harmonic_channel', 'chi2_medium', 'mode_source', 'mode_monitor', 'line_source', 'field_probe')),
           GoalStep(('em_fdfd_3d',), (FREQUENCY_DOMAIN_STUDY,),
                    ('wave_port', 'chi2_medium', 'harmonic_generation', 'nonlinear_mixing', 'beam_envelope'))),
          '`shg_overlap` on the drawn cross-section gives `delta_beta`, `poling_period`, `efficiency` and '
          '`efficiency_qpm` of the real 3D guide; often nothing more is needed. The other two follow the light along '
          'the guide, each alone: two channels (`combination` 2 x pump) and `poling` of `chi2_medium` for a poled '
          'crystal. A pump that loses power needs `coupling_mode` `pump_depleted`, in 3D `nonlinear_mixing` instead '
          'of `harmonic_generation`.',
          ('em/ridge_waveguide_second_harmonic', 'em/analytic_nlfd_qpm_sinc2', 'em/analytic_nlfd_shg_depleted_tanh',
           'em/fem_shg_beam_envelope_3d')),
     Goal('shg_ring', 'Second harmonic in a ring resonator: which azimuthal order matches, threshold',
          (GoalStep(('em_modes',), (MODE_ANALYSIS_STUDY, FREQUENCY_DOMAIN_STUDY), 
                    ('shg_overlap', 'ring_dispersion', 'loss_budget')),
           GoalStep(('em_fdfd_ez',), (EIGENFREQUENCY_STUDY,), ('nonlinear_mode_coupling', 'loss_budget'))),
          'Cross-section of the ring with its `bend_radius`; `ring_crystal` of `shg_overlap` says whether the crystal '
          'turns with the guide (c axis vertical) or stays `fixed` (c axis in the plane). Read `ring_order`, '
          '`ring_mismatch`, `ring_efficiency` and `ring_coupling`; `ring_dispersion` gives `fsr` and `d2`, `loss_budget` '
          'the linewidths. A ring or cavity drawn from above needs two physics of the same kind, one per resonance: '
          '`nonlinear_mode_coupling` names the other in `partner_physics` and gives `coupling_rate` and '
          '`threshold_power`.', ('em/ring_resonator_modes',)),
     Goal('shg_metasurface', 'Second harmonic from a metasurface, grating or thin nonlinear film (2D unit cell)',
          (GoalStep(_PLANAR, (NONLINEAR_STUDY,),
                    ('harmonic_channel', 'chi2_medium', 'surface_chi2', 'sheet_nonlinearity', 'mode_source',
                     'line_source', 'flux_monitor', 'mode_monitor')),),
          'One period with `periodic` faces. A `mode_source` across the whole period launches a plane wave of a given '
          '`power` (intensity x period), one way only; a `line_source` is set by the `amplitude` of its field and sends '
          'light both ways. `flux_monitor` of the harmonic channel on each side gives the harmonic power, `mode_monitor` '
          'there its share in each diffraction order. `surface_chi2` is for metals, `sheet_nonlinearity` for 2D '
          'materials. In 3D a cell with periodic ports cannot generate harmonics yet.',
<<<<<<< HEAD
          ('em/second_harmonic_metasurface', 'em/analytic_nlfd_surface_chi2_grazing', 'em/analytic_nlfd_sheet_shg_thg')),
=======
          ('em/second_harmonic_metasurface', 'em/analytic_nlfd_surface_chi2_grazing',
           'em/analytic_nlfd_sheet_shg_thg')),
>>>>>>> wt/tplphys
     Goal('shg_design', 'Find the shape or the poling that makes the most second harmonic (inverse design)',
          (GoalStep(_PLANAR, (OPTIMIZATION_STUDY,),
                    ('harmonic_channel', 'chi2_medium', 'line_source', 'adjoint_objective', 'design_region',
                     'poling_design', 'intensity_objective')),),
          '`adjoint_objective` on the harmonic channel is what grows. `design_region` changes the material: set '
          '`design_response` of `chi2_medium` so that empty cells make no harmonic, and `sigma_e_min` and '
          '`sigma_e_max` where the material absorbs, or name its two materials (`void_material`, `solid_material`) so '
          'that each wavelength sees its own index. `extrude_axis` y gives an etched film without floating islands. '
          '`poling_design` changes the sign of the crystal only. `intensity_objective` rewards the field in an area. '
          'For resonators set the study to objective_scale log, and to retune resonance when the laser will be tuned '
          'to the finished device; its q_limit keeps resonances broad while the design is found. A script of your own '
          'drives the same solver through api.DesignLoop.',
          ('em/shg_metasurface_optimization', 'em/nlfd_poling_design_shg')),
     Goal('ring_heating', 'Heating of a ring by the light in it: thermal shift, thermal triangle, bistability',
          (GoalStep(('em_fdfd_ez', 'heat'), (FREQUENCY_DOMAIN_STUDY,),
                    ('mode_source', 'mode_monitor', 'em_heat_joule', 'heat_em_thermo_optic',
                     'out_of_plane_convection')),
           GoalStep(('heat', 'em_modes'), (MODE_ANALYSIS_STUDY,),
                    ('thermal_impedance', 'heat_source', 'heat_em_thermo_optic')),
           GoalStep(('em_modes',), (MODE_ANALYSIS_STUDY, FREQUENCY_DOMAIN_STUDY), ('loss_budget',))),
          'First seen from above. `em_heat_joule` heats with what the light loses in the material: only `sigma_e` and poles '
          'count, not radiation, so set the absorption and not the whole measured loss. `heat_em_thermo_optic` moves '
          'the resonance with `dndT`; `out_of_plane_convection` stands for the oxide below. List the wavelengths from '
          'blue to red: each starts from the temperature of the one before, which gives the thermal triangle; the '
          'other way round gives the other branch. The cross-section gives the same numbers in seconds: '
          '`thermal_impedance` the rise per watt and how fast it comes, the mode with and without `heat_source` the '
          'shift. `loss_budget` splits the linewidth into `linewidth_absorption` and the rest.',
          ('multiphysics/ring_resonator_heating', 'multiphysics/tfln_ring_thermo_optic'))),
    ('harmonic', 'shg', 'nonlinear', 'poling', 'ring', 'metasurface'))
