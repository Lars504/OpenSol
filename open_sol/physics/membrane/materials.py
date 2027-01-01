"""Material vocabulary of the membrane physics (no cupy: the definition imports it): the tension tensor [N/m], the
areal density [kg/m^2], the optional in-plane shear tension, loss factor, plate bending stiffness and plate Poisson
ratio, the viscous (Rayleigh) damping coefficients, the loss of the bending term, the sheet Young modulus of the geometric nonlinearity, and the coupled
tension and pressure source slots."""

# Every element takes part unless it is a hole: areal_density <= 0 and every tension component 0 (material + coupled)
# and no bending stiffness.
MEMBRANE_SCHEMA = {'tension_xx': 0.0, 'tension_yy': 0.0, 'areal_density': 0.0}
OPTIONAL_MEMBRANE_SCHEMA = {'tension_xy': (0.0, ('tension_xy',)), 'loss_factor': (0.0, ('loss_factor',)),
                            'bending_stiffness': (0.0, ('bending_stiffness',)),
                            'plate_poisson_ratio': (0.0, ('plate_poisson_ratio',)),
                            'rayleigh_alpha': (0.0, ('rayleigh_alpha',)), 'rayleigh_beta': (0.0, ('rayleigh_beta',)),
                            'sheet_youngs_modulus': (0.0, ('sheet_youngs_modulus',)),
                            'bending_loss_factor': (0.0, ('bending_loss_factor',)),
                            'film_bending_stiffness': (0.0, ('film_bending_stiffness',)),
                            'ribbon_width': (0.0, ('ribbon_width',)),
                            'stretching_loss_factor': (0.0, ('stretching_loss_factor',))}

# Material property -> MaterialGrid arrays it writes (isotropic entry first, components override).
MEMBRANE_PROPERTY_ARRAYS = {
    'tension': ('tension_xx', 'tension_yy'), 'tension_xx': ('tension_xx',), 'tension_yy': ('tension_yy',),
    'tension_xy': ('tension_xy',), 'areal_density': ('areal_density',), 'loss_factor': ('loss_factor',),
    'bending_stiffness': ('bending_stiffness',), 'plate_poisson_ratio': ('plate_poisson_ratio',),
    'rayleigh_alpha': ('rayleigh_alpha',), 'rayleigh_beta': ('rayleigh_beta',),
    'sheet_youngs_modulus': ('sheet_youngs_modulus',), 'bending_loss_factor': ('bending_loss_factor',),
    'film_bending_stiffness': ('film_bending_stiffness',), 'ribbon_width': ('ribbon_width',),
    'stretching_loss_factor': ('stretching_loss_factor',),
}
TENSION_ARRAYS = ('tension_xx', 'tension_yy', 'tension_xy')
DENSITY_ARRAY = 'areal_density'
LOSS_ARRAY = 'loss_factor'
BENDING_ARRAY = 'bending_stiffness'     # present (any material sets it) = plate: Hermite line / C0 interior penalty
POISSON_ARRAY = 'plate_poisson_ratio'
# loss of the material, on the bending term alone (bending_loss.py): with BENDING_ARRAY the plate's D (1 + j (eta + eta_b)),
# else closed-form terms of a film with the D of FILM_BENDING_ARRAY, which turns no plate on and enters nothing else
BENDING_LOSS_ARRAY = 'bending_loss_factor'
FILM_BENDING_ARRAY = 'film_bending_stiffness'
# viscous damping C = int rho_s alpha v w + beta (the tension and bending forms): alpha [1/s] mass-proportional, beta [s]
# stiffness-proportional, both per element (variable in space); causal, so they also act in a time_dependent study
ALPHA_ARRAY = 'rayleigh_alpha'
BETA_ARRAY = 'rayleigh_beta'
DAMPING_ARRAYS = (ALPHA_ARRAY, BETA_ARRAY)
# geometric nonlinearity (tension from stretching, stretching.py): E h [N/m] with the Poisson ratio of POISSON_ARRAY; not
# a coefficient of the linear forms (read by MembraneBase.stretching only)
SHEET_MODULUS_ARRAY = 'sheet_youngs_modulus'
STRETCHING_LOSS_ARRAY = 'stretching_loss_factor'   # loss factor of E h under the stretching at twice the frequency
# 1D models: width b(x) [m] of a ribbon; what the film has per area or per width is multiplied by it where it is read
# (MembraneLinePhysics), so the arrays keep the values of the film
WIDTH_ARRAY = 'ribbon_width'
# material properties that no longer exist -> what to write instead (PhysicsType.removed_material_properties)
REMOVED_MATERIAL_PROPERTIES = {
    'stretching_stiffness': (
        'the tension from stretching is now solved with its in-plane displacement: set sheet_youngs_modulus = E h (Young '
        'modulus x film thickness) [N/m] and plate_poisson_ratio = nu. The old value was a constant C of one mean strain '
        'over the whole film, usually E h / (1 - nu), so E h = C (1 - nu)')}
COEFFICIENT_ARRAYS = frozenset((*TENSION_ARRAYS, DENSITY_ARRAY, LOSS_ARRAY, BENDING_ARRAY, POISSON_ARRAY,
                                *DAMPING_ARRAYS, BENDING_LOSS_ARRAY, FILM_BENDING_ARRAY, WIDTH_ARRAY))

# Source slots (solid -> membrane tension), added to the material tension per element / cell.
COUPLED_TENSION_SLOTS = ('coupled_tension_xx', 'coupled_tension_yy', 'coupled_tension_xy')
# Source slot [Pa] along +z per element / cell: a load added to the pressure features (frequency_response: the real
# amplitude at phase 0; time_dependent: the value until the next injection), no coefficient of the operators.
COUPLED_PRESSURE_SLOT = 'coupled_pressure'
