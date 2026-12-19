"""Self-test of the inductionless MHD couplings (flow_currents_motional_emf + currents_flow_lorentz_force): the
Hartmann channel flow between insulating walls under a transverse in-plane B, body-force driven, against the exact
profile, flow rate, Hartmann number and Joule loss. Registered by definitions_mhd.register; no physics imports."""
import math

import numpy as np

from ..model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ..model.selftest_helpers import tolerance_units_result
from ..model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec,
                          PhysicsSpec, StudySpec)

EMF_COUPLING = 'flow_currents_motional_emf'        # = physics.potential.mhd.EMF_COUPLING (not imported)
FORCE_COUPLING = 'currents_flow_lorentz_force'     # = physics.potential.mhd.FORCE_COUPLING
FLUID_TYPE_NAME = 'laminar_flow'
CURRENTS_TYPE_NAME = 'electric_currents'
FLUID, CURRENTS = 'fluid', 'currents'

# Hartmann channel: walls y = 0 and y = 2a (no-slip, insulating: the domain is all fluid, nothing conducts outside),
# periodic along x (2 cells), B = (0, B0, 0), drive f_x = G. The formulation: in-plane B -> out-of-plane current
# J_z = sigma (u_x B0 + E_z) with E_z from zero net current (out_of_plane_circuit 'open', insulating end plates), force
# f_x = -J_z B0. Exact steady state (eta = y - a): u = G a^2 / (mu Ha sinh Ha) (cosh Ha - cosh(Ha eta / a)), centre
# G a^2 tanh(Ha / 2) / (mu Ha), mean <u> = G a^2 (Ha coth Ha - 1) / (mu Ha^2) (flow rate 3 (Ha coth Ha - 1) / Ha^2 of
# Poiseuille), J_z = sigma B0 (u - <u>), Joule power per metre of depth sigma B0^2 integral (u - <u>)^2 dA.
CELL = 1e-3                    # m (uniform, square)
HALF_CELLS = 16                # a = 16 cells: Hartmann layer a / Ha = 3.2 cells
WIDTH_CELLS = 2                # periodic x
HALF_WIDTH = HALF_CELLS * CELL
VISCOSITY = 1e-3               # Pa s
DENSITY = 1000.0               # kg/m^3 (nu = 1e-6 m^2/s)
CONDUCTIVITY = 1e6             # S/m
HARTMANN = 5.0
FLUX = HARTMANN / (HALF_WIDTH * math.sqrt(CONDUCTIVITY / VISCOSITY))   # B0 ~9.88e-3 T
CENTRE_SPEED = 4e-5            # m/s (lattice u 0.02 at relaxation_time 2: dt_lbm 0.5 s)
GRADIENT = CENTRE_SPEED * VISCOSITY * HARTMANN / (HALF_WIDTH ** 2 * math.tanh(0.5 * HARTMANN))   # G ~7.9e-4 N/m^3
RELAXATION_TIME = 2.0          # nu_lat 1/2: dt_lbm = nu_lat dx^2 / nu = 0.5 s
LATTICE_STEP = (RELAXATION_TIME - 0.5) * CELL ** 2 * DENSITY / (3.0 * VISCOSITY)
# from rest: the slowest mode (the mean flow, viscous + Hartmann-layer braking) decays by ~1e-2 per step; the magnetic
# rate sigma B0^2 / rho = 0.049 per step (explicit bound 2 dt sigma B^2 / rho ~0.1 < 0.25: no warning)
STEPS = 1200
# relative to the centre speed: halfway bounce-back walls and 3.2 cells per Hartmann layer (second order, ~1e-2), the
# force lag cancels in the steady state, float32; the Joule loss (a square of u - <u>) about doubles it; Ha only float32
TOLERANCES = {'u_x': 3e-2, 'mean_u_x': 3e-2, 'joule_loss': 6e-2, 'hartmann_number': 1e-4}


def _profile(y):
    """Exact Hartmann u_x [m/s] at y (walls 0 and 2a)."""
    eta = (np.asarray(y, dtype=np.float64) - HALF_WIDTH) / HALF_WIDTH
    return (GRADIENT * HALF_WIDTH ** 2 / (VISCOSITY * HARTMANN * math.sinh(HARTMANN))
            * (math.cosh(HARTMANN) - np.cosh(HARTMANN * eta)))


def _mean_speed():
    return GRADIENT * HALF_WIDTH ** 2 * (HARTMANN / math.tanh(HARTMANN) - 1.0) / (VISCOSITY * HARTMANN ** 2)


def _joule_loss():
    """Exact sigma B0^2 integral (u - <u>)^2 dA over the window [W/m] (fine midpoint sum of the exact profile)."""
    points = 20000
    y = (np.arange(points) + 0.5) * (2.0 * HALF_WIDTH / points)
    excess = _profile(y) - _mean_speed()
    return float(CONDUCTIVITY * FLUX ** 2 * np.sum(excess * excess) * (2.0 * HALF_WIDTH / points)
                 * WIDTH_CELLS * CELL)


def _hartmann_specs():
    """'run': transient laminar_flow (x periodic, no-slip y walls, body force G) and electric_currents (0 V on x_lo:
    the only in-plane potential) under B = (0, B0, 0)."""
    liquid = MaterialSpec('liquid_metal', properties={'viscosity': VISCOSITY, 'rho': DENSITY,
                                                      'sigma_dc': CONDUCTIVITY}, selection=['all'])
    return {'run': ModelSpec(
        title='Self-test: Hartmann flow between insulating walls (inductionless MHD)',
        domain=DomainSpec(size_x=WIDTH_CELLS * CELL, size_y=2.0 * HALF_WIDTH),
        materials=[liquid],
        physics=[PhysicsSpec(FLUID, FLUID_TYPE_NAME, settings={'time_mode': 'transient',
                                                               'relaxation_time': RELAXATION_TIME}, features=[
                     FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
                     FeatureSpec('walls', 'wall', ['y_lo', 'y_hi']),
                     FeatureSpec('drive', 'body_force', ['all'], {'f_x': GRADIENT, 'f_y': 0.0})]),
                 PhysicsSpec(CURRENTS, CURRENTS_TYPE_NAME, features=[
                     FeatureSpec('ground', 'voltage', ['x_lo'], {'voltage': 0.0})])],
        couplings=[CouplingSpec('emf', EMF_COUPLING, FLUID, CURRENTS,
                                params={'B_x': 0.0, 'B_y': FLUX, 'B_z': 0.0, 'out_of_plane_circuit': 'open',
                                        'length_scale': HALF_WIDTH}),
                   CouplingSpec('lorentz', FORCE_COUPLING, CURRENTS, FLUID)],
        derived_values=[DerivedValueSpec('hartmann', f'{CURRENTS}_hartmann_number', operation='expression'),
                        DerivedValueSpec('joule', f'{CURRENTS}_joule_loss', operation='expression')],
        mesh=MeshSpec(mode='uniform', dx=CELL),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': STEPS * LATTICE_STEP}))}


def _check_hartmann(results_by_name):
    """u_x of every column against the exact profile and its mean against <u> (relative to the centre speed), the
    joule_loss and hartmann_number scalars against theirs."""
    results = results_by_name['run']
    data = results.field(f'{FLUID}.u_x')
    velocity = np.asarray(data.values, dtype=np.float64)
    shape = (WIDTH_CELLS, 2 * HALF_CELLS)
    if velocity.shape != shape:
        raise ValueError(f'{FLUID}.u_x: expected the window shape {shape}, got {velocity.shape}')
    expected = _profile(np.asarray(data.y_centers, dtype=np.float64))
    derived = {name: float(value) for name, value in results.summary()['derived'].items()}
    joule = _joule_loss()
    errors = {'u_x': float(np.max(np.abs(velocity - expected[None, :]))) / CENTRE_SPEED,
              'mean_u_x': abs(float(np.mean(velocity)) - _mean_speed()) / CENTRE_SPEED,
              'joule_loss': abs(derived.get('joule', math.nan) - joule) / joule,
              'hartmann_number': abs(derived.get('hartmann', math.nan) - HARTMANN) / HARTMANN}
    return tolerance_units_result(errors, TOLERANCES, {
        'hartmann_number': derived.get('hartmann'), 'joule_loss_W_per_m': derived.get('joule'),
        'expected_joule_loss_W_per_m': joule, 'flux_density_T': FLUX, 'body_force_N_per_m3': GRADIENT,
        'centre_speed_m_per_s': float(np.max(velocity)), 'expected_centre_speed_m_per_s': CENTRE_SPEED,
        'flow_rate_ratio_to_poiseuille': 3.0 * (HARTMANN / math.tanh(HARTMANN) - 1.0) / HARTMANN ** 2,
        'lattice_steps': STEPS})


MHD_CASES = (
    SelfTestCase(
        name='mhd_hartmann_flow', label='MHD: Hartmann flow between insulating walls',
        description=(f'Transient laminar_flow (relaxation_time {RELAXATION_TIME:g}) in a channel of half-width a = '
                     f'{HALF_CELLS} cells of {CELL * 1e3:g} mm (periodic x, {WIDTH_CELLS} cells; no-slip y walls), '
                     f'driven by a body force G, coupled through {EMF_COUPLING} (in-plane B = (0, B0, 0), '
                     f"out_of_plane_circuit 'open': J_z = sigma (u_x B0 + E_z), zero net current: insulating "
                     f'walls and end plates) and {FORCE_COUPLING} (f_x = -J_z B0) to electric_currents (0 V on x_lo) '
                     f'for {STEPS} lattice steps from rest, at Ha = B0 a sqrt(sigma / mu) = {HARTMANN:g}. Compared: '
                     'u_x against G a^2 (cosh Ha - cosh(Ha eta / a)) / (mu Ha sinh Ha) in every column and its mean '
                     'against G a^2 (Ha coth Ha - 1) / (mu Ha^2) (both relative to the centre speed; flow rate '
                     f'{3.0 * (HARTMANN / math.tanh(HARTMANN) - 1.0) / HARTMANN ** 2:.3f} of Poiseuille), the '
                     'joule_loss scalar against sigma B0^2 integral (u - <u>)^2 dA and hartmann_number against Ha. '
                     f'Tolerances {TOLERANCES} (estimate: halfway walls and {HALF_CELLS / HARTMANN:.1f} cells per '
                     'Hartmann layer ~1e-2, the Joule loss a square of u - <u>; no braking gives the Poiseuille '
                     'profile, 2.5x the centre speed; a wrong E_z a mean shifted by O(1)).'),
        specs=_hartmann_specs, check=_check_hartmann),
)
