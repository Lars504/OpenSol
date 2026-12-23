"""Self-test of the couplings into species_transport for what the examples (examples/multiphysics/species_*.json:
planar, linear elements) do not reach: whole-ring currents and a quadratic potential around a rod, and the refusals."""
import math

import numpy as np

from ..core.constants import FARADAY, TRIANGLE_MESH
from ..model.schema import SelfTestCase
from ..model.selftest_helpers import SubChecks, cpu_defaults, no_runs
from ..model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                          PhysicsSpec, StudySpec)

_INNER, _OUTER, _HEIGHT, _CELL = 1e-3, 4e-3, 1e-3, 2.5e-4   # m
_SIGMA, _CURRENT, _ELECTRONS = 5.0, 2e-3, 2                 # S/m, A of the whole ring
_FLUX_TOLERANCE = 1e-9                                      # Faraday's law
_POTENTIAL_TOLERANCE = 1e-3                                 # quadratic elements, relative to the ohmic drop


def _spec(plated=('x_hi',), geometry='axisymmetric', reactions=True) -> ModelSpec:
    kinetics = {'exchange_current_density': 10.0}
    electrodes = [FeatureSpec('rod_electrode', 'electrode_reaction', ['rod'],
                              {'drive': 'current', 'current': _CURRENT, **kinetics}),
                  FeatureSpec('outer_electrode', 'electrode_reaction', ['x_hi'], {'voltage': 0.0, **kinetics})]
    if not reactions:
        electrodes = [FeatureSpec('hot', 'voltage', ['rod'], {'voltage': 1.0}),
                      FeatureSpec('cold', 'voltage', ['x_hi'], {'voltage': 0.0})]
    flux = {'current_source': 'coupled', 'electrons': _ELECTRONS}
    species = [FeatureSpec('ion', 'species', ['solution'], {'diffusivity': 1e-9, 'charge_number': 2,
                                                            'initial_concentration': 100.0}),
               FeatureSpec('dissolving', 'electrode_flux', ['rod'], flux),
               FeatureSpec('plating', 'electrode_flux', list(plated), flux)]
    return ModelSpec(
        title='Self-test: species around a dissolving rod', domain=DomainSpec(size_x=_OUTER, size_y=_HEIGHT),
        geometry=[GeometrySpec('rod', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _INNER, 'y1': _HEIGHT}),
                  GeometrySpec('solution', 'rectangle', {'x0': _INNER, 'y0': 0.0, 'x1': _OUTER, 'y1': _HEIGHT})],
        materials=[MaterialSpec('solution', properties={'sigma_dc': _SIGMA}, selection=['all'])],
        physics=[PhysicsSpec('currents', 'electric_currents',
                             settings={'geometry': 'axisymmetric', 'discretization': 'quadratic'}, features=electrodes),
                 PhysicsSpec('species', 'species_transport', settings={'geometry': geometry, 'time_step': 0.1},
                             features=species)],
        couplings=[CouplingSpec('faraday', 'currents_species_electrode', 'currents', 'species'),
                   CouplingSpec('drift', 'potential_species_drift', 'currents', 'species')],
        meshes=[MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=_CELL, mesher='builtin')],
        solver_defaults=cpu_defaults(), study=StudySpec(type='time_dependent', settings={'duration': 0.1}))


def _check(results_by_name):
    from ..model.builder import build
    from ..model.schema import get_registry
    from ..model.validate import validate
    checks = SubChecks()
    session = build(_spec(), log=lambda level, message: None)
    try:
        session.runner.advance(1)
        species = session.sim.physics['species']
        released = _CURRENT / (_ELECTRONS * FARADAY)
        scalars = species.scalars()
        checks.add_relative('released at the rod', scalars['dissolving_inflow_1'], released, _FLUX_TOLERANCE)
        checks.add_relative('taken up outside', scalars['plating_inflow_1'], -released, _FLUX_TOLERANCE)
        nodes = species.domains[0].nodes
        radius, potential = species.mesh.points[nodes, 0], species.potential[nodes]
        drop = _CURRENT / (2.0 * math.pi * _SIGMA * _HEIGHT)
        shape = potential - potential[np.isclose(radius, _OUTER)].mean() - drop * np.log(_OUTER / radius)
        checks.add_error('potential', float(np.abs(shape).max()) / (drop * math.log(_OUTER / _INNER)),
                         _POTENTIAL_TOLERANCE)
    finally:
        session.close()
    registry = get_registry()
    checks.add('valid model', not [issue for issue in validate(_spec(), registry) if issue.level == 'error'])
    session = build(_spec(plated=('y_hi',)), log=lambda level, message: None)
    try:
        session.runner.advance(1)
        refused = False
    except ValueError as error:
        refused = 'no electrode reaction' in str(error)
    finally:
        session.close()
    checks.add('refuses a flux beside the electrodes', refused)
    for name, spec in {'currents without electrode reactions': _spec(reactions=False),
                       'planar species of a ring current': _spec(geometry='planar')}.items():
        checks.add(f'refuses {name}', any(issue.level == 'error' and issue.path[0] == 'coupling'
                                          for issue in validate(spec, registry)))
    return checks.result()


SPECIES_COUPLING_CASES = (
    SelfTestCase(
        name='species_coupled_rod', label='Dissolved species: electrode current and drift around a rod',
        description=('Axisymmetric electric currents (quadratic elements) from a dissolving rod to a plating outer '
                     'electrode, coupled to the ions between them: amount released and taken up per time = I / (n F) '
                     f'of the whole ring (tolerance {_FLUX_TOLERANCE:g}), the potential of the drift = the logarithm '
                     f'of the radius (tolerance {_POTENTIAL_TOLERANCE:g}), and the errors of three wrong models.'),
        specs=no_runs, check=_check),
)
