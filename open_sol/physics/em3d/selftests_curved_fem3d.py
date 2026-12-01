"""Self-test of curved (P2) tetrahedra in the em3d FEM eigen path: the lowest PMC sphere cavity resonance on one mesh
with straight and with curved geometry (CPU, specs() empty, check({}); the ball mesh of fem.selftests_curved3d)."""
import math

import numpy as np

from ...core.constants import C0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks

_CAVITY_CELLS = 4                  # octant-split Kuhn cells per side of the cube mapped to the ball
_CAVITY_RADIUS = 1e-6              # PMC sphere [m]
_CAVITY_ROOT = 2.743707            # first root of (x j_1(x))' = 0: TM_1 of a PMC sphere (TE_1 of the PEC dual)
_CAVITY_GAIN = 3.0                 # straight / curved resonance error (degree 2; estimate)
_CAVITY_RTOL = 1e-2                # curved resonance vs the closed form (estimate)


def _check_cavity(_):
    """Lowest PMC sphere resonance (degree 2, FEMPhysics3D eigen, host SuperLU) on the 4-cell ball: straight vs curved
    geometry against k a = 2.7437."""
    from ...fem.curved3d import curved_mesh
    from ...fem.selftests_curved3d import ball_mesh, sphere_surface
    from .boundaries3d import BoundaryConfig3D
    from .fem3d import FEMPhysics3D
    checks = SubChecks()
    add = checks.add_bound
    expected = _CAVITY_ROOT / _CAVITY_RADIUS
    wavelength = 2.0 * math.pi / expected
    straight = ball_mesh(_CAVITY_CELLS, _CAVITY_RADIUS)
    meshes = {'straight': straight, 'curved': curved_mesh(straight, [sphere_surface(_CAVITY_RADIUS)])}
    errors = {}
    for name, mesh in meshes.items():
        count = mesh.n_elements

        def materials(omega, count=count):
            return (np.ones((count, 3), dtype=np.complex128), np.ones(count, dtype=np.complex128),
                    np.zeros(count, dtype=bool))
        faces = {face: 'pec' for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi')}   # none tagged: PMC sphere
        fem = FEMPhysics3D(mesh, BoundaryConfig3D(faces), materials=materials, element_order=2,
                           wavelength=wavelength)
        solve = fem.solve_eigenfrequencies(3)
        wavenumbers = np.array([complex(resonance.omega).real for resonance in solve.resonances]) / C0
        errors[name] = float(np.min(np.abs(wavenumbers / expected - 1.0)))
    add('curved_resonance', errors['curved'], _CAVITY_RTOL)
    add('curved_gain', errors['straight'] / max(errors['curved'], 1e-300), _CAVITY_GAIN, at_least=True)
    return checks.result(errors=errors)


CURVED_FEM_3D_CASES = (
    SelfTestCase(
        name='em3d_fem_curved_sphere_cavity',
        label='em3d FEM: PMC sphere resonance, straight vs curved geometry',
        description='CPU: a 4-cell octant-split Kuhn cube mapped onto a 1 um ball (every boundary face natural: a '
                    'PMC sphere) through FEMPhysics3D (quadratic Nedelec, host SuperLU) with straight and with curved '
                    'geometry (fem.curved3d.curved_mesh): the lowest TM_1 resonance k = 2.7437 / a within 1e-2 curved '
                    'and 3 x closer than straight (measured 3.9e-4, 61 x). error = number of failed sub-checks, '
                    'tolerance 0.',
        specs=lambda: {},
        check=_check_cavity,
        max_wall_time=300.0),
)
