"""Self-tests of the parts of a solar cell that its example (examples/semiconductor/solar_cell_sunlight.json: tensor mesh)
does not reach: ohmic_contact recombination velocities on triangles and tetrahedra, and light absorbed in elements and
in stacks. Host systems, no model run. Registered by definition._selftest_cases."""
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE
from ...model.schema import SelfTestCase
from .selftests_statistics import _VT, _dense, _difference_error, _label, _scaled, _triangle_mesh

_DONORS, _LIGHT, _MOBILITY_P = 1e22, 1e25, 0.048   # 1/m^3, 1/(m^3 s), m^2/(V s)


def _lit_slab(tetrahedra, columns, spacing, velocity_n, velocity_p):
    """(n-type silicon slab on elements between an ideal contact and one with the velocities, uniform light between them,
    inputs set; area of a contact [m; m^2])."""
    from ...fem.mesh3d import structured_box_mesh
    from ...solvers.sparse_direct import SparseDirectSolver
    from .drift_diffusion_fem import FEMDriftDiffusionSystem
    from .drift_diffusion_tet import TetDriftDiffusionSystem
    if tetrahedra:
        across, system_class = np.arange(3) * spacing, TetDriftDiffusionSystem
        mesh = structured_box_mesh(np.arange(columns + 1) * spacing, across, across)
    else:
        mesh, system_class = _triangle_mesh(columns, 2, spacing), FEMDriftDiffusionSystem
    system = system_class(mesh, _label, tolerance=1e-10, max_newton_iterations=100,
                          linear_solver=SparseDirectSolver(back_end='scipy_splu', backend='cpu'))
    count, layer = mesh.n_elements, np.floor(mesh.centroids()[:, 0] / spacing).astype(np.int64)
    system.add_doping(np.full(count, _DONORS), np.zeros(count))
    system.add_contact('ideal', layer == 0, 0.0)
    system.add_contact('slow', layer == columns - 1, 0.0)
    system.set_contact_recombination(1, velocity_n, velocity_p)
    materials = {name: np.full(count, value) for name, value in (
        ('eps_dc_xx', 11.7), ('eps_dc_yy', 11.7), ('eps_dc_zz', 11.7), ('n_intrinsic', 1e16), ('mobility_n', 0.135),
        ('mobility_p', _MOBILITY_P), ('lifetime_n', 1.0), ('lifetime_p', 1.0), ('radiative_recombination', 0.0))}
    system.set_inputs(materials, np.full(count, _LIGHT), _VT)
    return system, (2.0 * spacing) ** (2 if tetrahedra else 1)


def _check_contact_velocity(results_by_name):
    """See the case description."""
    from .drift_diffusion import COMPONENTS
    errors, tolerances = {}, {}
    thickness, columns, velocity = 2e-6, 20, 620.0   # velocity ~ D / thickness: half of the limit by diffusion
    diffusion = _MOBILITY_P * _VT
    for name, tetrahedra in (('triangles', False), ('tetrahedra', True)):
        spacing = thickness / columns
        generated = ELEMENTARY_CHARGE * _LIGHT * thickness
        for speed in (0.0, velocity):
            system, area = _lit_slab(tetrahedra, columns + 2, spacing, None, speed)
            system.solve()
            lost = -system.contact_currents(1)[1] / area
            expected = 0.5 * generated * speed * thickness / (diffusion + speed * thickness)
            errors[f'{name}_{speed:g}'] = abs(lost - expected) / generated
            tolerances[f'{name}_{speed:g}'] = 3e-3 if speed else 1e-9
        system, _ = _lit_slab(tetrahedra, 4, 2e-9, 2e4, 1e5)
        sites = np.arange(system.n_cells)
        state = np.stack([system.u_equilibrium + np.sin(1.3 * sites),
                          system.n_equilibrium / system.scale * np.exp(np.cos(2.1 * sites)),
                          np.maximum(system.p_equilibrium / system.scale, 1e-6) * np.exp(np.sin(0.7 * sites))], axis=1)
        generation, pinned = system.generation / system.scale, system.pinned.ravel()
        _, values = system._coupled_system(state, generation)

        def residual(flat):
            return system._coupled_system(flat.reshape(-1, COMPONENTS), generation, jacobian=False)[0].ravel()

        errors[f'jacobian_{name}'], _ = _difference_error(
            _dense(system, values, system.newton_layout, COMPONENTS, pinned), residual, state, pinned,
            np.tile([False, True, True], system.n_cells))
        tolerances[f'jacobian_{name}'] = 1e-5
    return _scaled(errors, tolerances)


def _check_illumination(results_by_name):
    """See the case description."""
    from .illumination import (AM15G, TRANSPARENT, Optics, column_generation, element_generation, library_curve,
                               mean_exponential, spectrum)
    errors, tolerances = {}, {}
    # triangle and tetrahedron with two equal corners: closed forms of the mean of exp(-t)
    for size in (1e-4, 0.5, 2.0, 50.0):
        triangle = (2.0 * (size - 1.0 + math.exp(-size)) / size ** 2 if size > 0.1
                    else 1.0 - size / 3.0 + size ** 2 / 12.0)
        errors[f'triangle_{size:g}'] = abs(float(mean_exponential([[0.0, size, 0.0]])[0]) / triangle - 1.0)
        tolerances[f'triangle_{size:g}'] = 1e-12
    curve = library_curve('silicon')
    light = spectrum(AM15G, [curve])
    count, thickness = light.wavelength.size, 5e-6
    optics = Optics(light, np.full(count, 0.9), 0.8, 0.5, np.ones(count))
    errors['am15g_power'], tolerances['am15g_power'] = abs(light.incident_power / 1000.37 - 1.0), 1e-5
    widths = thickness / 200.0 * np.ones(200)
    cells, absorbed = column_generation(np.zeros((200, 1), dtype=np.int64), widths, np.ones(1), [curve], optics)
    # power balance of one wavelength; pairs of every cell against the pairs booked from the whole depth
    errors['pairs'], tolerances['pairs'] = abs(float(cells[:, 0] @ widths) / absorbed.pairs - 1.0), 1e-10
    alpha = curve.alpha(light.wavelength)
    down = 0.9 / (1.0 - 0.4 * np.exp(-2.0 * alpha * thickness))
    share = down * -np.expm1(-alpha * thickness) * (1.0 + 0.8 * np.exp(-alpha * thickness))
    power = (absorbed.reflected + absorbed.transmitted + float(np.sum(share * light.power))) / light.incident_power
    errors['power'], tolerances['power'] = abs(power - 1.0), 1e-10
    # a transparent gap changes nothing behind it
    media = np.zeros((201, 1), dtype=np.int64)
    media[70] = TRANSPARENT
    gapped, _ = column_generation(media, np.insert(widths, 70, 1e-6), np.ones(1), [curve], optics)
    errors['gap'] = float(np.max(np.abs(np.delete(gapped[:, 0], 70) / cells[:, 0] - 1.0)))
    tolerances['gap'] = 1e-10
    # two triangles (corner depths a, a, b and a, b, b) and six tetrahedra fill a layer: their means are the layer's
    edges = np.linspace(0.0, thickness, 21)
    layers = np.sum(cells[:, 0].reshape(20, 10), axis=1) / 10.0
    low, high = edges[:-1], edges[1:]
    triangles = np.concatenate([np.stack([low, low, high], axis=1), np.stack([low, high, high], axis=1)])
    tetrahedra = np.concatenate([np.stack([low, *middle, high], axis=1)
                                 for middle in ((low, low), (low, high), (high, high))])
    for name, corners, weights in (('triangles', triangles, (0.5, 0.5)),
                                   ('tetrahedra', tetrahedra, (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0))):
        rates, _ = element_generation(corners, thickness, curve, optics)
        mean = np.asarray(weights) @ rates.reshape(len(weights), -1)
        errors[f'layers_{name}'] = float(np.max(np.abs(mean / layers - 1.0)))
        tolerances[f'layers_{name}'] = 1e-9
    return _scaled(errors, tolerances)


SOLAR_CELL_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_contact_velocity_elements',
        label='Drift-diffusion: contact recombination velocity on triangles and tetrahedra',
        description=('An evenly lit n-type slab (2 um, 20 layers) between an ideal contact and one with the hole '
                     'recombination velocity S: hole current of that contact against q G W (S W / 2) / (D + S W) at S = '
                     '620 m/s (3e-3 of the light) and 0 (1e-9); the coupled Jacobian of a 4-layer slab with both '
                     'velocities against central differences (1e-5). The largest error over its own tolerance, mapped '
                     'onto 1e-9.'),
        specs=lambda: {}, check=_check_contact_velocity),
    SelfTestCase(
        name='semiconductor_illumination_elements',
        label='Drift-diffusion: absorbed sunlight in cells, triangles and tetrahedra',
        description=('illumination: the mean of exp(-t) over a triangle against its closed form (1e-12), AM1.5G '
                     '1000.37 W/m^2 (1e-5), and 5 um silicon between mirrors: pairs and power balance (1e-10), a '
                     'transparent gap (1e-10), and the means of the triangles and tetrahedra of a layer against the '
                     'tensor cells (1e-9). The largest error over its own tolerance, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_illumination),
)
