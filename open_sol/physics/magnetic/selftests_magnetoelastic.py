"""Self-tests of the magneto-elastic couplings from every magnetic source type and mesh kind they list: the Maxwell
force (magnetic_solid_maxwell_force / _3d) on an iron layer in a uniform field against the interface pressure, the
magnetostrictive free strain (magnetic_solid_magnetostriction) of an unconstrained magnetised body, and the Villari
permeability shift (solid_magnetic_stress_permeability) under uniaxial stress; registered by
coupling/definitions_magnetoelastic. Every field is uniform (exact in every discretisation), so the references are
closed forms: static T = H B - 1/2 (H . B) I, time-harmonic its time average 1/4 Re(H B*) along the field, transient
the DC drive at the last step."""
import numpy as np

from ...core.constants import MU0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value, max_relative_error, with_exact_cg
from ...model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec,
                           MeshSpec, ModelSpec, PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests import _IRON_PERMEABILITY, _IRON_SATURATION, _NONLINEAR_SETTINGS, _curve_field

# = the physics / coupling type names (coupling.definitions_magnetoelastic, physics definitions; not imported here)
MAXWELL_COUPLING = 'magnetic_solid_maxwell_force'
MAXWELL_3D_COUPLING = 'magnetic_solid_maxwell_force_3d'
MAGNETOSTRICTION_COUPLING = 'magnetic_solid_magnetostriction'
VILLARI_COUPLING = 'solid_magnetic_stress_permeability'
SOLID_TYPE = 'solid_mechanics'
SOLID_3D_TYPE = 'solid_mechanics_3d'
_MAGNETOSTATICS, _AC, _TRANSIENT = 'magnetostatics', 'magnetic_fields_ac', 'magnetic_fields_transient'
_MAGNETOSTATICS_3D, _AC_3D, _TRANSIENT_3D = 'magnetostatics_3d', 'magnetic_fields_ac_3d', 'magnetic_fields_transient_3d'
_MAGNETIC, _SOLID = 'magnetic', 'solid'
_AXES = 'xyz'
_ELASTIC = {'youngs_modulus': 2e11, 'poisson_ratio': 0.3}
_FREQUENCY = 50.0                          # Hz of the time-harmonic runs (no conductor: the static field)
_STEP, _DURATION = 1e-3, 2e-3              # s: two transient steps of a constant (DC) drive
_SATURATING_B = 1.5                        # T: the J_s iron of selftests (mu_dc 1000, J_s 1 T) well into saturation
_LOSSY = (100.0, 50.0)                     # mu_dc, mu_dc_loss of the lossy linear iron (time-harmonic runs)
_MAGNET = (1.05, 1.0)                      # mu_dc, remanence [T] of the magnet (along the field)
_FEM_NONLINEAR = {'nonlinear_tolerance': 1e-9, 'nonlinear_max_iterations': 50}
_TRANSIENT_NONLINEAR = {'nonlinear_tolerance': 1e-10, 'nonlinear_max_iterations': 100}
_QUIET_GAUGE = 1e-9                        # gauge_regularization of the 3D A formulations
# float32 B / H / force storage (~1e-7) and the solves (pcg 1e-12, direct); the 3D A formulations carry the gauge
# regularisation and the nonlinear tolerance besides
_TOLERANCE = 1e-4
_TOLERANCE_3D_A = 1e-3


# ---- closed forms ----
def _magnet_field(flux_density):
    """H [A/m] in the magnet at B along the remanence: (B - B_r) / (mu0 mu) (float32 material values)."""
    mu, remanence = (float(float32_value(value)) for value in _MAGNET)
    return (flux_density - remanence) / (MU0 * mu)


def _lossy_field(flux_density):
    """Complex peak H [A/m] of the lossy iron at the real peak B: B / (mu0 (mu - j mu'')) (float32 material values)."""
    mu, loss = (float(float32_value(value)) for value in _LOSSY)
    return flux_density / (MU0 * complex(mu, -loss))


def _normal_stress(flux_density, field, harmonic):
    """T_nn [Pa] of B normal to a face: 1/2 H B (time-harmonic peak phasors: the time average 1/4 Re(H B*))."""
    return (0.25 if harmonic else 0.5) * float(np.real(field)) * flux_density


def _normal_pressure(flux_density, iron_field, harmonic):
    """p = T_nn(air) - T_nn(iron) [Pa], the pull of the field on the iron face toward the air."""
    return (_normal_stress(flux_density, flux_density / MU0, harmonic)
            - _normal_stress(flux_density, iron_field, harmonic))


def _tangential_pressure(applied, permeability):
    """p = T_nn(air) - T_nn(iron) [Pa] with T_nn = -1/2 H . B and H = applied / mu0 tangential on both sides:
    1/2 mu0 H^2 (mu - 1)."""
    field = applied / MU0
    return 0.5 * MU0 * field ** 2 * (float(float32_value(permeability)) - 1.0)


def _relative_magnetisation(kind, flux_density):
    """m = M / Ms of the saturating iron or the magnet at B along the field: (B - mu0 H(B)) / J_s of the coupling."""
    return (flux_density - MU0 * _iron_field(kind, flux_density)) / _POLARIZATION


# ---- spec helpers ----
def _iron_properties(kind):
    """Magnetic properties of the iron runs ('saturating', 'lossy', 'magnet_<axis>', 'linear_<mu>') + elasticity."""
    if kind == 'saturating':
        magnetic = {'mu_dc': _IRON_PERMEABILITY, 'saturation_polarization': _IRON_SATURATION}
    elif kind == 'lossy':
        magnetic = {'mu_dc': _LOSSY[0], 'mu_dc_loss': _LOSSY[1]}
    elif kind.startswith('magnet_'):
        magnetic = {'mu_dc': _MAGNET[0], f'remanence_{kind[-1]}': _MAGNET[1]}
    else:
        magnetic = {'mu_dc': float(kind.split('_')[1])}
    return {**magnetic, **_ELASTIC}


def _applied(axis, value, dims, transient):
    """external_field params: value along `axis`, 0 on the others (a constant DC waveform for the transient types)."""
    params = {f'B_{name}': (value if name == axis else 0.0) for name in _AXES[:dims]}
    if transient:
        params.update({'waveform': 'constant', 'frequency': 0.0, 'phase': 0.0})
    return FeatureSpec('applied', 'external_field', ['all'], params)


def _model(title, size, geometry, materials, physics, couplings, mesh_kind, cell, transient, derived_values):
    """Two-physics model: mesh_kind None = the tensor grid (default backend, exact pcg), else uniform triangles /
    builtin Kuhn tetrahedra on the cpu backend; time-dependent (two steps) when transient."""
    domain = DomainSpec(size_x=size[0], size_y=size[1], **({'size_z': size[2]} if len(size) == 3 else {}))
    study = (StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _DURATION}) if transient
             else StudySpec(type=STATIONARY_STUDY))
    if mesh_kind is None:
        return with_exact_cg(ModelSpec(
            title=title, domain=domain, geometry=list(geometry), materials=list(materials), physics=list(physics),
            couplings=list(couplings), mesh=MeshSpec(mode='uniform', dx=cell), study=study,
            derived_values=list(derived_values)))
    mesh = (MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=cell) if mesh_kind == TRIANGLE_MESH
            else MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=cell, mesher='builtin'))
    return ModelSpec(title=title, domain=domain, geometry=list(geometry), materials=list(materials),
                     physics=list(physics), couplings=list(couplings), meshes=[mesh],
                     solver_defaults=SolverDefaultsSpec(backend='cpu'), study=study,
                     derived_values=list(derived_values))


def _magnetic_settings(type_name, kind, axisymmetric, tensor=False):
    """Settings of the magnetic physics: frequency, time step, nonlinear settings (the tensor grid: those of the
    selftests saturating cases), the FEM 3D discretisation and gauge."""
    settings = {}
    if axisymmetric:
        settings['geometry'] = 'axisymmetric'
    if type_name in (_AC, _AC_3D):
        settings['frequency'] = _FREQUENCY
    if type_name in (_TRANSIENT, _TRANSIENT_3D):
        settings['time_step'] = _STEP
    if type_name in (_MAGNETOSTATICS_3D, _AC_3D, _TRANSIENT_3D) and not tensor:
        settings['discretization'] = 'linear'
    if type_name in (_AC_3D, _TRANSIENT_3D):
        settings['gauge_regularization'] = _QUIET_GAUGE
    if kind == 'saturating' and tensor:
        settings.update(_NONLINEAR_SETTINGS)
    elif kind == 'saturating':
        settings.update({_MAGNETOSTATICS: _FEM_NONLINEAR, _TRANSIENT: _TRANSIENT_NONLINEAR,
                         _TRANSIENT_3D: _TRANSIENT_NONLINEAR}.get(type_name, {}))
    return settings


# ---- Maxwell force: an iron layer across the window in a uniform field ----
# Tensor grid: the layer inside the window (cells _TENSOR_IRON along x); the held ring (B = H = 0) and its neighbours
# are left out of the comparison. FEM: the layer touches the far face along the field (its outer face carries the iron
# stress), so the mean force density over it is (T_nn(iron) - T_nn(air)) / thickness = -p / h.
_TENSOR_CELL = 1e-5
_TENSOR_CELLS_2D, _TENSOR_CELLS_3D = (24, 8), (16, 6, 6)
_TENSOR_IRON_2D, _TENSOR_IRON_3D = (8, 16), (6, 10)      # [first, stop) iron columns along x
_TENSOR_TANGENTIAL = 0.01                                 # T: applied B_y of the 3D tensor run (H = B / mu0 along y)
_TENSOR_LINEAR_MU = 50.0
_FEM_2D_SIZE, _FEM_2D_CELL, _FEM_2D_IRON = (4e-4, 2e-4), 5e-5, 2.5e-4   # m; iron from 0.25 mm to the far face
_FEM_3D_SIZE, _FEM_3D_CELL, _FEM_3D_IRON = (1e-3, 5e-4, 5e-4), 2.5e-4, 5e-4   # m; Kuhn cubes, iron x >= 0.5 mm
_NORMAL_FIELD = {'saturating': _SATURATING_B, 'lossy': 1.0, 'magnet_x': 0.5, 'magnet_y': 0.5}   # T, along the field

# run: (magnetic type, iron kind, field axis, axisymmetric, harmonic)
_TENSOR_RUNS = {'magnetostatics_2d': (_MAGNETOSTATICS, 'saturating', 'x', False, False),
                'ac_2d': (_AC, 'lossy', 'x', False, True),
                'magnetostatics_3d': (_MAGNETOSTATICS_3D, f'linear_{_TENSOR_LINEAR_MU:g}', 'y', False, False)}
_TRIANGLE_RUNS = {'magnetostatics_planar': (_MAGNETOSTATICS, 'magnet_x', 'x', False, False),
                  'magnetostatics_axisymmetric': (_MAGNETOSTATICS, 'saturating', 'y', True, False),
                  'ac_planar': (_AC, 'lossy', 'x', False, True),
                  'transient_planar': (_TRANSIENT, 'saturating', 'x', False, False),
                  'transient_axisymmetric': (_TRANSIENT, 'magnet_y', 'y', True, False)}
_TETRAHEDRA_RUNS = {'magnetostatics_3d': (_MAGNETOSTATICS_3D, f'linear_{_TENSOR_LINEAR_MU:g}', 'y', False, False),
                    'ac_3d': (_AC_3D, 'lossy', 'x', False, True),
                    'transient_3d': (_TRANSIENT_3D, 'saturating', 'x', False, False)}


def _iron_field(kind, flux_density):
    """H [A/m] (complex for 'lossy') of the iron kind at B along the field."""
    if kind == 'saturating':
        return _curve_field(flux_density)
    if kind == 'lossy':
        return _lossy_field(flux_density)
    return _magnet_field(flux_density)


def _run_pressure(run_table, run):
    """(p [Pa], field axis) of a run: the normal-field pull of _normal_pressure, or the 3D magnetostatics tangential
    field (scalar potential: the applied B / mu0 held, so H is uniform)."""
    type_name, kind, axis, _, harmonic = run_table[run]
    if type_name == _MAGNETOSTATICS_3D:
        return _tangential_pressure(_TENSOR_TANGENTIAL, _TENSOR_LINEAR_MU), 'x'
    flux_density = _NORMAL_FIELD[kind]
    return _normal_pressure(flux_density, _iron_field(kind, flux_density), harmonic), axis


def _maxwell_physics(type_name, kind, axis, axisymmetric, dims, supports, tensor=False):
    applied = _TENSOR_TANGENTIAL if type_name == _MAGNETOSTATICS_3D else _NORMAL_FIELD[kind]
    transient = type_name in (_TRANSIENT, _TRANSIENT_3D)
    magnetic = PhysicsSpec(_MAGNETIC, type_name, settings=_magnetic_settings(type_name, kind, axisymmetric, tensor),
                           features=[_applied(axis, applied, dims, transient)])
    solid_settings = {'geometry': 'axisymmetric'} if axisymmetric else {}
    solid = PhysicsSpec(_SOLID, SOLID_3D_TYPE if dims == 3 else SOLID_TYPE, settings=solid_settings,
                        features=[FeatureSpec('clamp', 'fixed', list(supports))])
    coupling = CouplingSpec('maxwell', MAXWELL_3D_COUPLING if dims == 3 else MAXWELL_COUPLING, _MAGNETIC, _SOLID)
    return [magnetic, solid], [coupling], transient


def _materials(kind, iron_selection):
    """Background 'body' (vacuum, elastic) and the iron on its selection."""
    return [MaterialSpec('body', properties=dict(_ELASTIC), selection=['all']),
            MaterialSpec('iron', properties=_iron_properties(kind), selection=list(iron_selection))]


def _tensor_specs():
    specs = {}
    for run, (type_name, kind, axis, axisymmetric, _) in _TENSOR_RUNS.items():
        dims = 3 if type_name == _MAGNETOSTATICS_3D else 2
        cells, (first, stop) = ((_TENSOR_CELLS_3D, _TENSOR_IRON_3D) if dims == 3 else (_TENSOR_CELLS_2D,
                                                                                       _TENSOR_IRON_2D))
        size = tuple(count * _TENSOR_CELL for count in cells)
        corners = {'x0': first * _TENSOR_CELL, 'x1': stop * _TENSOR_CELL, 'y0': 0.0, 'y1': size[1]}
        if dims == 3:
            corners.update(z0=0.0, z1=size[2])
            iron = GeometrySpec('iron', 'box', {key: corners[key] for key in ('x0', 'y0', 'z0', 'x1', 'y1', 'z1')})
        else:
            iron = GeometrySpec('iron', 'rectangle', corners)
        faces = [f'{name}_{side}' for name in _AXES[:dims] for side in ('lo', 'hi')]
        physics, couplings, transient = _maxwell_physics(type_name, kind, axis, axisymmetric, dims, faces, True)
        specs[run] = _model(f'Self-test: Maxwell force on an iron layer ({type_name}, tensor grid)', size, [iron],
                            _materials(kind, ['iron']), physics, couplings, None, _TENSOR_CELL, transient, ())
    return specs


def _fem_specs(run_table, mesh_kind):
    """Iron touching the far face along the field; derived mean force densities over it."""
    specs = {}
    for run, (type_name, kind, axis, axisymmetric, _) in run_table.items():
        dims = 3 if mesh_kind == TETRAHEDRON_MESH else 2
        if dims == 3:
            size, cell, start = _FEM_3D_SIZE, _FEM_3D_CELL, _FEM_3D_IRON
            iron = GeometrySpec('iron', 'box', {'x0': start, 'y0': 0.0, 'z0': 0.0, 'x1': size[0], 'y1': size[1],
                                                'z1': size[2]})
        else:
            size = _FEM_2D_SIZE[::-1] if axisymmetric else _FEM_2D_SIZE
            cell, start = _FEM_2D_CELL, _FEM_2D_IRON
            corners = ({'x0': 0.0, 'y0': start, 'x1': size[0], 'y1': size[1]} if axisymmetric
                       else {'x0': start, 'y0': 0.0, 'x1': size[0], 'y1': size[1]})
            iron = GeometrySpec('iron', 'rectangle', corners)
        faces = [f'{name}_{side}' for name in _AXES[:dims] for side in ('lo', 'hi')
                 if not (axisymmetric and name == 'x' and side == 'lo')]   # the axis takes no support
        physics, couplings, transient = _maxwell_physics(type_name, kind, axis, axisymmetric, dims, faces)
        derived = [DerivedValueSpec(f'mean_f_{name}', f'{_SOLID}_body_force_{name}', ['iron'], 'mean')
                   for name in _AXES[:dims]]
        specs[run] = _model(f'Self-test: Maxwell force on an iron layer ({type_name}, {mesh_kind})', size, [iron],
                            _materials(kind, ['iron']), physics, couplings, mesh_kind, cell, transient, derived)
    return specs


def _tolerance(type_name):
    return _TOLERANCE_3D_A if type_name in (_AC_3D, _TRANSIENT_3D) else _TOLERANCE


def _check_tensor(results_by_name):
    """Per cell (two cells clear of the held ring): f = -p / dx in the first iron column, +p / dx in the last, 0
    elsewhere and across the field."""
    checks = SubChecks()
    for run, results in results_by_name.items():
        type_name = _TENSOR_RUNS[run][0]
        dims = 3 if type_name == _MAGNETOSTATICS_3D else 2
        cells, (first, stop) = ((_TENSOR_CELLS_3D, _TENSOR_IRON_3D) if dims == 3 else (_TENSOR_CELLS_2D,
                                                                                       _TENSOR_IRON_2D))
        pressure, _ = _run_pressure(_TENSOR_RUNS, run)
        scale = abs(pressure) / _TENSOR_CELL
        inner = (slice(2, -2),) * dims
        for index, name in enumerate(_AXES[:dims]):
            key = f'{_SOLID}.body_force_{name}'
            values = np.asarray((results.volume(key) if dims == 3 else results.field(key)).values, dtype=np.float64)
            if values.shape != cells:
                raise ValueError(f'{run}: {key} has the window shape {values.shape}, expected {cells}')
            expected = np.zeros(cells)
            if index == 0:
                expected[first] = -pressure / _TENSOR_CELL
                expected[stop - 1] = pressure / _TENSOR_CELL
            checks.add_error(f'{run}_f_{name}', max_relative_error(values[inner], expected[inner], scale),
                             _tolerance(type_name), pressure_Pa=pressure)
    return checks.result()


def _check_fem(run_table):
    def check(results_by_name):
        """Mean force density over the iron = -p / h along the field (h its thickness), 0 across it (axisymmetric:
        f_z only; the hoop term moves f_r)."""
        checks = SubChecks()
        for run, results in results_by_name.items():
            type_name, _, _, axisymmetric, _ = run_table[run]
            dims = 3 if type_name in (_MAGNETOSTATICS_3D, _AC_3D, _TRANSIENT_3D) else 2
            pressure, axis = _run_pressure(run_table, run)
            thickness = (_FEM_3D_SIZE[0] - _FEM_3D_IRON) if dims == 3 else (_FEM_2D_SIZE[0] - _FEM_2D_IRON)
            scale = abs(pressure) / thickness
            derived = results.summary()['derived']
            for name in _AXES[:dims]:
                if axisymmetric and name == 'x':
                    continue
                expected = -pressure / thickness if name == axis else 0.0
                value = float(derived[f'mean_f_{name}'])
                checks.add_error(f'{run}_f_{name}', abs(value - expected) / scale, _tolerance(type_name), value=value,
                                 expected=expected)
        return checks.result()
    return check


# ---- magnetostriction: free strain of an unconstrained magnetised body ----
# The whole window magnetised uniformly along x (axisymmetric: z), rollers on the lo faces: the solid relaxes the
# initial stress -C eps_ms into the free strain eps_ms = 3/2 lambda_s (m m - m^2 / 3 I), m = M / Ms: lambda_s m^2 along
# the field, -lambda_s m^2 / 2 across (2D planar: plane stress, so the in-plane strain is eps_ms itself).
_LAMBDA, _POLARIZATION = 1e-3, 1.0         # lambda_s, J_s [T] of the coupling
_STRICTION_MU = 101.0                      # M = B / mu0 (1 - 1 / 101) = 0.5 / mu0 at B = 0.505 T: m = 0.5
_STRICTION_B = 0.505                       # T
# run: (magnetic type, iron kind, axisymmetric, applied B, m^2 (time-harmonic: the average 1/2 |m|^2; None: from the
# material's own law, _relative_magnetisation))
_STRICTION_RUNS = {
    'magnetostatics_planar': (_MAGNETOSTATICS, 'magnet_x', False, _MAGNET[1] / 2, None),   # H < 0: m = 0.976
    'magnetostatics_axisymmetric': (_MAGNETOSTATICS, f'linear_{_STRICTION_MU:g}', True, _STRICTION_B, 0.25),
    'ac_planar': (_AC, f'linear_{_STRICTION_MU:g}', False, _STRICTION_B, 0.125),
    'transient_planar': (_TRANSIENT, 'saturating', False, _SATURATING_B, None),           # m of the J_s curve
    # scalar potential: the applied B / mu0 is H, so B = 101 x 0.005 T = 0.505 T inside
    'magnetostatics_3d': (_MAGNETOSTATICS_3D, f'linear_{_STRICTION_MU:g}', False, _STRICTION_B / _STRICTION_MU, 0.25),
    'ac_3d': (_AC_3D, f'linear_{_STRICTION_MU:g}', False, _STRICTION_B, 0.125),
    'transient_3d': (_TRANSIENT_3D, f'linear_{_STRICTION_MU:g}', False, _STRICTION_B, 0.25)}


def _striction_specs():
    specs = {}
    for run, (type_name, kind, axisymmetric, applied, _) in _STRICTION_RUNS.items():
        dims = 3 if type_name in (_MAGNETOSTATICS_3D, _AC_3D, _TRANSIENT_3D) else 2
        axis = 'y' if axisymmetric else 'x'
        transient = type_name in (_TRANSIENT, _TRANSIENT_3D)
        if dims == 3:
            size, cell, mesh_kind = _FEM_3D_SIZE, _FEM_3D_CELL, TETRAHEDRON_MESH
            solid_settings = {}
        else:
            size, cell, mesh_kind = _FEM_2D_SIZE, _FEM_2D_CELL, TRIANGLE_MESH
            solid_settings = {'geometry': 'axisymmetric'} if axisymmetric else {'out_of_plane': 'plane_stress'}
        rollers = [f'{name}_lo' for name in _AXES[:dims] if not (axisymmetric and name == 'x')]
        physics = [PhysicsSpec(_MAGNETIC, type_name, settings=_magnetic_settings(type_name, kind, axisymmetric),
                               features=[_applied(axis, applied, dims, transient)]),
                   PhysicsSpec(_SOLID, SOLID_3D_TYPE if dims == 3 else SOLID_TYPE, settings=solid_settings,
                               features=[FeatureSpec(f'roller_{face}', 'roller', [face]) for face in rollers])]
        coupling = CouplingSpec('magnetostriction', MAGNETOSTRICTION_COUPLING, _MAGNETIC, _SOLID,
                                params={'magnetostriction': _LAMBDA, 'saturation_polarization': _POLARIZATION})
        derived = [DerivedValueSpec(f'mean_strain_{name}{name}', f'{_SOLID}_strain_{name}{name}', ['all'], 'mean')
                   for name in _AXES[:dims]]
        specs[run] = _model(f'Self-test: magnetostrictive free strain ({type_name}, {mesh_kind})', size, [],
                            [MaterialSpec('core', properties=_iron_properties(kind), selection=['all'])],
                            physics, [coupling], mesh_kind, cell, transient, derived)
    return specs


def _check_striction(results_by_name):
    """Mean strain_ii = lambda_s m^2 along the field and -lambda_s m^2 / 2 across, relative to lambda_s m^2."""
    checks = SubChecks()
    for run, results in results_by_name.items():
        type_name, kind, axisymmetric, applied, squared = _STRICTION_RUNS[run]
        squared = _relative_magnetisation(kind, applied) ** 2 if squared is None else squared
        dims = 3 if type_name in (_MAGNETOSTATICS_3D, _AC_3D, _TRANSIENT_3D) else 2
        axis = 'y' if axisymmetric else 'x'
        along = _LAMBDA * squared
        derived = results.summary()['derived']
        for name in _AXES[:dims]:
            expected = along if name == axis else -0.5 * along
            value = float(derived[f'mean_strain_{name}{name}'])
            checks.add_error(f'{run}_strain_{name}{name}', abs(value - expected) / along, _tolerance(type_name),
                             value=value, expected=expected)
    return checks.result()


# ---- Villari: permeability under uniaxial stress ----
# Plane-stress plate (rollers x_lo / y_lo, traction s on x_hi): sigma_xx = s, so sigma' = (2 s / 3, -s / 3, -s / 3);
# a uniform applied B along (1, 1) gives H_i = B_i / (mu0 mu_ii) with mu_ii = 1 + chi0 / (1 - 3 chi0 lambda_s sigma'_ii
# mu0 / J_s^2).
_VILLARI_MU, _VILLARI_LAMBDA, _VILLARI_STRESS, _VILLARI_B = 101.0, 2e-4, 2e6, 0.1   # -, -, Pa, T per component


def _villari_permeability(deviatoric):
    chi0 = float(float32_value(_VILLARI_MU)) - 1.0
    return 1.0 + chi0 / (1.0 - 3.0 * chi0 * _VILLARI_LAMBDA * deviatoric * MU0 / _POLARIZATION ** 2)


def _villari_specs():
    magnetic = PhysicsSpec(_MAGNETIC, _MAGNETOSTATICS, features=[
        FeatureSpec('applied', 'external_field', ['all'], {'B_x': _VILLARI_B, 'B_y': _VILLARI_B})])
    solid = PhysicsSpec(_SOLID, SOLID_TYPE, settings={'out_of_plane': 'plane_stress'}, features=[
        FeatureSpec('roller_x', 'roller', ['x_lo']), FeatureSpec('roller_y', 'roller', ['y_lo']),
        FeatureSpec('pull', 'boundary_load', ['x_hi'], {'t_x': _VILLARI_STRESS, 't_y': 0.0})])
    coupling = CouplingSpec('villari', VILLARI_COUPLING, _SOLID, _MAGNETIC,
                            params={'magnetostriction': _VILLARI_LAMBDA, 'saturation_polarization': _POLARIZATION})
    derived = [DerivedValueSpec(f'mean_{field}', f'{physics}_{field}', ['all'], 'mean')
               for physics, field in ((_MAGNETIC, 'H_x'), (_MAGNETIC, 'H_y'), (_SOLID, 'stress_xx'))]
    return {'run': _model('Self-test: Villari permeability under uniaxial stress (solid_mechanics -> magnetostatics)',
                          _FEM_2D_SIZE, [], [MaterialSpec('core', properties={'mu_dc': _VILLARI_MU, **_ELASTIC},
                                                          selection=['all'])],
                          [solid, magnetic], [coupling], TRIANGLE_MESH, _FEM_2D_CELL, False, derived)}


def _check_villari(results_by_name):
    """sigma_xx = s; H_x = B / (mu0 mu_xx(2 s / 3)), H_y = B / (mu0 mu_yy(-s / 3))."""
    derived = results_by_name['run'].summary()['derived']
    checks = SubChecks()
    checks.add_relative('stress_xx', derived['mean_stress_xx'], _VILLARI_STRESS, _TOLERANCE)
    permeability = {'x': _villari_permeability(2.0 * _VILLARI_STRESS / 3.0),
                    'y': _villari_permeability(-_VILLARI_STRESS / 3.0)}
    for axis, mu in permeability.items():
        checks.add_relative(f'H_{axis}', derived[f'mean_H_{axis}'], _VILLARI_B / (MU0 * mu), _TOLERANCE, mu_r=mu)
    shift = permeability['x'] / float(float32_value(_VILLARI_MU)) - 1.0
    return checks.result(relative_mu_shift_x=shift)


# ---- cases ----
def _run_list(run_table):
    return ', '.join(f'{run} ({entry[0]}, {entry[1]})' for run, entry in run_table.items())


_PRESSURE_TEXT = ('p = T_nn(air) - T_nn(iron), T_nn = 1/2 H B static / at the DC step of a transient, 1/4 Re(H B*) '
                  'time-harmonic (H of the iron from its own law: the J_s curve of selftests by bisection, the magnet '
                  '(B - B_r) / (mu0 mu), the lossy B / (mu0 (mu - j mu\'\'))); the tangential 3D magnetostatics run '
                  'p = 1/2 mu0 H^2 (mu - 1)')

MAGNETOELASTIC_CASES = (
    SelfTestCase(
        name='magnet_maxwell_force_tensor',
        label='Maxwell force on an iron layer (tensor grids)',
        description=('magnetic_solid_maxwell_force / _3d on the tensor grid from ' + _run_list(_TENSOR_RUNS) + ': an '
                     'iron layer across the window in a uniform external field (2D normal B_x, 3D tangential B_y '
                     f'= {_TENSOR_TANGENTIAL:g} T), the solid clamped. Per cell two clear of the held ring: f_x = '
                     '-p / dx in the first iron column, +p / dx in the last, 0 elsewhere and across, with '
                     + _PRESSURE_TEXT + f'. Tolerance {_TOLERANCE:g} of p / dx (float32 fields).'),
        specs=_tensor_specs, check=_check_tensor),
    SelfTestCase(
        name='magnet_maxwell_force_triangles',
        label='Maxwell force on an iron face (triangle meshes, every 2D source)',
        description=('magnetic_solid_maxwell_force on uniform triangles from ' + _run_list(_TRIANGLE_RUNS) + ': '
                     'iron (or magnet) from 0.25 mm to the far face along a uniform normal external field (planar '
                     'B_x; axisymmetric B_z, the layer at the top), the solid clamped. The mean force density over '
                     'the iron is -p / h (h = 0.15 mm), 0 across the field (planar), with ' + _PRESSURE_TEXT + '. '
                     f'Tolerance {_TOLERANCE:g} of p / h.'),
        specs=lambda: _fem_specs(_TRIANGLE_RUNS, TRIANGLE_MESH), check=_check_fem(_TRIANGLE_RUNS)),
    SelfTestCase(
        name='magnet_maxwell_force_tetrahedra',
        label='Maxwell force on an iron face (tetrahedra, every 3D source)',
        description=('magnetic_solid_maxwell_force_3d on builtin Kuhn tetrahedra from ' + _run_list(_TETRAHEDRA_RUNS)
                     + ': iron from x = 0.5 mm to the far face, uniform external field (magnetostatics_3d '
                     f'tangential B_y = {_TENSOR_TANGENTIAL:g} T, the A formulations normal B_x), the solid clamped. '
                     'Mean force density over the iron -p / h along x (h = 0.5 mm), 0 along y and z, with '
                     + _PRESSURE_TEXT + f'. Tolerance {_TOLERANCE:g} (magnetostatics_3d), {_TOLERANCE_3D_A:g} '
                     '(the gauge-regularised A formulations).'),
        specs=lambda: _fem_specs(_TETRAHEDRA_RUNS, TETRAHEDRON_MESH), check=_check_fem(_TETRAHEDRA_RUNS)),
    SelfTestCase(
        name='magnet_magnetostriction_free_strain',
        label='Magnetostrictive free strain from every source',
        description=('magnetic_solid_magnetostriction (lambda_s = 1e-3, J_s = 1 T) from ' + _run_list(_STRICTION_RUNS)
                     + ': the whole window magnetised uniformly along x (axisymmetric z) on rollers at the lo faces '
                     '(2D planar plane stress). Mean strain lambda_s m^2 along the field, -lambda_s m^2 / 2 across: '
                     'm = 0.5 (mu 101 at 0.505 T, magnetostatics_3d at H = 0.005 T / mu0), the time-harmonic average '
                     'm^2 = 0.125, the magnet (B_r 1 T, mu 1.05) at 0.5 T and the transient J_s iron at 1.5 T '
                     'm = (B - mu0 H(B)) / J_s of their own law. '
                     f'Tolerance {_TOLERANCE:g} of lambda_s m^2 ({_TOLERANCE_3D_A:g} for the 3D A formulations).'),
        specs=_striction_specs, check=_check_striction),
    SelfTestCase(
        name='magnet_villari_permeability',
        label='Villari permeability shift under uniaxial stress',
        description=('solid_magnetic_stress_permeability (lambda_s = 2e-4, J_s = 1 T) on uniform triangles: a '
                     f'plane-stress plate (mu_dc {_VILLARI_MU:g}) on rollers pulled by s = {_VILLARI_STRESS:g} Pa on '
                     f'x_hi, magnetostatics in a uniform B = ({_VILLARI_B:g}, {_VILLARI_B:g}) T. Means: stress_xx = '
                     's, H_i = B_i / (mu0 mu_ii) with chi_ii = chi0 / (1 - 3 chi0 lambda_s sigma\'_ii mu0 / J_s^2), '
                     'sigma\' = (2 s / 3, -s / 3) (mu_xx 112.2, mu_yy 96.2). Tolerance '
                     f'{_TOLERANCE:g} relative (float32 mu_dc and fields).'),
        specs=_villari_specs, check=_check_villari),
)
