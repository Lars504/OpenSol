"""Model feature 'periodic_port' of em_fdfd_3d on tetrahedra (fem_floquet_ports3d.FloquetPort3D in the frequency_domain
study): params, apply, the diffraction-order result per wavelength (efficiencies, amplitudes and directions of every
propagating order, totals and loss), validation (twins of the build refusals) and the memory estimate;
definition_fdfd3d appends PERIODIC_PORT_FEATURES."""
import math

import numpy as np

from ...core.constants import C0, TETRAHEDRON_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT64_BYTES, MemoryEstimate
from ...model.schema import FREQUENCY_DOMAIN_STUDY, FeatureType, Issue, Param, feature_path, resolve_values
from ...solvers.sparse_direct import scipy_available
from ..em.definition_common import _refractive_index, object_result
from ..em.mode_methods import study_wavelengths
from .definition_fem_ports3d import _physics_settings
from .fem_floquet_ports3d import (CHUNK_ENTRIES, PERIODIC_AXES, PORT_FACE_TYPE, PORT_FACES, POLARIZATIONS,
                                  SMALL_LOSS, FloquetPort3D, incident_port, jones_amplitudes, order_tag)

PERIODIC_PORT = 'periodic_port'
ROLES = ('incident', 'incident_fixed_k', 'receiving')
INCIDENT_ROLES = ('incident', 'incident_fixed_k')
POLARIZATION_REPORTS = ('s_and_p', 'jones')
_ANGLES = (('role', ('incident',)),)
_JONES = (('polarization', ('jones',)),)
_ORDER_HELP = ("Orders are named x<m>_y<n> with a leading 'n' for a negative index (xn1_y0 = order (-1, 0)): k_t = "
               '(kx0 + 2 pi m / Lx, ky0 + 2 pi n / Ly).')

_PARAMS = (
    Param('face', 'choice', 'z_hi', label='Port face', choices=PORT_FACES,
          choice_labels=(('z_lo', 'Lower z face'), ('z_hi', 'Upper z face')),
          tip='Outer face of the unit cell the port lies on. Its boundary setting must be "Perfect magnetic wall"; the '
              'port replaces it. The x and y faces must be periodic.',
          help=f'Outer z face carrying the port; its bc_<face> must be {PORT_FACE_TYPE} (the port condition replaces '
               'that natural one) and bc_x_* / bc_y_* periodic (one cell of a lattice periodic in x and y; builtin '
               'tetrahedra mesh). The medium on the face must be homogeneous, isotropic and lossless (eps_r, mu_r '
               'of the adjacent elements: metal is refused, and so are differing media or a loss |Im| / Re above '
               f'{SMALL_LOSS:g} unless overridden (model_check); the port waves use the real parts of the medium '
               'covering most of the face): keep a layer of the cover / substrate between '
               'the structure and the port, thick enough for the omitted evanescent orders to decay.'),
    Param('role', 'choice', 'incident', label='Role', choices=ROLES,
          choice_labels=(('incident', 'Incident wave enters here (angles)'),
                         ('incident_fixed_k', 'Incident wave enters here (fixed Bloch wave vector)'),
                         ('receiving', 'Receives only')),
          tip='The incident port launches the plane wave whose diffraction is reported; a receiving port collects '
              'the orders leaving through its face. Exactly one port is incident: by its angles, kept at every '
              'wavelength, or by the fixed Bloch wave vector settings of the physics.',
          help='incident: this port launches the reported incidence at (theta, phi): at every study wavelength the '
               'Bloch wave vector of the periodic x / y faces is set to k_t = k0 n sin(theta) (cos phi, sin phi) of '
               "this port's medium (n), overriding bloch_kx / bloch_ky; incident_fixed_k: the same, but k_t = "
               '(bloch_kx, bloch_ky) of the physics settings at every wavelength (e.g. a band-structure k: the angle '
               'then follows the wavelength, and where the (0, 0) order decays in the port medium the efficiencies '
               'are NaN); receiving: it only measures. Exactly one enabled periodic_port per physics is incident. '
               "Every port carries two excitation columns (<label>:s, <label>:p; the receiving port's are solved "
               'too): the S matrix of two ports is the 4 x 4 zero-order polarisation matrix.'),
    Param('theta', 'float', 0.0, label='Polar angle', unit='deg', min=0.0, max=89.9, visible_if=_ANGLES,
          tip='Angle of the incident wave from the face normal, in degrees, measured in the medium at the port. 0 is '
              'normal incidence.',
          help='Polar angle of incidence from the inward normal of the port face, in the port medium (z_hi: the wave '
               'travels toward -z). Near a Rayleigh anomaly (an order grazing a port: |k_t| = k) the solve refuses '
               'the wavelength; shift it slightly.'),
    Param('phi', 'float', 0.0, label='Azimuth', unit='deg', visible_if=_ANGLES,
          tip='Direction of the incident wave around the face normal, in degrees from +x toward +y.',
          help='Azimuth of the plane of incidence, from +x toward +y (also the plane of incidence of orders with k_t = '
               '0: normal incidence s = E along +y at phi 0).'),
    Param('polarization', 'choice', 's_and_p', label='Reported polarisations', choices=POLARIZATION_REPORTS,
          visible_if=(('role', INCIDENT_ROLES),),
          choice_labels=(('s_and_p', 's and p separately'), ('jones', 's, p and a Jones vector')),
          tip='Report the diffraction for s and p incidence, and optionally for a mixed (elliptical) incident '
              'polarisation given by its two amplitudes and their phase difference.',
          help='s: E perpendicular to the plane of incidence (transverse E along z x k_t^); p: transverse E along k_t^ '
               '(E in the plane of incidence). s_and_p: results for each; jones: also for the incidence jones_s s + '
               'jones_p e^{j jones_phase} p normalised to 1 W (a linear combination of the two solved columns).'),
    Param('jones_s', 'float', 1.0, label='Jones s amplitude', unit='1', min=0.0, visible_if=_JONES,
          tip='Relative amplitude of the s part of the incident wave.',
          help='|a_s| of the Jones vector (normalised with jones_p to 1 W).'),
    Param('jones_p', 'float', 0.0, label='Jones p amplitude', unit='1', min=0.0, visible_if=_JONES,
          tip='Relative amplitude of the p part of the incident wave.',
          help='|a_p| of the Jones vector (normalised with jones_s to 1 W).'),
    Param('jones_phase', 'float', 0.0, label='Jones phase of p', unit='deg', visible_if=_JONES,
          tip='Phase of the p part relative to the s part, in degrees: 90 with equal amplitudes gives circular '
              'polarisation.',
          help='arg(a_p / a_s) [deg].'),
    Param('evanescent_orders', 'int', 1, label='Extra decaying orders', min=0, max=20,
          tip='How many rows of decaying diffraction orders beyond the travelling ones the port also treats exactly. '
              'Raise it when the port sits close to the structure.',
          help='Order rows / columns beyond the propagating range on each side (in m and in n) that carry the exact '
               'port condition; orders outside see a natural (PMC-like) condition, so the port must lie where they '
               'have decayed: exp(-|kz| d) small, |kz| = sqrt(|k_t|^2 - k^2) of the first omitted order, d the gap '
               'to the structure. Each order adds two dense border unknowns over the port face (the solve warns above '
               '200 orders).'),
)

_DESCRIPTION = (
    'Periodic (Floquet) port of em_fdfd_3d on a tetrahedra mesh (frequency_domain study) on the z_lo or z_hi face '
    '(bc pmc) of a unit cell with periodic x and y faces: the plane-wave harmonics of the homogeneous lossless port '
    'medium, k_t = (kx0 + 2 pi m / Lx, ky0 + 2 pi n / Ly) in s and p, are the port modes (exact port condition B = '
    'sum j omega mu0 Y / A u conj(u)^T per order: the solve borders the system with two unknowns per order, nonsymmetric '
    'LU). The incident port launches a 1 W plane wave at (theta, phi) and sets (kx0, ky0) per wavelength. Every port '
    "carries excitations <label>:s / <label>:p (s_parameters lists the zero-order power-wave S). Result 'xy' versus "
    'wavelength (ascending) for the incident port\'s s and p columns (and a Jones combination: polarization jones), '
    'over the orders leaving through THIS port: eff_<P>_<order> efficiency (outgoing power / incident power, NaN '
    'where the order decays), eff_<P>_<order>_s / _p by outgoing polarisation, amp_<P>_<order>_s_re / _im / _p_re / _im '
    'complex power-wave amplitudes [W^0.5] (transverse E along s = z x k_t^ / p = k_t^, phase at the port plane, x / y '
    'from the model origin), total_<P> (sum over this port\'s orders), loss_<P> = 1 - every periodic port\'s total '
    '(absorbed in materials, or leaving through a PML face; 0 to round-off for lossless models between two ports), '
    'theta_<order> / phi_<order> [deg] the direction of the outgoing order (from the outward normal; azimuth of k_t), '
    'P in s, p (, jones). ' + _ORDER_HELP + ' Extras: orders [[m, n]], incident_port, polarizations, n_medium per '
    'wavelength, frequency, wavelength, warnings.')


def _apply_periodic_port(ctx, solver, feature_spec, values, selection):
    """FloquetPort3D attached to the tetrahedral em_fdfd_3d solver as a boundary term and a driven monitor."""
    incident = values['role'] in INCIDENT_ROLES
    jones = None
    if incident and values['polarization'] == 'jones':
        jones = jones_amplitudes(values['jones_s'], values['jones_p'], values['jones_phase'])
    port = FloquetPort3D(feature_spec.name, values['face'], incident=incident,
                         angles=(values['theta'], values['phi']) if values['role'] == 'incident' else None,
                         evanescent_orders=int(values['evanescent_orders']), jones=jones)
    solver.add_boundary_term(port)
    solver.add_driven_monitor(port)
    return port


# ---- result ----
def _incidence_weights(source) -> dict:
    """{report polarisation: (weight of the source's s column, of its p column)}."""
    weights = {'s': (1.0 + 0j, 0j), 'p': (0j, 1.0 + 0j)}
    if source.jones is not None:
        weights['jones'] = source.jones
    return weights


def periodic_port_result(port, solver) -> dict:
    """'xy' versus wavelength (feature description): the orders leaving through this port for the incident port's s / p
    (/ Jones) incidence; ValueError before a driven solve."""
    terms = solver.fem.boundary_terms
    source = incident_port(terms)
    ports = [term for term in terms if isinstance(term, FloquetPort3D)]
    items = port.record_items()
    if not items or source is None:
        raise ValueError(f"periodic port '{port.label}': no driven solve yet (run the frequency_domain study)")
    columns = source.excitation_labels()
    weights = _incidence_weights(source)
    wavelengths = np.array([wavelength for wavelength, _, _ in items])
    count = len(items)
    tags = sorted({(int(m), int(n)) for _, _, record in items
                   for m, n, alive in zip(record.orders.m, record.orders.n, record.orders.propagating) if alive})
    series, units = {}, {}
    totals = {name: np.zeros(count) for name in weights}
    losses = {name: np.full(count, np.nan) for name in weights}
    per_order = {}
    directions = {tag: (np.full(count, np.nan), np.full(count, np.nan)) for tag in tags}
    n_medium = np.empty(count)
    warnings = list(port.warnings)
    for index, (wavelength, omega, record) in enumerate(items):
        orders = record.orders
        n_medium[index] = math.sqrt(orders.eps_r * orders.mu_r)
        theta, phi = orders.directions()
        source_record = source.records.get(omega)
        incident_alive = source_record is not None and bool(source_record.orders.propagating[source_record.orders.zero])
        if source_record is not None and not incident_alive:
            warnings.append(f'{wavelength * 1e9:.6g} nm: the incident (0, 0) order decays in the incident port medium '
                            '(efficiencies NaN)')
        positions = [record.labels.index(label) for label in columns]
        for name, (first, second) in weights.items():
            amplitude = first * record.amplitudes[positions[0]] + second * record.amplitudes[positions[1]]   # (h, 2)
            power = np.abs(amplitude) ** 2
            alive = orders.propagating & incident_alive
            totals[name][index] = float(np.sum(power[alive])) if incident_alive else np.nan
            for tag in tags:
                row = orders.index(*tag)
                entry = per_order.setdefault((name, tag), np.full((count, 2), np.nan + 0j))
                if row >= 0 and alive[row]:
                    entry[index] = amplitude[row]
            if incident_alive:
                outgoing = 0.0
                for other in ports:
                    other_record = other.records.get(omega) if other is not port else record
                    if other_record is None:
                        outgoing = math.nan
                        break
                    other_positions = [other_record.labels.index(label) for label in columns]
                    other_amplitude = (first * other_record.amplitudes[other_positions[0]]
                                       + second * other_record.amplitudes[other_positions[1]])
                    outgoing += float(np.sum(np.abs(other_amplitude[other_record.orders.propagating]) ** 2))
                losses[name][index] = 1.0 - outgoing
        for tag in tags:
            row = orders.index(*tag)
            if row >= 0 and orders.propagating[row]:
                directions[tag][0][index], directions[tag][1][index] = theta[row], phi[row]
    for name in weights:
        series[f'total_{name}'] = totals[name]
        series[f'loss_{name}'] = losses[name]
        units[f'total_{name}'] = units[f'loss_{name}'] = '1'
    for name in weights:
        for tag in tags:
            label = f'{name}_{order_tag(*tag)}'
            amplitude = per_order[(name, tag)]
            split = np.abs(amplitude) ** 2
            series[f'eff_{label}'] = split.sum(axis=1).real
            series[f'eff_{label}_s'], series[f'eff_{label}_p'] = split[:, 0].real.copy(), split[:, 1].real.copy()
            units.update({f'eff_{label}': '1', f'eff_{label}_s': '1', f'eff_{label}_p': '1'})
            for column, polarization in enumerate(POLARIZATIONS):
                series[f'amp_{label}_{polarization}_re'] = amplitude[:, column].real.copy()
                series[f'amp_{label}_{polarization}_im'] = amplitude[:, column].imag.copy()
                units[f'amp_{label}_{polarization}_re'] = units[f'amp_{label}_{polarization}_im'] = 'W^0.5'
    for tag in tags:
        series[f'theta_{order_tag(*tag)}'], series[f'phi_{order_tag(*tag)}'] = directions[tag]
        units[f'theta_{order_tag(*tag)}'] = units[f'phi_{order_tag(*tag)}'] = 'deg'
    return {'kind': 'xy', 'x': wavelengths, 'x_label': 'Wavelength', 'x_unit': 'm', 'y_label': 'Diffraction efficiency',
            'series': series, 'series_units': units, 'frequency': C0 / wavelengths, 'wavelength': wavelengths.copy(),
            'orders': [list(tag) for tag in tags], 'incident_port': source.label, 'polarizations': list(weights),
            'n_medium': n_medium, 'warnings': warnings}


# ---- validation (twins of the build refusals of FloquetPort3D) ----
def _port_values(vctx, physics_spec):
    """[(feature name, resolved values)] of the enabled periodic ports of the physics (unresolvable ones skipped:
    reported by their own checks)."""
    result = []
    for feature in physics_spec.features:
        if feature.type != PERIODIC_PORT or not feature.enabled:
            continue
        try:
            result.append((feature.name, resolve_values(_PARAMS, feature.params or {}, vctx.parameters)))
        except (ValueError, KeyError, TypeError):
            continue
    return result


def _face_issues(path, values, settings, ports):
    """Port face pmc, periodic x / y faces, the opposite z face, Bloch settings overridden by angles."""
    issues = []
    face = values['face']
    if settings[f'bc_{face}'] != PORT_FACE_TYPE:
        issues.append(Issue('error', path, f"the port face {face} is {settings[f'bc_{face}']}: set bc_{face} to "
                                           f'{PORT_FACE_TYPE} (the port condition replaces that natural one)'))
    for axis in PERIODIC_AXES:
        if settings[f'bc_{axis}_lo'] != 'periodic':
            issues.append(Issue('error', path, f'a periodic port needs periodic {axis} faces (bc_{axis}_lo / '
                                               f"bc_{axis}_hi periodic: one cell of the lattice), got "
                                               f"{settings[f'bc_{axis}_lo']}"))
    other = 'z_lo' if face == 'z_hi' else 'z_hi'
    kind = settings[f'bc_{other}']
    if kind == PORT_FACE_TYPE and not any(port['face'] == other for _, port in ports):
        issues.append(Issue('warning', path, f'{other} is a perfect magnetic wall without a periodic port: it reflects '
                                             'every transmitted order; add a receiving periodic_port there, or make it '
                                             'pec (a mirror) or cpml'))
    elif kind == 'cpml' and values['role'] in INCIDENT_ROLES:
        issues.append(Issue('info', path, f'{other} is cpml: the orders transmitted into the PML shell are absorbed '
                                          'and appear in loss_* (a receiving periodic_port there measures them)'))
    if (values['role'] == 'incident'
            and any(settings.get(f'bloch_k{axis}', 0.0) for axis in PERIODIC_AXES)):
        issues.append(Issue('warning', path, 'bloch_kx / bloch_ky are ignored: the incident periodic port sets the '
                                             'Bloch wave vector from its angles at every wavelength'))
    return issues


def _port_set_issues(path, feature_name, values, ports):
    """Exactly one incident port; one port per face."""
    issues = []
    incident = [name for name, port in ports if port['role'] in INCIDENT_ROLES]
    if len(incident) > 1 and feature_name in incident:
        issues.append(Issue('error', path, f'periodic ports {incident} are all incident: exactly one sets the '
                                           'incidence (set the others to role receiving)'))
    if not incident and ports and ports[0][0] == feature_name:
        issues.append(Issue('error', path, 'no periodic_port has role incident: exactly one sets the incidence'))
    same_face = [name for name, port in ports if port['face'] == values['face']]
    if len(same_face) > 1:
        issues.append(Issue('error', path, f"periodic ports {same_face} share the face {values['face']}"))
    return issues


def _validate_periodic_port(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if not scipy_available():
        issues.append(Issue('error', path, 'periodic ports assemble on the host with scipy: pip install scipy'))
    if vctx.spec.study.type != FREQUENCY_DOMAIN_STUDY:   # as definition_fdfd3d._driven_feature_study_issues
        issues.append(Issue('warning', path, f'{feature_spec.type} acts only in a {FREQUENCY_DOMAIN_STUDY} study '
                                             f'(driven solve); the {vctx.spec.study.type} study ignores it'))
    ports = _port_values(vctx, physics_spec)
    settings = _physics_settings(vctx, physics_spec)
    if settings is not None:
        issues += _face_issues(path, values, settings, ports)
    issues += _port_set_issues(path, feature_spec.name, values, ports)
    if values['role'] == 'incident' and not values['theta'] < 90.0:
        issues.append(Issue('error', path, f"theta must lie below 90 deg, got {values['theta']:g}"))
    if values['role'] in INCIDENT_ROLES and values['polarization'] == 'jones' and not (values['jones_s'] > 0.0
                                                                                      or values['jones_p'] > 0.0):
        issues.append(Issue('error', path, 'the Jones vector needs jones_s or jones_p > 0'))
    issues.append(Issue('info', path, 'the port medium (elements on the port face) must be homogeneous, isotropic '
                                      f'and lossless (|Im| / Re up to {SMALL_LOSS:g} only warns); the '
                                      'build checks it'))
    return issues


# ---- memory ----
def _order_count(values, mesh, context) -> int:
    """Upper figure of the orders at the shortest study wavelength in the largest refractive index of the model:
    (2 n Lx / lambda + 2 + 2 extra) x (likewise y), Lx / Ly the mesh extent."""
    try:
        settings = resolve_values(context.registry.physics_type(context.physics_spec.type).settings,
                                  context.physics_spec.settings or {}, context.parameters)
        shortest = min(study_wavelengths(settings, context))
        material_params = context.registry.physics_type(context.physics_spec.type).material_properties
        indices = [_refractive_index(material, context.parameters, [material_params], shortest)
                   for material in context.spec.materials if material.selection]
    except (KeyError, ValueError, TypeError, AttributeError):   # reported by validate
        return 1
    index = max([1.0] + [value for value in indices if math.isfinite(value)])
    extra = int(values['evanescent_orders'])
    counts = [int(2.0 * index * float(mesh.extent[2 * axis + 1] - mesh.extent[2 * axis]) / shortest) + 2 + 2 * extra
              for axis in range(2)]
    return counts[0] * counts[1]


def _memory_estimate(values, n_selected_cells, mesh, context):
    """Host: the border U and V = conj(U) (2 per order on the port unknowns, CSC) with their restricted copies and
    the border rows of the bordered operator, the dense harmonic vectors, the face geometry and the per-chunk
    temporaries (degree 2: an upper figure for linear elements; orders at the shortest wavelength and largest index)."""
    if mesh is None or mesh.kind != TETRAHEDRON_MESH:
        return MemoryEstimate.from_items(())
    area = float(mesh.extent[1] - mesh.extent[0]) * float(mesh.extent[3] - mesh.extent[2])
    triangles = 2.0 * max(area, 0.0) / float(mesh.sizing.h_max) ** 2
    unknowns = int(2.0 * (1.5 * triangles + triangles))   # degree 2: 2 (edges + triangles)
    columns = 2 * _order_count(values, mesh, context)
    rule_points, local = 12, 8
    return MemoryEstimate.from_items((), host_items=(
        (f'periodic port border U, V (~{unknowns:,} x {columns} complex128 CSC each: the term, the restricted '
         'copies and the border rows of the bordered operator)', 6 * unknowns * columns * COMPLEX128_CSR_ENTRY_BYTES),
        (f'periodic port harmonic vectors ({columns} dense complex128 columns on the port unknowns, and their '
         'projection)', 2 * unknowns * columns * COMPLEX128_BYTES),
        ('periodic port face geometry (weighted traces and rule points per face) and chunk temporaries',
         int(triangles) * rule_points * (2 * local + 2) * FLOAT64_BYTES + 3 * CHUNK_ENTRIES * COMPLEX128_BYTES)))


PERIODIC_PORT_FEATURES = (
    FeatureType(PERIODIC_PORT, 'Periodic port', 'source', None, params=_PARAMS, result_kind='xy',
                description=_DESCRIPTION,
                summary='A plane-wave port on the top or bottom face of a periodic unit cell (gratings, metasurfaces): '
                        'sends a plane wave at a chosen angle and polarisation and measures the power and direction '
                        'of every diffraction order, per wavelength.',
                apply=_apply_periodic_port, result=object_result(periodic_port_result, with_solver=True),
                validate=_validate_periodic_port, memory_estimate=_memory_estimate, memory_estimate_context=True,
                grids=(TETRAHEDRON_MESH,)),
)


def periodic_port_count(physics_spec) -> int:
    """Enabled periodic_port features of a physics spec (each solves two excitation columns: definition_fdfd3d
    _driven_columns, the nonsymmetric driven factor)."""
    return sum(1 for feature in physics_spec.features if feature.type == PERIODIC_PORT and feature.enabled)
