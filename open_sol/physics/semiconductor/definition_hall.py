"""Feature hall_effect of drift_diffusion (law, signs, discretisation and spaces: magnetic_transport.py): Params,
application, validation and memory; imported by definition.py."""
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...core.mirror import mirror_faces
from ...model.definition_helpers import evaluates_to, is_axisymmetric
from ...model.schema import FeatureType, Issue, Param, feature_path
from .magnetic_transport import HALL_FEATURE
from .stress_effects import STRESS_COUPLING

_GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
_B_NAMES = ('B_x', 'B_y', 'B_z')
_FACTORS = ('hall_factor_n', 'hall_factor_p')
_FOLLOWED = (*_FACTORS, *_B_NAMES)
_SCALAR_MOBILITY_FEATURES = ('field_dependent_mobility', 'surface_mobility', 'impact_ionization')


def _flux_param(name, axis, spaces):
    return Param(name, 'float', 0.0, label=f'Flux density {axis}', unit='T', field_dependent=True,
                 follows_parameters=True,
                 help=f'{name} of the applied flux density, a number or an expression of the coordinates (one value '
                      f'per element). {spaces} A uniform value follows reuse_build.',
                 tip=f'Magnetic flux density along {axis} in tesla. A flat 2D model takes only the part out of the '
                     'plane (z).')


def _factor_param(name, carrier):
    return Param(name, 'float', 1.0, label=f'Hall factor of {carrier}', unit='1', min=0.0, follows_parameters=True,
                 help=f'Hall mobility over the drift mobility of the {carrier} (scattering factor); 1 = both alike. '
                      'Depends on material, doping and temperature. 0 leaves the carrier out. Follows reuse_build.',
                 tip=f'How much more strongly the {carrier} are deflected than their mobility says; 1 unless you know '
                     'better.')


def _apply(ctx, solver, feature_spec, values, selection):
    add = getattr(solver, 'add_hall_effect', None)
    if add is None:
        raise ValueError(f"{HALL_FEATURE} '{feature_spec.name}' needs a triangle or tetrahedron mesh")
    mask = ctx.domain_mask(selection.entities)
    first = {name: ctx.eval_field(values[name], mask=mask) if name in _B_NAMES else values[name]
             for name in _FOLLOWED}

    def arguments(fields):
        return [fields[name] for name in _FACTORS], [fields[name] for name in _B_NAMES]

    handle = add(mask, *arguments(first))

    def follow(*new_values):   # an unchanged field keeps its evaluated array
        solver.set_hall_effect(handle, *arguments({name: first[name] if value is values[name] else value
                                                   for name, value in zip(_FOLLOWED, new_values)}))

    ctx.follow_parameters(feature_spec.params, values, _FOLLOWED, follow, solver, f"feature '{feature_spec.name}'")


def _validate(vctx, physics_spec, feature_spec, values):
    """validate hook. Backstops: magnetic_transport.HallTransport, FEMDriftDiffusionSystem.set_inputs."""
    path, issues = feature_path(physics_spec, feature_spec), []
    scalar = sorted({feature.type for feature in physics_spec.features
                     if feature.enabled and feature.type in _SCALAR_MOBILITY_FEATURES})
    if scalar:
        issues.append(Issue('error', path, 'a magnetic field makes the mobility depend on the direction, which '
                                           f"{', '.join(scalar)} cannot use: drop one of the features"))
    stressed = [coupling.name for coupling in vctx.spec.couplings
                if coupling.enabled and coupling.type == STRESS_COUPLING and coupling.target == physics_spec.name
                and (coupling.params if isinstance(coupling.params, dict) else {}).get('mobility', True) is not False]
    if stressed:
        issues.append(Issue('error', path, f"the mobility part of {', '.join(stressed)} does not combine with "
                                           f'{HALL_FEATURE}: switch its mobility effect off'))
    if not values:
        return issues
    raw = feature_spec.params if isinstance(feature_spec.params, dict) else {}
    if all(isinstance(raw.get(name, 0.0), (int, float)) and not raw.get(name, 0.0) for name in _B_NAMES):
        issues.append(Issue('warning', path, 'no flux density: give B_x / B_y / B_z; the feature has no effect'))
    applied = [name for name in _B_NAMES if evaluates_to(values[name], vctx.parameters, lambda value: value != 0.0)]
    settings = vctx.values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings)
    in_plane = [name for name in applied if name != 'B_z']
    if in_plane and not vctx.spec.is_3d and settings is not None and not is_axisymmetric(settings):
        issues.append(Issue('error', path, f"{', '.join(in_plane)} in a planar 2D model: only the flux density out of "
                                           'the plane (B_z) keeps the current in it; use a 3D model for others'))
    planes = [face for face in mirror_faces(vctx.spec) if any(name[-1] != face[0] for name in applied)]
    if planes:
        issues.append(Issue('error', path, f"the mirror planes {', '.join(sorted(planes))} do not fit this flux "
                                           'density: the mirrored half would have the opposite Hall field; model the '
                                           'whole structure (a flux density along the normal of a plane is fine)'))
    return issues


def _memory(values, n_selected_cells, mesh):
    corners, edges, dims = (4, 6, 3) if mesh.kind == TETRAHEDRON_MESH else (3, 3, 2)
    cells, elements = int(n_selected_cells), int(mesh.n_elements)
    # per element in the field: two carriers' facet and node maps, the one-hot incidence, the pairs (int64) and the
    # derivatives of one Newton iteration; per mesh element T, s and B
    per_cell = 2 * edges * (edges + corners) + 2 * edges * corners + 2 * corners * corners + 6 * corners * corners
    return MemoryEstimate.from_items(host_items=(
        ('Hall effect: element flux maps and derivatives (host float64)', per_cell * FLOAT64_BYTES * cells),
        ('Hall effect: mobility tensors and flux density (host float64)',
         (2 * dims * dims + 8) * FLOAT64_BYTES * elements)))


HALL_FEATURE_TYPE = FeatureType(
    HALL_FEATURE, 'Hall effect', 'domain_condition', 'domain',
    params=(_flux_param('B_x', 'x', 'Axisymmetric: B_r. Planar 2D: must be 0 (error).'),
            _flux_param('B_y', 'y', 'Axisymmetric: B_z, along the axis. Planar 2D: must be 0 (error).'),
            _flux_param('B_z', 'z', 'Planar 2D: out of the plane. Axisymmetric: B_phi, around the axis.'),
            _factor_param('hall_factor_n', 'electrons'), _factor_param('hall_factor_p', 'holes')),
    summary='A magnetic field pushes electrons and holes sideways: Hall voltage, magnetoresistance and carriers piling '
            'up at one edge, in Hall sensors, magnetotransistors and magnetodiodes. A voltmeter shows the difference '
            'of the quasi-Fermi potentials of the two edges; the electric potential alone gives too small a Hall '
            'voltage.',
    description='Per carrier J = (J0 + J0 x b + (b . J0) b) / (1 + b^2), J0 the drift and diffusion current without a '
                'field, b = mu_s B, mu_s = + hall_factor_p mu_p for holes and - hall_factor_n mu_n for electrons (the '
                'mobility of each element incl. doping_dependent_mobility and temperature_laws). Exact in B for this '
                'law (one relaxation time per carrier, no quantisation). J along +x and B along +z push both carriers '
                'towards -y; a long n-type bar of thickness t has phi_n(lower edge) - phi_n(upper edge) = - r_n I B / '
                '(q n t). Read a Hall voltage at the probes from the quasi-Fermi potential of the majority carriers '
                '(phi_n; phi_p in p-type), which a contact measures, never from V: the charge of the Hall field bends '
                'V within a few Debye lengths of the edge, so V reads low (7 % in a bar 1 um wide with a Debye length '
                'of 41 nm). '
                'At a flat Fermi level no current flows in any field. Discretisation: Scharfetter-Gummel edge terms '
                'with mu / (1 + b^2) plus the cross part of the current vector of each element, as fluxes between its '
                'nodes, so contact currents, heat and charge balance stay exact; in Newton with the exact Jacobian, so '
                'also in frequency_response and the carrier transient. The cross part does not keep densities positive '
                'by itself: resolve steep densities, or Newton stops with an error. Later features take shared '
                'elements. Planar 2D: B_z only; axisymmetric: any B, components r, z, phi (the ring current is not an '
                'output); tetrahedra: any B. Triangle and tetrahedron meshes only. The field is given: no coupling '
                'from a magnetic physics (2D magnetostatics has its field in the plane) and no field of the currents '
                'themselves. Refused beside field_dependent_mobility, surface_mobility, impact_ionization, the '
                'mobility part of solid_semiconductor_stress and mirror planes that B does not repeat across. A model '
                'without junctions and minority carriers is cheaper in electric_currents (its own hall_effect).',
    apply=_apply, validate=_validate, memory_estimate=_memory, grids=_GRIDS)
