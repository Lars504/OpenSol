"""Model-layer definition of the solid_mechanics feature optomechanical_coupling (the vacuum g0 table of the
optomechanics study): params, validation, apply, result, templates and self-tests; registered by definition.py (the
templates by coupling/definitions_mechanics.py, per registered EM type). No cupy at module level."""
import numpy as np

from ...core.constants import FACES, FACES_3D, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.mirror import MIRROR_SIGNS, feature_mirror_faces, mirror_faces, own_mirror_faces
from ...model.definition_helpers import evaluates_to, merged_materials
from ...model.schema import FeatureType, Issue, Param, feature_path, subpixel_smoothing_physics
from .definition_common import OPTOMECHANICAL_STUDIES, TED_FEATURE, half_drawing_issues, held_faces, plain_value
from .optomechanics import (NORMALISATIONS, OPTOMECHANICS_TABLE_COLUMNS, SCATTERING, OptomechanicalCoupling,
                            optomechanical_table_result)
from .optomechanics_open import OPTICAL_NORMALISATIONS
from .selftests_optomechanics import (SILICON_DISK_COOLING_DESCRIPTION, SILICON_DISK_COOLING_LABEL,
                                      SILICON_DISK_G0_DESCRIPTION, SILICON_DISK_G0_LABEL, SILICON_RING_G0_DESCRIPTION,
                                      SILICON_RING_G0_LABEL, silicon_disk_sideband_cooling_spec,
                                      silicon_disk_wgm_g0_spec, silicon_ring_breathing_g0_spec)

OPTICAL_TYPES = ('em_modes', 'em_fdfd_ez', 'em_fdfd_hz', 'em_fdfd_bor', 'em_fdfd_3d')
_FEATURE = 'optomechanical_coupling'
_MODES_TYPE = 'em_modes'
_FDFD_HZ_TYPE = 'em_fdfd_hz'
_BOR_TYPE = 'em_fdfd_bor'
_FDFD_3D_TYPE = 'em_fdfd_3d'            # = optomechanics.FDFD_3D_TYPE: 3D optics (optomechanics_3d)
_SOLID_3D_TYPE = 'solid_mechanics_3d'   # = definition.SOLID_3D_TYPE_NAME
_BOR_WALL_TYPES = ('pec', 'pmc')        # em_fdfd_bor z faces that may be mirror planes

_PARAMS = (
    Param('optical_physics', 'ref', '', label='Optical physics', ref_kind='physics',
          help='The em_modes (cross-section mode, group_index on), em_fdfd_ez / em_fdfd_hz (in-plane resonance near its '
               'wavelength), em_fdfd_bor (BOR resonance on triangles; solid axisymmetric on triangles or '
               'solid_mechanics_3d on tetrahedra) or em_fdfd_3d (3D resonance on tetrahedra or a tensor grid, any '
               'mesh; solid_mechanics_3d on tetrahedra) physics; the optomechanics (or quantum_noise) study solves it '
               'first.',
          tip='The light physics whose mode is moved by the vibration.'),
    Param('optical_mode', 'int', 1, label='Optical mode', min=1,
          help='em_modes mode number (descending Re beta^2) or resonance number of the em_fdfd_ez / _hz / _bor / _3d '
               'eigen-solve (nearest its wavelength first).',
          tip='Which optical mode (1 = the first one found) is used.'),
    Param('length', 'float', 6.283185307e-5, label='Out-of-plane length', unit='m', min=0.0, min_exclusive=True,
          help='Length L along z turning the per-metre mass into kg: ring circumference 2 pi R or waveguide length '
               '(em_modes), device thickness (em_fdfd_ez / _hz). m_eff = L x the 2D modal mass; g_om independent, g0 ~ '
               '1 / sqrt(L). Unused with em_fdfd_bor and em_fdfd_3d optics.',
          tip='Ring circumference (or waveguide length) for a cross-section, device thickness for an in-plane model.'),
    Param('moving_boundary', 'bool', True, label='Moving boundary',
          help='Include the moving-boundary part (permittivity jumps carried by the mode shape).',
          tip='Include the effect of the boundaries moving.'),
    Param('photoelastic', 'bool', True, label='Photoelastic',
          help="Include the photoelastic part (photoelastic_p11 / _p12 / _p44, or a crystal entry's rotated p).",
          tip='Include the stress-induced index change.'),
    Param('normalisation', 'choice', 'max', label='Displacement reference', choices=NORMALISATIONS,
          choice_labels=(('max', 'Largest displacement'), ('point', 'At a point')),
          help='Where the mode shape is scaled to |u| = 1 for g_om and m_eff: max the peak node, point the solid node '
               'nearest (reference_x, reference_y); g0 does not depend on it.',
          tip='Where the displacement used for the coupling per metre and the effective mass is measured.\n\n'
              'The vacuum coupling rate does not depend on it.'),
    Param('reference_x', 'float', 0.0, label='Reference x', unit='m', visible_if=(('normalisation', ('point',)),),
          help='Reference point coordinate (normalisation point).', tip='x of the point where the displacement is '
                                                                          'measured.'),
    Param('reference_y', 'float', 0.0, label='Reference y', unit='m', visible_if=(('normalisation', ('point',)),),
          help='Reference point coordinate (normalisation point).', tip='y of the point where the displacement is '
                                                                          'measured.'),
    Param('mechanical_quality_factor', 'float', None, label='Mechanical quality factor', unit='1', min=0.0,
          min_exclusive=True, optional=True,
          help='Q_m of every vibration mode: column mechanical_quality and brillouin_gain (em_modes only). Empty: the '
               'Q the solid itself solves (mechanical_loss_factor of its materials, absorbing layers, gas films; inf '
               'undamped, brillouin_gain NaN then). Typical 100-1000 (silicon wires at room temperature).',
          tip='Damping of the vibrations (quality factor), used for the Brillouin gain of a waveguide mode.\n\n'
              'Empty takes the damping of the solid: the mechanical loss factor of its materials and its absorbing '
              'layers.'),
    Param('quality_from', 'str', '', label='Quality factor from damping feature',
          help='Name of a thermoelastic_damping feature of this solid whose per-mode q_total is Q_m instead of '
               "mechanical_quality_factor (set one of the two); '' = unused. Forward scattering, em_modes only.",
          tip='Takes the quality factor of every vibration mode from a thermoelastic damping feature of this solid '
              'instead of the fixed value above. Leave empty to use the fixed value.'),
    Param('scattering', 'choice', 'forward', label='Brillouin scattering', choices=SCATTERING,
          choice_labels=(('forward', 'Forward (vibrations in the cross-section)'),
                         ('backward', 'Backward (vibrations travelling along the guide)'),
                         ('counter_propagating', 'Between the two directions around an axis')),
          help='forward: the plane-strain (k_z = 0) modes; g0 = the optical frequency shift, brillouin_gain the forward '
               "intramodal gain. backward (em_modes only): the study sets the solid's k_z = 2 Re beta before its modal "
               'solve (guided 2.5D modes; axial_wavenumber stays empty; supports optional; |Q| and m_eff include u_z) '
               'and kappa = omega (I_mb + I_pe) / (4 P) pairs the mode with its counter-propagating twin (E_x, E_y, '
               '-E_z) and the conjugated phonon strain (S_zz = k_z u_z in the p11 / p12 terms, S_xz / S_yz with p44 '
               'pairing E_x, E_y with E_z; the E_z terms flip sign); g_om = -(C0 / n_group) Re kappa, the g0 / '
               'dn_eff_dx columns the forward-backward coupling rate (a ring: between its counter-propagating modes), '
               'brillouin_gain the backward gain. All couplings of one solid need the same scattering (backward: same '
               'optical physics and mode). Guided modes near 2 v_L n_eff / lambda (tens of GHz) need the solid '
               'target_frequency (0 finds the lowest, flexural ones). counter_propagating (em_fdfd_bor light, '
               'axisymmetric '
               'solid on triangles): vibrations with twice the azimuthal order of the light turn it around the axis '
               'into the '
               'opposite direction, as the counter_propagating film coupling; moving boundary and photoelastic part, '
               'all strain '
               'components; no frequency shift (g_om, g0 columns NaN), the rate is in counter_propagating_rate.',
          tip='Forward: the vibrations within the cross-section shift the light. Backward: vibrations travelling '
              'along the guide reflect the light into the opposite direction (backward Brillouin scattering); waveguide '
              'mode only.\n\n'
              'Between the two directions around an axis: vibrations with twice as many crests around a disk or ring '
              'as the '
              'light turn it around; body-of-revolution light only.'),
    Param('prescribed_normal_displacement', 'float', None, label='Prescribed boundary motion', unit='m', optional=True,
          help='em_fdfd_bor or em_fdfd_3d optics: a uniform outward motion q . n of every optical permittivity '
               'interface bordering the solid, without a mechanical mode; extra prescribed_g_om [rad/s/m] = its '
               'moving-boundary d omega / d alpha (q . n = 1 on a sphere: -omega / R). Empty: prescribed_g_om None.',
          tip='Body-of-revolution or 3D light only: a uniform outward motion of the solid surface, whose frequency '
              'shift is reported besides the vibration modes (e.g. 1 m for the shift per metre of a sphere radius).'),
    Param('optical_normalisation', 'choice', 'automatic', label='Optical normalisation', choices=OPTICAL_NORMALISATIONS,
          choice_labels=(('automatic', 'Automatic'), ('open', 'Open or lossy cavity'), ('closed', 'Closed cavity')),
          help='How the optical resonance is normalised. closed: |E|^2 products and the energy of the window (exact '
               'without loss and radiation, relative error ~1 / Q). open: the first-order change of the COMPLEX '
               'eigenfrequency, d omega = -(omega / 2) I / U with unconjugated products E . E, D_n^2 and U = eps0 '
               'x^T M x of the eigenvector over the whole domain with its absorbing layers (quasi-normal mode); real '
               'part = g_om, 2 x imaginary part = dkappa_dx. automatic: open for a resonance with a finite Q, '
               'closed for Q = inf (same numbers there), and closed with a note where the open form does not exist '
               '(em_modes; gyration, Bloch phase or eps_xy; two degenerate resonances), which open refuses with an '
               'error.',
          tip='How the light mode is normalised. Automatic uses the formula for leaking or absorbing cavities whenever '
              'the resonance loses light, which also gives the change of its linewidth with the motion. Closed cavity '
              'is the simpler formula, accurate only for resonances with little loss.'),
    Param('axis_x', 'float', 0.0, label='Axis x (3D solid)', unit='m',
          help='solid_mechanics_3d with em_fdfd_bor optics: x of the BOR axis point (axis_x, axis_y, 0), axis parallel '
               'to z; optical (r, z) = (x - its x_lo, y) maps to (axis_x + r cos phi, axis_y + r sin phi, z).',
          tip='3D solid only: where the rotation axis of the light model sits in the 3D model (x).'),
    Param('axis_y', 'float', 0.0, label='Axis y (3D solid)', unit='m',
          help='y of the BOR axis point (see axis_x).',
          tip='3D solid only: where the rotation axis of the light model sits in the 3D model (y).'),
)


def backward_scattering(physics_spec) -> bool:
    """True when an enabled optomechanical_coupling of the solid physics spec asks for backward scattering (raw
    params: the solid is created guided, its k_z set by the optomechanics study)."""
    return any(feature.enabled and feature.type == _FEATURE and isinstance(feature.params, dict)
               and feature.params.get('scattering') == 'backward' for feature in physics_spec.features)

_DESCRIPTION = (
    'Vacuum optomechanical coupling between one optical mode and every vibration mode of the optomechanics study (2D '
    'plane strain, or guided 2.5D modes with scattering backward; rho needed in every solid cell). g_om = d '
    'omega_optical / d alpha for the displacement alpha Q, Q = the mode shape with |Q| = 1 at the reference node. '
    'Moving boundary: each interior face between cells of different permittivity adds Q_n [eps0 (eps_lo - eps_hi) '
    '|E_par|^2 - (1/eps_lo - 1/eps_hi) |D_n|^2 / eps0] x its length (staircase interfaces). Photoelastic: eps0 E* d eps '
    'E dA per solid cell, d eps_ii = -eps_ii^2 (p11 S_ii + p12 (S_jj + S_kk)), shear d eps_xy = -eps_xx eps_yy 2 p44 '
    'S_xy (pairs E_x, E_y at the cell centres; none for em_fdfd_ez), S the mode strain (S_zz = S_xz = S_yz = 0). A '
    'material with a {"model": "crystal"} entry with photoelastic data and no photoelastic_* property uses the '
    "crystal's full rotated p: Delta(1/eps)_I = p_IJ S_J (Voigt, engineering shear), d eps_ij = -eps_ii eps_jj "
    'Delta(1/eps)_ij (xz / yz rows pair E_x / E_y with E_z: em_modes only); its stiffness stays isotropic. Subpixel '
    'smoothing: face jumps and photoelastic eps unsmoothed; fields, D_n and mode energy smoothed. em_fdfd_ez: g_om = '
    '-(omega / 2) Re[(I_mb + I_pe) / sum eps0 eps |E_z|^2 dA]; em_fdfd_hz: the same over sum mu0 mu |H_z|^2 dA (E_par '
    'on its Yee face, |D_n|^2 the mean of the four nearest normal-E faces, photoelastic over the E_x / E_y faces); '
    'em_modes (group_index on): d beta / d alpha = omega (I_mb + I_pe) / (4 P), g_om = -(C0 / n_group) d beta / d '
    'alpha (a ring at fixed azimuthal order), dn_eff_dx = d n_eff / d alpha at fixed omega (a bent em_modes: '
    "bend-mapped eps, exact for bend_model 'exact'). m_eff = length x Q^T M Q (x 2 per EM mirror face), x_zpf = "
    "sqrt(hbar / (2 m_eff Omega)), g0 = g_om x_zpf. Result 'table', one row per vibration mode: "
    f"{', '.join(OPTOMECHANICS_TABLE_COLUMNS)} (Hz, kg, m, rad/s/m, 1/m; g0 columns = g0 / 2 pi in Hz, signed, total "
    "= moving boundary + photoelastic); brillouin_gain [1/(W m)] = 2 Q_m |kappa|^2 / (omega m' Omega^2), m' = m_eff / "
    'length, kappa = d beta / d alpha (forward; scattering backward: see it), bulk limit g_B / area; em_modes with '
    'a Q_m only, else NaN. Behind all other columns mechanical_quality, that Q_m (every kind of light): quality_from, '
    'else mechanical_quality_factor, else the Q of the solid (mechanical_loss_factor, absorbing layers, gas films; '
    'inf undamped). Extras optical_physics, optical_mode, '
    'optical_frequency, optical_wavelength, n_eff, n_group, length, mirror_factor, scattering, axial_wavenumber (None '
    'forward), normalisation, reference_node, optical_normalisation (the form used), optical_q_factor, notes; '
    'with more optical resonances in the same solve other_resonances: per other one number, wavelength [m], q_factor, '
    'pml_fraction, rate (its largest |g0| [Hz]) and mechanical_mode, or left_out (why it was not compared); a '
    'resonance that couples 10 times as much raises a warning; outside bodies of revolution so does one with 2.5 times '
    'the rate and 30 times rate^2 Q. '
    'Lossy or open resonances (optical_normalisation automatic or open): the products above without the complex '
    'conjugate (em_fdfd_bor: E_phi^2 with a minus sign) and the norm over the absorbing layers give the complex d '
    'omega / d alpha; g_om is its real part and dkappa_dx [rad/s/m] = 2 x its imaginary part, the change of the total '
    'energy decay rate kappa = 2 Im omega (dissipative coupling; absorption, radiation and ports are not separated); '
    'g_kappa = dkappa_dx x_zpf / 2 pi [Hz], 0 for a lossless resonance, NaN when not known (em_modes with loss, '
    'normalisation closed); g0_closed [Hz] = the g0 of the closed-cavity |E|^2 formula for comparison. An EM mirror '
    'face needs a solid roller or symmetry feature on it (odd vibration modes do not couple; a solid symmetry face '
    'needs the optics to mirror it). '
    'A light_heating feature of the solid adds the push of the absorbed heat as columns at the end. '
    'Field om_integrand (optomechanics and quantum_noise studies): the moving-boundary g_om density of the shown mode '
    '(first coupling) in rad/s/m^3, summing to g_om_moving_boundary. em_fdfd_bor optics (resonance ~ exp(-j m phi) on triangles; solid '
    'axisymmetric on triangles or solid_mechanics_3d on tetrahedra): integrals carry 2 pi r over the window elements '
    '(PML ring, PEC and interfaces touching them left out); moving boundary on the curved element edges (isotropic '
    'eps_phiphi), q . n [eps0 Delta eps |E_par|^2 - Delta(1/eps) |D_n|^2 / eps0], |E_par|^2 = |E_phi|^2 + |E_t|^2 and '
    '|D_n|^2 two-side means, q . n of the solid side; photoelastic with the cylindrical strains (rr, phiphi = u_r / r, '
    'zz, rz), isotropic p only; U = sum eps0 eps |E|^2 2 pi r dA. A solid azimuthal_order m >= 1 couples through the '
    'ring mean of cos(m phi) (~0); a 3D solid is sampled on 64 angles per (r, z) about the axis (axis_x, axis_y) and '
    'phi-averaged. m_eff = Q^T M Q in kg (no length factor; x 2 per model mirror plane, i.e. a solid symmetry face '
    'on a pec / pmc z wall of the optics, extra mirror_factor; a pec / pmc z face the solid holds by a roller only '
    'counts the drawn half), normalisation point: the nearest solid dof (triangles only), no om_integrand, dn_eff_dx and brillouin_gain '
    'NaN; extras optical_azimuthal_order, optical_q_factor, solid_mesh, mechanical_azimuthal_order, '
    'prescribed_normal_displacement, prescribed_g_om, prescribed_dkappa_dx. scattering counter_propagating: g_om and '
    'g0 columns '
    'NaN, effective_mass that of the wave running around the axis (twice that of cos(m phi)), more columns at the end '
    '[Hz]: '
    'counter_propagating_rate, the size of g / 2 pi in H = hbar g a+^dagger a- (b + b\'^dagger) + h.c. (b, b\' the '
    'vibrations '
    'with and against the light), and its parts rate_moving_boundary, rate_photoelastic (they add up). em_fdfd_3d '
    'optics (3D '
    'resonance; solid_mechanics_3d on tetrahedra, on the same or its own mesh: the solid is sampled by point location, '
    'and samples in the gap between the facets of two meshes at a curved surface take the nearest point of the solid; '
    'the log names their share, a share left without motion gives a warning, above 2 % an error; no periodic optical '
    'faces): '
    'Cartesian integrals over the window (PML and PEC left out), U = sum eps0 eps |E|^2 dV; moving boundary per '
    'interface sample q . n [eps0 sum_c Delta eps_c |E_par,c|^2 - Delta(1/eps_nn) |D_n|^2 / eps0] dA (two-side means, '
    'q . n of the solid side, exact for isotropic eps); on tetrahedra the interior faces between elements of '
    'different eps (curved P2 faces), on a tensor grid the faces between cells of different staircase eps (normal E '
    'and D on the face, tangential E from the two cell centres); photoelastic sum eps0 E* . d eps E dV with the full '
    'Cartesian strain (isotropic p11 / p12 / p44 or a crystal region\'s rotated p), on a tensor grid the exact change '
    'of the face mass plus the cell-centre shear terms. A Symmetry face of the solid (half / quarter models) needs a '
    'symmetric or antisymmetric face of the optics on it: m_eff x 2 per model mirror plane, g_om of the drawn part '
    '(odd vibration modes do not couple). normalisation point refused, no om_integrand, dn_eff_dx and brillouin_gain '
    'NaN; extras optical_q_factor, optical_mesh, solid_mesh, prescribed_normal_displacement, prescribed_g_om, '
    'prescribed_dkappa_dx.')


def crystal_photoelastic_tensor(material):
    """(6, 6) Voigt p in model axes of a spec material's crystal entry (materials.crystal_tensors; the axes of its
    plane, as its stiffness: 'full' in 3D models); None without an entry or photoelastic data, or when the material sets
    a photoelastic_* property itself (user values win: isotropic). ValueError for a malformed entry."""
    from ...materials import crystal_entry
    from ...materials.crystal_tensors import (FULL_AXES, FULL_PLANE, SAGITTAL_AXES, entry_settings,
                                              model_optical_tensors)
    properties = material.properties if isinstance(material.properties, dict) else {}
    if any(name.startswith('photoelastic_') and value is not None for name, value in properties.items()):
        return None
    entry = crystal_entry(material.dispersion)
    if entry is None:
        return None
    crystal, euler_deg, plane = entry_settings(entry)
    return model_optical_tensors(crystal, euler_deg, FULL_AXES if plane == FULL_PLANE else SAGITTAL_AXES)[0]


def _crystal_regions(ctx):
    """(host bool mask, (6, 6) p) of every built material region with a crystal photoelastic tensor: full-grid cells
    on a tensor mesh, per element on tetrahedra."""
    from ...core.backend import to_host
    materials = {material.name: material for material in ctx.spec.materials}
    regions = []
    for region in ctx.material_regions:   # cell / element masks, alive until release_caches
        tensor = crystal_photoelastic_tensor(materials[region.name])
        if tensor is not None:
            regions.append((np.array(to_host(region.mask), dtype=bool), tensor))
    return regions


def _apply(ctx, solver, feature_spec, values, selection):
    """OptomechanicalCoupling on the solid (the optomechanics study evaluates it), with the crystal regions (tensor
    meshes; tetrahedra with em_fdfd_3d optics), the prescribed q . n, the 3D axis point and the m_eff factor 2^(model
    mirror planes) (em_fdfd_bor / em_fdfd_3d optics: the planar path counts the optics' own mirror faces)."""
    reference = ((values['reference_x'], values['reference_y']) if values['normalisation'] == 'point' else None)
    optical = next((physics for physics in ctx.spec.physics if physics.name == values['optical_physics']), None)
    crystal_cells = ctx.domain.grid_kind == TENSOR_MESH or (
        ctx.domain.grid_kind == TETRAHEDRON_MESH and optical is not None and optical.type == _FDFD_3D_TYPE)
    coupling = OptomechanicalCoupling(feature_spec.name, values['optical_physics'], values['optical_mode'],
                                      values['length'], values['moving_boundary'], values['photoelastic'], reference,
                                      values['mechanical_quality_factor'], values['scattering'],
                                      _crystal_regions(ctx) if values['photoelastic'] and crystal_cells else (),
                                      prescribed_normal_displacement=values['prescribed_normal_displacement'],
                                      axis_point=(values['axis_x'], values['axis_y'], 0.0),
                                      quality_from=values['quality_from'] or None,
                                      mirror_factor=float(2 ** len(mirror_faces(ctx.spec))),
                                      optical_normalisation=values['optical_normalisation'])
    solver.optomechanical_couplings.append(coupling)
    return coupling


def _result(session, solver, coupling, feature_spec, options):
    return optomechanical_table_result(coupling)


def _crystal_mirror_issues(vctx, physics_spec, values, path):
    """Error per symmetry face of the solid and material whose crystal photoelastic tensor (used with photoelastic on)
    has an entry that changes sign under the reflection (its image would be another crystal cut)."""
    from ...materials.crystal_tensors import MIRROR_RELATIVE, VOIGT_PAIRS
    axes = sorted({face[0] for face in feature_mirror_faces(vctx.spec, physics_spec)})
    if not (axes and values['photoelastic']):
        return []
    issues = []
    for material in vctx.spec.materials:
        try:
            tensor = crystal_photoelastic_tensor(material)
        except (ValueError, TypeError, KeyError):   # reported at the material
            continue
        if tensor is None or not material.selection:
            continue
        tensor = np.abs(np.asarray(tensor, dtype=np.float64))
        scale = float(tensor.max())
        for axis in axes:
            index = 'xyz'.index(axis)
            counts = np.array([sum(component == index for component in pair) for pair in VOIGT_PAIRS])
            odd = (counts[:, None] + counts[None, :]) % 2 == 1
            if scale > 0.0 and float(tensor[odd].max(initial=0.0)) > MIRROR_RELATIVE * scale:
                issues.append(Issue('error', path, f"material '{material.name}' has a crystal photoelastic tensor that "
                                                   f'is not symmetric under {axis} -> -{axis}, so the overlap of the '
                                                   'drawn part is not half the unfolded one: model the full width '
                                                   'across the symmetry plane'))
    return issues


def _quality_from_issues(physics_spec, values, path):
    """Errors for a quality_from that names no enabled thermoelastic_damping feature of the solid, is set together
    with mechanical_quality_factor or with backward scattering."""
    name = values.get('quality_from') or ''
    if not name:
        return []
    issues = []
    feature = next((feature for feature in physics_spec.features if feature.name == name), None)
    if feature is None or feature.type != TED_FEATURE or not feature.enabled:
        issues.append(Issue('error', path, f"quality_from '{name}' is no enabled {TED_FEATURE} feature of "
                                           f"'{physics_spec.name}'"))
    if values.get('mechanical_quality_factor') is not None:
        issues.append(Issue('error', path, 'set either mechanical_quality_factor or quality_from, not both'))
    if values['scattering'] == 'backward':
        issues.append(Issue('error', path, 'quality_from needs scattering forward: the guided modes of backward '
                                           'scattering have no thermoelastic damping'))
    return issues


def _backward_issues(physics_spec, feature_spec, values, path):
    """Backward scattering: every other enabled coupling of the solid backward on the same optical physics and mode
    (one k_z per modal solve); info without a target_frequency (raw settings)."""
    issues = []
    for feature in physics_spec.features:
        if not feature.enabled or feature.type != _FEATURE or feature.name == feature_spec.name:
            continue
        raw = feature.params if isinstance(feature.params, dict) else {}
        if (raw.get('scattering', 'forward') != 'backward' or raw.get('optical_physics') != values['optical_physics']
                or raw.get('optical_mode', 1) != values['optical_mode']):
            issues.append(Issue('error', path, f"backward scattering sets one k_z = 2 beta for the vibration modes of "
                                               f"'{physics_spec.name}', but optomechanical_coupling '{feature.name}' "
                                               'differs in scattering, optical_physics or optical_mode: use one '
                                               'backward coupling per solid (or another solid_mechanics physics)'))
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    if settings.get('target_frequency', 0.0) in (0, 0.0):
        issues.append(Issue('info', path, 'backward scattering with target_frequency 0 finds the lowest guided modes '
                                          '(flexural / torsional); the backward Brillouin modes lie near 2 v n_eff / '
                                          'lambda (tens of GHz in silicon): set the solid target_frequency there'))
    return issues


def _counter_propagating_issues(vctx, physics_spec, values, optical, settings, path):
    """Counter-propagating light needs waves around one axis on both sides, the solid's with twice the light's order."""
    label = 'scattering counter_propagating'
    raw = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    if optical.type != _BOR_TYPE or physics_spec.type == _SOLID_3D_TYPE or raw.get('geometry') != 'axisymmetric':
        return [Issue('error', path, f"{label} needs light and vibrations that travel around one axis: an {_BOR_TYPE} "
                                     "optical physics and a solid_mechanics solid with geometry axisymmetric. Use scattering "
                                     "forward "
                                     'otherwise')]
    issues = []
    order, twice = raw.get('azimuthal_order') or 0, 2 * abs(settings.get('azimuthal_order') or 0)
    if twice == 0 or order != twice:
        remedy = (f"Set azimuthal_order {twice} on '{physics_spec.name}' (now {order})" if twice else
                  f"'{optical.name}' has order 0, which has no opposite direction: use scattering forward")
        issues.append(Issue('error', path, f'{label}: only vibrations with twice the azimuthal order of the light turn it '
                                           f'around. {remedy}'))
    if values.get('prescribed_normal_displacement') is not None:
        issues.append(Issue('error', path, f'{label} shifts no frequency: leave prescribed_normal_displacement empty'))
    return issues


_PHOTOELASTIC_NAMES = ('photoelastic_p11', 'photoelastic_p12', 'photoelastic_p44')
_PERMITTIVITY_COMPONENTS = ('eps_xx', 'eps_yy', 'eps_zz')
_UNASSIGNED_FACTS = (False, False, (1.0, 1.0, 1.0, 1.0, 0.0, 0.0), False)   # preview index 0: void, vacuum
_THICKNESS_RATIO = 5.0   # length below 1/5 of the solid's narrowest in-plane size: plane stress; above 5x its widest: strain


def _material_facts(vctx):
    """Per spec material as the builder merges it: (stiff, photoelastic, optical key, crystal tensor used); stiff /
    photoelastic True when possibly non-zero (expressions count), key = plain (eps_r, eps_xx, eps_yy, eps_zz, eps_xy,
    sigma_e), ('poles', index) with poles, None when not plain numbers; None for a material that does not merge."""
    parameters = vctx.parameters
    facts = []
    for index, (material, properties, poles) in enumerate(merged_materials(vctx)):
        if properties is None:   # reported at the material
            facts.append(None)
            continue
        try:
            tensor = crystal_photoelastic_tensor(material)
        except ValueError:   # malformed crystal entry: reported at the material
            facts.append(None)
            continue
        stiff = any(evaluates_to(properties.get(name), parameters, lambda value: value > 0.0)
                    for name in ('youngs_modulus', 'c11'))   # c11: the c_ij of a crystal entry
        photoelastic = (tensor is not None and bool(np.any(tensor != 0.0))) or any(
            evaluates_to(properties.get(name), parameters, lambda value: value != 0.0) for name in _PHOTOELASTIC_NAMES)
        isotropic = properties.get('eps_r', 1.0)
        key = tuple(plain_value(value, parameters) for value in (
            isotropic, *(properties.get(name, isotropic) for name in _PERMITTIVITY_COMPONENTS),
            properties.get('eps_xy', 0.0), properties.get('sigma_e', 0.0)))
        if poles:
            key = ('poles', index)   # dispersive: assumed to differ from every other material
        elif any(value is None for value in key):
            key = None
        facts.append((stiff, photoelastic, key, tensor is not None))
    return facts


def _has_permittivity_jump(image, stiff_by_index, key_by_index):
    """True when an interior preview face touching a solid cell separates two optical keys."""
    key_ids = {}
    ids = np.array([key_ids.setdefault(key, len(key_ids)) for key in key_by_index])[image]
    stiff = np.asarray(stiff_by_index, dtype=bool)[image]
    for axis in (0, 1):
        lo = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
        hi = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        if np.any((stiff[lo] | stiff[hi]) & (ids[lo] != ids[hi])):
            return True
    return False


def _thickness_issue(path, length, solid_cells, extent):
    """Plane strain vs plane stress of an in-plane resonator by the out-of-plane length against the solid's bounding
    box on the preview (solid_cells (mx, my), extent (x0, x1, y0, y1) [m]); None when plane strain fits."""
    rows, columns = np.flatnonzero(solid_cells.any(axis=1)), np.flatnonzero(solid_cells.any(axis=0))
    width_x = (rows[-1] - rows[0] + 1) * (extent[1] - extent[0]) / solid_cells.shape[0]
    width_y = (columns[-1] - columns[0] + 1) * (extent[3] - extent[2]) / solid_cells.shape[1]
    narrow, wide = sorted((width_x, width_y))
    if _THICKNESS_RATIO * length <= narrow:
        return Issue('info', path, f'the solid spans at least {narrow:.3g} m in the plane but length (its thickness) is '
                                   f'{length:.3g} m: a thin plate is closer to plane stress than to the plane strain '
                                   'the solid solves (in-plane stiffness up to 1 / (1 - nu^2) too high), so the '
                                   'frequencies, m_eff and g0 are approximate')
    if length >= _THICKNESS_RATIO * wide:
        return None
    return Issue('info', path, f'length {length:.3g} m (the thickness) is comparable to the in-plane size of the solid '
                               f'({narrow:.3g} to {wide:.3g} m): neither plane strain nor plane stress holds, so the '
                               'vibration modes and g0 are approximate (a 3D solve would be needed)')


def _material_issues(vctx, path, values, optical):
    """Infos from the spec materials and their preview: photoelastic on with every solid p = 0, moving boundary on with
    no permittivity jump at a solid cell (not with couplings into the optical physics), in-plane thickness."""
    in_plane = optical.type not in (_MODES_TYPE, _BOR_TYPE)
    facts = _material_facts(vctx)
    if any(fact is None for fact in facts):   # reported at the material
        return []
    preview = vctx.material_map()
    by_index = [_UNASSIGNED_FACTS] + facts
    if preview is None:
        present = [0] + [index + 1 for index, material in enumerate(vctx.spec.materials) if material.selection]
    else:
        present = [int(index) for index in np.unique(preview[0])]
    solid_present = [index for index in present if by_index[index][0]]
    if not solid_present:   # the solid's own material check reports it
        return []
    issues = []
    voids = [vctx.spec.materials[index - 1].name for index in present if by_index[index][3] and not by_index[index][0]]
    if values['photoelastic'] and voids:
        issues.append(Issue('info', path, f"material(s) {', '.join(voids)} carry crystal photoelastic data but no "
                                          'stiffness (youngs_modulus or c11 > 0): void in the solid, so they strain '
                                          'nothing'))
    crystals = [vctx.spec.materials[index - 1].name for index in solid_present if by_index[index][3]]
    if values['photoelastic'] and optical.type == _BOR_TYPE and crystals:
        issues.append(Issue('info', path, f"material(s) {', '.join(crystals)} carry a crystal photoelastic tensor, which "
                                          'is not invariant under rotation about the axis: with em_fdfd_bor optics the '
                                          'overlap uses their isotropic photoelastic_p11 / _p12 / _p44 only'))
    if values['photoelastic'] and not any(by_index[index][1] for index in solid_present):
        names = ', '.join(vctx.spec.materials[index - 1].name for index in solid_present)
        issues.append(Issue('info', path, f'photoelastic is on, but every solid material ({names}) has photoelastic_p11 '
                                          '= _p12 = _p44 = 0 and no crystal photoelastic data: the photoelastic '
                                          'columns read 0'))
    if preview is None:
        if in_plane:
            issues.append(Issue('info', path, 'in-plane resonator: the solid is plane strain (a structure long along '
                                              'z); a thin film seen from the top is closer to plane stress, so g0 is '
                                              'approximate'))
        return issues
    image, _, extent = preview
    stiff_by_index = [fact[0] for fact in by_index]
    coupled = any(coupling.enabled and coupling.target == optical.name for coupling in vctx.spec.couplings)
    keys_known = all(by_index[index][2] is not None for index in present)
    if values['moving_boundary'] and not coupled and keys_known and not _has_permittivity_jump(
            image, stiff_by_index, [fact[2] if index in present else ('absent', index)
                                    for index, fact in enumerate(by_index)]):
        issues.append(Issue('info', path, f"moving_boundary is on, but on the material preview no solid cell borders "
                                          f"another permittivity of '{optical.name}' (interior faces only): the "
                                          'moving-boundary columns read 0'))
    if in_plane:
        issue = _thickness_issue(path, values['length'], np.asarray(stiff_by_index, dtype=bool)[image], extent)
        if issue is not None:
            issues.append(issue)
    return issues


def _pairing_issues(vctx, physics_spec, values, optical, settings, path):
    """Optics / solid pairing: em_fdfd_bor (on a triangles mesh) with an axisymmetric triangle solid or a
    solid_mechanics_3d on tetrahedra, the planar types with a planar 2D solid (errors); the em_fdfd_bor-only params;
    em_fdfd_bor: an error per model mirror plane (a symmetry face: m_eff x 2) that is no pec / pmc z wall of the optics,
    a warning per pec / pmc z wall that the solid touches or holds by a roller only (half_drawing_issues)."""
    issues = []
    solid_3d = physics_spec.type == _SOLID_3D_TYPE
    raw = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    axisymmetric = raw.get('geometry') == 'axisymmetric'
    solid_mesh = None if vctx.mesh is None else vctx.mesh.kind
    name = optical.name
    if optical.type == _FDFD_3D_TYPE:
        return _fdfd_3d_pairing_issues(vctx, physics_spec, values, optical, settings, path)
    if optical.type != _BOR_TYPE:
        if solid_3d or axisymmetric:
            issues.append(Issue('error', path, f"optical physics '{name}' ({optical.type}) is a planar cut: it pairs with a "
                                               f"planar 2D solid; a{' 3D' if solid_3d else 'n axisymmetric'} solid needs "
                                               'em_fdfd_bor or em_fdfd_3d optics'))
        if values.get('prescribed_normal_displacement') is not None:
            issues.append(Issue('error', path, 'prescribed_normal_displacement is read with em_fdfd_bor or em_fdfd_3d '
                                               'optics only'))
        return issues
    try:
        optical_mesh = vctx.spec.mesh_of(optical).kind
    except KeyError:   # reported by the mesh checks
        optical_mesh = None
    if optical_mesh not in (None, TRIANGLE_MESH):
        issues.append(Issue('error', path, f"em_fdfd_bor '{name}' runs on a {optical_mesh} mesh: the optomechanical "
                                           'overlap needs its finite-element resonance (a triangles mesh)'))
    if solid_3d:
        if solid_mesh not in (None, TETRAHEDRON_MESH):
            issues.append(Issue('error', path, f'a {_SOLID_3D_TYPE} solid pairs with em_fdfd_bor optics on a tetrahedra '
                                               f'mesh only (this one: {solid_mesh})'))
        if values['normalisation'] == 'point':
            issues.append(Issue('error', path, f"normalisation 'point' is not available for a {_SOLID_3D_TYPE} solid: "
                                               "use 'max'"))
    else:
        if not axisymmetric:
            issues.append(Issue('error', path, f"em_fdfd_bor optics need the solid '{physics_spec.name}' axisymmetric "
                                               '(geometry axisymmetric): the drawing is the (r, z) half plane'))
        if solid_mesh not in (None, TRIANGLE_MESH):
            issues.append(Issue('error', path, f"with em_fdfd_bor optics the solid '{physics_spec.name}' runs on a "
                                               f'triangles mesh (this one: {solid_mesh})'))
    planes = mirror_faces(vctx.spec)
    for face in planes:
        if face not in ('y_lo', 'y_hi') or settings.get(f'bc_{face}') not in _BOR_WALL_TYPES:
            issues.append(Issue('error', path, f"{face} is a mirror plane of the model (a symmetry face), but "
                                               f"em_fdfd_bor '{name}' has no pec / pmc wall there (bc_{face} = "
                                               f"{settings.get(f'bc_{face}')!r}): its resonance is not the mirrored "
                                               'one, and m_eff would count the image (x 2); set a pec / pmc z wall, '
                                               'or remove the symmetry face'))
    solids = [entity for material, properties, _ in merged_materials(vctx)
              if properties is not None and any(key in properties for key in ('youngs_modulus', 'c11'))
              for entity in material.selection]
    return issues + half_drawing_issues(vctx, name, settings, solids, path,
                                        silent=held_faces(vctx, physics_spec, FACES, ('fixed',)))   # a clamped end


def _fdfd_3d_pairing_issues(vctx, physics_spec, values, optical, settings, path):
    """em_fdfd_3d optics (optomechanics_3d): errors unless the solid is a solid_mechanics_3d on tetrahedra, for
    normalisation 'point', periodic optical faces, and per model mirror plane (a symmetry face: m_eff x 2) that is no
    symmetric / antisymmetric face of the optics (its resonance would not be the mirrored one)."""
    issues = []
    name = optical.name
    if physics_spec.type != _SOLID_3D_TYPE:
        issues.append(Issue('error', path, f"em_fdfd_3d '{name}' is a 3D resonance: it pairs with a {_SOLID_3D_TYPE} "
                                           f"solid, not the 2D '{physics_spec.name}'"))
        return issues
    solid_mesh = None if vctx.mesh is None else vctx.mesh.kind
    if solid_mesh not in (None, TETRAHEDRON_MESH):
        issues.append(Issue('error', path, f'with em_fdfd_3d optics the {_SOLID_3D_TYPE} solid runs on a tetrahedra '
                                           f'mesh (this one: {solid_mesh}); the optics may use any mesh'))
    if values['normalisation'] == 'point':
        issues.append(Issue('error', path, f"normalisation 'point' is not available for a {_SOLID_3D_TYPE} solid: use "
                                           "'max'"))
    periodic = sorted(face for face in FACES_3D if settings.get(f'bc_{face}') == 'periodic')
    if periodic:
        issues.append(Issue('error', path, f"em_fdfd_3d '{name}' has periodic faces ({', '.join(periodic)}): the g0 "
                                           'overlap of a Bloch resonance is not modelled; close the cell (pec, pmc, '
                                           'cpml or a mirror)'))
    own = own_mirror_faces(optical)
    for face in mirror_faces(vctx.spec):
        if face not in own:
            issues.append(Issue('error', path, f"{face} is a mirror plane of the model (a symmetry face), but "
                                               f"em_fdfd_3d '{name}' has no symmetric / antisymmetric face there "
                                               f"(bc_{face} = {settings.get(f'bc_{face}')!r}): its resonance is not the "
                                               'mirrored one, and m_eff would count the image (x 2); make that optical '
                                               'face a mirror, or remove the symmetry face'))
    return issues


def _validate(vctx, physics_spec, feature_spec, values):
    """Optical physics type and settings (em_modes group_index, mode count), the optics / solid pairing, mirror /
    roller pairing, the reference point inside the domain, the material infos (_material_issues) and the
    subpixel-smoothing note."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if values['normalisation'] == 'point':
        domain = vctx.spec.domain
        if not (0.0 <= values['reference_x'] <= domain.size_x and 0.0 <= values['reference_y'] <= domain.size_y):
            issues.append(Issue('error', path, f"reference point ({values['reference_x']:g}, {values['reference_y']:g}) "
                                               'm lies outside the domain'))
    name = values['optical_physics']   # required 'ref': the generic checks report an empty or unknown name
    optical = next((physics for physics in vctx.spec.physics if physics.name == name), None)
    if optical is None:
        return issues   # the 'ref' check reports it
    if optical.type not in OPTICAL_TYPES:
        issues.append(Issue('error', path, f"optical physics '{name}' is {optical.type}; supported: "
                                           f"{', '.join(OPTICAL_TYPES)}"))
        return issues
    try:
        optical_type = vctx.registry.physics_type(optical.type)
    except KeyError:
        return issues
    settings = vctx.values(optical_type.settings, optical.settings)
    if settings is None:
        return issues
    issues.extend(_pairing_issues(vctx, physics_spec, values, optical, settings, path))
    if optical.type == _MODES_TYPE:
        if not settings.get('group_index'):
            issues.append(Issue('error', path, f"em_modes '{name}' needs group_index on: the ring conversion d omega = "
                                               '-(C0 / n_group) d beta needs the group index'))
        if values['optical_mode'] > settings.get('n_modes', values['optical_mode']):
            issues.append(Issue('error', path, f"optical_mode {values['optical_mode']} exceeds n_modes "
                                               f"{settings.get('n_modes')} of '{name}'"))
        if settings.get('bend_radius') and settings.get('bend_model') == 'conformal':
            issues.append(Issue('info', path, f"'{name}' uses the conformal bend map: the overlaps use its mapped "
                                              'permittivity, an approximation second order in the mode width / R '
                                              "(bend_model 'exact' has none)"))
        issues.extend(_quality_from_issues(physics_spec, values, path))
        if values['optical_normalisation'] == 'open':
            issues.append(Issue('error', path, f"optical_normalisation 'open' needs a resonance (em_fdfd_ez / _hz / "
                                               f"_bor / _3d): '{name}' is em_modes, whose waveguide modes are "
                                               "normalised by their power (use 'automatic')"))
    else:
        if values.get('quality_from'):
            issues.append(Issue('info', path, 'quality_from enters only the column mechanical_quality here: '
                                              'brillouin_gain is that of a waveguide mode (em_modes) and reads nan'))
        if values.get('mechanical_quality_factor') is not None:
            issues.append(Issue('info', path, 'mechanical_quality_factor enters only the column mechanical_quality '
                                              'here: brillouin_gain is that of a waveguide mode (em_modes) and reads '
                                              'nan'))
        if values['scattering'] == 'backward':
            issues.append(Issue('error', path, f"scattering backward needs an em_modes optical physics ('{name}' is "
                                               f'{optical.type}): the phonon k_z = 2 beta of a guided mode'))
    if values['scattering'] == 'backward':
        issues.extend(_backward_issues(physics_spec, feature_spec, values, path))
    elif values['scattering'] == 'counter_propagating':
        issues.extend(_counter_propagating_issues(vctx, physics_spec, values, optical, settings, path))
    if physics_spec.type != _SOLID_3D_TYPE:   # the material preview is the 2D drawing
        issues.extend(_material_issues(vctx, path, values, optical))
        issues.extend(_crystal_mirror_issues(vctx, physics_spec, values, path))
    elif optical.type == _FDFD_3D_TYPE:   # full crystal tensors are read (em_fdfd_bor: isotropic p only)
        issues.extend(_crystal_mirror_issues(vctx, physics_spec, values, path))
    if name in subpixel_smoothing_physics(vctx.spec, vctx.registry)[0]:
        issues.append(Issue('info', path, f"subpixel smoothing averages the interface permittivity of '{name}', the g0 "
                                          'overlap keeps the staircase: its moving-boundary jumps and photoelastic '
                                          "permittivity are the unsmoothed cell values (the build's material "
                                          'assignment), the fields, D_n and the mode energy those of the smoothed '
                                          'solve; the face sum is then not the exact first-order change of the smoothed '
                                          'operator (first order in the cell size, as without smoothing)'))
    faces = FACES_3D if physics_spec.type == _SOLID_3D_TYPE else FACES
    rollers = held_faces(vctx, physics_spec, faces)   # roller / symmetry / fixed faces
    for face in faces:
        if settings.get(f'bc_{face}') in MIRROR_SIGNS and face not in rollers:
            issues.append(Issue('warning', path, f"optical face {face} of '{name}' is a mirror, but no solid roller "
                                                 'or symmetry holds that face: the mirrored vibration modes are not '
                                                 'the even ones the optical mirror implies'))
    return issues


OPTOMECHANICAL_COUPLING_FEATURE = FeatureType(
    'optomechanical_coupling', 'Optomechanical coupling', 'monitor', None, params=_PARAMS, result_kind='table',
    description=_DESCRIPTION,
    summary="Computes how strongly each vibration mode shifts the frequency of a light mode (vacuum coupling rate "
            "g0) in an 'Optomechanics' study.",
    apply=_apply, result=_result, validate=_validate,
    grids=(TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH),   # element solids: em_fdfd_bor / em_fdfd_3d optics
    located_refs=(('optical_physics', (_FDFD_3D_TYPE,)),),   # optomechanics_3d locates the solid at the optical samples
    result_studies=OPTOMECHANICAL_STUDIES)


def register_optomechanics_templates(registry, em_types):
    """Templates silicon_ring_breathing_g0 (with em_modes), silicon_disk_wgm_g0 and silicon_disk_sideband_cooling (with
    em_fdfd_hz)."""
    if _MODES_TYPE in em_types:
        registry.register_template(
            'silicon_ring_breathing_g0', SILICON_RING_G0_LABEL, SILICON_RING_G0_DESCRIPTION,
            silicon_ring_breathing_g0_spec,
            summary='How strongly the vibrations of a suspended silicon waveguide (as in a ring resonator) shift the '
                    'frequency of its light: the vacuum optomechanical coupling rate of every vibration mode.')
    if _FDFD_HZ_TYPE in em_types:
        registry.register_template(
            'silicon_disk_wgm_g0', SILICON_DISK_G0_LABEL, SILICON_DISK_G0_DESCRIPTION, silicon_disk_wgm_g0_spec,
            summary='How strongly the vibrations of a small silicon disk shift the frequency of its whispering-gallery '
                    'light resonance: the vacuum optomechanical coupling rate of every vibration mode.')
        registry.register_template(
            'silicon_disk_sideband_cooling', SILICON_DISK_COOLING_LABEL, SILICON_DISK_COOLING_DESCRIPTION,
            silicon_disk_sideband_cooling_spec,
            summary='Laser cooling of a vibration of a small silicon disk: light tuned just below the optical '
                    'resonance takes energy out of the motion. Phonon number left at each laser frequency.')


def optomechanics_cases(em_types):
    """Self-test cases (imported here, called by definition's loader): the CPU overlap, crystal tensor and Brillouin
    cases, plus the em_modes model chains when em_modes is registered and the em_fdfd_bor / em_fdfd_3d model runs when
    they are."""
    from .selftests_brillouin import BRILLOUIN_CASES, BRILLOUIN_CHAIN_CASES
    from .selftests_optomechanics import OPTOMECHANICS_CASES, OPTOMECHANICS_CHAIN_CASES
    from .selftests_optomechanics_3d import OPTOMECHANICS_3D_CASES
    from .selftests_optomechanics_bor import OPTOMECHANICS_BOR_CASES
    from .selftests_optomechanics_crystal import CRYSTAL_CASES
    from .selftests_optomechanics_fem import OPTOMECHANICS_FEM_CASES
    from .selftests_optomechanics_open import (OPTOMECHANICS_OPEN_3D_CASES, OPTOMECHANICS_OPEN_BOR_CASES,
                                               OPTOMECHANICS_OPEN_CASES)
    return (OPTOMECHANICS_CASES + CRYSTAL_CASES + BRILLOUIN_CASES + OPTOMECHANICS_FEM_CASES
            + (OPTOMECHANICS_CHAIN_CASES + BRILLOUIN_CHAIN_CASES if _MODES_TYPE in em_types else ())
            + (OPTOMECHANICS_OPEN_CASES if _FDFD_HZ_TYPE in em_types else ())
            + (OPTOMECHANICS_BOR_CASES + OPTOMECHANICS_OPEN_BOR_CASES if _BOR_TYPE in em_types else ())
            + (OPTOMECHANICS_3D_CASES + OPTOMECHANICS_OPEN_3D_CASES if _FDFD_3D_TYPE in em_types else ()))
