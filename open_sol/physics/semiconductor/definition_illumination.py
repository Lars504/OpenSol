"""Model-layer feature illumination of drift_diffusion (illumination.py: pairs of sunlight or another spectrum absorbed
behind a flat lit face), its table, scalar outputs and validation; imported by definition.py."""
import numpy as np

from ...core.constants import FACE_LABELS_3D, FACES, FACES_3D, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate
from ...core.mirror import mirror_faces
from ...model.definition_helpers import evaluates_to, merged_materials
from ...model.expressions import is_identifier
from ...model.schema import FeatureType, Issue, Param, feature_path
from .definition_circuit import AC_FACTOR_PARAM
from .definition_transient import constant_waveform, feature_waveform, validate_waveform, waveform_params
from .illumination import (_BLOCK_VALUES, BLACK_BODY, ILLUMINATION_SCALARS, SINGLE_WAVELENGTH, SPECTRA, SUN_SOLID_ANGLE,
                           SUN_TEMPERATURE, TABLE, TRANSPARENT, Optics, illuminate, library_curve, light_warnings,
                           sorted_columns, spectrum, table_curve)

ILLUMINATION_FEATURE = 'illumination'
_COLUMNS = {'absorbed_current_density': 'A/m^2', 'generated_current_density': 'A/m^2', 'incident_power_density': 'W/m^2',
            'reflected_share': '1', 'transmitted_share': '1'}
# float64 blocks of (cells along the light, wavelengths) at once: optical depth in front and behind, factors, sum
_WORK_BLOCKS = 6


# ---- the light and the materials ----
def _own_curve(values):
    """AbsorptionCurve of absorption_table or library_material, None for the materials' own."""
    if values['absorption_table'] is not None:
        return table_curve(values['absorption_table'])
    return library_curve(values['library_material']) if values['library_material'] else None


def _light(values, curves):
    return spectrum(values['spectrum'], curves, incident_power=values['incident_power'],
                    temperature=values['black_body_temperature'], solid_angle=values['solid_angle'],
                    rows=values['spectrum_table'], wavelength=values['wavelength'],
                    longest_wavelength=values['longest_wavelength'])


def _optics(values, light):
    """Optics of the feature values: the reflection table (its end values beyond its ends) before the number."""
    wavelength = light.wavelength
    if values['reflectance_table'] is None:
        reflected = np.full(wavelength.size, float(values['reflectance']))
    else:
        reflected = np.interp(wavelength, *sorted_columns(values['reflectance_table'], 'reflectance_table'))
    longest = values['longest_wavelength']
    return Optics(light, 1.0 - reflected, float(values['back_reflectance']), float(values['front_internal_reflectance']),
                  np.ones(wavelength.size) if longest is None else (wavelength < longest).astype(np.float64))


def _region_cells(ctx, region):
    """Host full-grid bool mask of a MaterialRegion."""
    from ...core.backend import to_host
    return np.array(to_host(ctx.region_mask(region) if region.mask is None else region.mask), dtype=bool)


def _apply(ctx, solver, feature_spec, values, selection):
    """Absorption curve index of every cell, the light, and the rate as a generation of the solver."""
    from ...core.backend import to_host
    own, libraries = _own_curve(values), {material.name: material.library for material in ctx.spec.materials}
    window, curves, known = solver.window, [], {}
    selected = np.array(to_host(ctx.domain_mask(selection.entities)))
    media, shade = np.full(selected.shape, TRANSPARENT), np.zeros(selected.shape, dtype=bool)
    makes_pairs = np.zeros(selected.shape, dtype=bool)
    for region in ctx.material_regions:
        cells = _region_cells(ctx, region)
        semiconductor = region.properties.get('n_intrinsic') not in (None, 0, 0.0)
        curve, problem = (own if semiconductor else None), None
        if curve is None and libraries.get(region.name):
            try:
                curve = library_curve(libraries[region.name])
            except ValueError as error:   # a transparent window or an insulator: no absorption
                problem = str(error)
        if curve is None:
            if semiconductor and np.any(cells & selected):
                raise ValueError(f"illumination '{feature_spec.name}': no absorption data of material '{region.name}': "
                                 f'{problem or "it is no library material: set library_material or absorption_table"}')
            continue
        if curve.label not in known:
            known[curve.label] = len(curves)
            curves.append(curve)
        media[cells & selected] = known[curve.label]
        if semiconductor:
            makes_pairs |= cells
        shade |= cells & ~selected
    if not curves:
        raise ValueError(f"illumination '{feature_spec.name}': no selected domain absorbs light")
    lit = illuminate(feature_spec.name, solver.system, media[window].ravel(), shade[window].ravel(),
                     makes_pairs[window].ravel(), values['lit_face'], curves, _optics(values, _light(values, curves)))
    rate = np.zeros(selected.shape, dtype=np.float32)
    rate[window] = lit.rate.reshape(rate[window].shape)
    waveform, factor = feature_waveform(ctx, values, 'time_factor')
    solver.add_generation(solver.xp.asarray(selected), rate, waveform if waveform is not None
                          else constant_waveform(factor), values['ac_factor'])
    solver.illuminations.append(lit)
    return lit


def _result(session, solver, lit, feature_spec, options):
    report = lit.report(solver.system)
    return {'kind': 'table', 'columns': ['feature', *_COLUMNS], 'units': ['', *_COLUMNS.values()],
            'rows': [[lit.name, *(float(report[key]) for key in _COLUMNS)]],
            **{key: float(report[key]) for key in _COLUMNS}}


def illumination_scalar_names(physics_spec) -> list:
    """Scalar outputs of the enabled illumination features (illumination.ILLUMINATION_SCALARS)."""
    return [f'{prefix}{feature.name}' for feature in physics_spec.features
            if feature.enabled and feature.type == ILLUMINATION_FEATURE and is_identifier(feature.name)
            for prefix in ILLUMINATION_SCALARS]


# ---- validation ----
def _validate(vctx, physics_spec, feature_spec, values):
    """The same light as the build makes, per absorption curve of the selected semiconductors."""
    path, issues = feature_path(physics_spec, feature_spec), list(validate_waveform(vctx, physics_spec, feature_spec,
                                                                                    values) or [])
    face = values['lit_face']
    valid = FACES_3D if vctx.spec.is_3d else ('y_lo', 'y_hi') if physics_spec.settings.get(
        'geometry') == 'axisymmetric' else FACES
    if face not in valid:
        issues.append(Issue('error', path, f"lit_face '{face}' is not a flat face of this model: {', '.join(valid)}"))
    mirrored = sorted(other for other in mirror_faces(vctx.spec) if other[0] == face[0])
    if mirrored:
        issues.append(Issue('error', path, f"the light runs into the mirror plane {', '.join(mirrored)}: its image would "
                                           'be lit from behind. Draw the whole depth of the device'))
    if values['absorption_table'] is not None and values['library_material']:
        issues.append(Issue('error', path, 'set library_material or absorption_table, not both'))
        return issues
    for name, kind in (('spectrum_table', TABLE), ('wavelength', SINGLE_WAVELENGTH), ('incident_power',
                                                                                      SINGLE_WAVELENGTH)):
        if values['spectrum'] == kind and values[name] is None:
            issues.append(Issue('error', path, f"spectrum '{kind}' needs {name}"))
    if values['back_reflectance'] * values['front_internal_reflectance'] >= 1.0:
        issues.append(Issue('error', path, 'back_reflectance and front_internal_reflectance are both 1: light that is '
                                           'not absorbed would never leave'))
    if any(issue.level == 'error' for issue in issues):
        return issues
    try:
        own = _own_curve(values)
        curves, problems, unknown = [own] if own is not None else [], [], False
        if own is None:
            for material, properties, _ in merged_materials(vctx):
                if properties is None:   # reported at the material
                    unknown = True
                elif material.selection and evaluates_to(properties.get('n_intrinsic'), vctx.parameters,
                                                         lambda value: value > 0.0):
                    if not material.library:
                        problems.append(f"material '{material.name}' is no library material")
                        continue
                    try:
                        curves.append(library_curve(material.library))
                    except ValueError as error:
                        problems.append(str(error))
        if not curves:
            return issues if unknown else issues + [Issue('error', path, 'no absorption data: ' + (
                '; '.join(problems) or 'no semiconductor') + '. Set library_material or absorption_table')]
        light = _light(values, curves)
        if values['reflectance_table'] is not None and max(
                sorted_columns(values['reflectance_table'], 'reflectance_table')[1]) > 1.0:
            raise ValueError('reflectance_table: the reflected share must be 0 to 1')
    except ValueError as error:
        return issues + [Issue('error', path, str(error))]
    return issues + [Issue('warning', path, text) for text in light_warnings(values['spectrum'], light, curves,
                                                                            values['longest_wavelength'])]


def _memory(values, n_selected_cells, mesh):
    return MemoryEstimate.from_items(host_items=[
        ('illumination: rate (float64 + float32) and material per cell (int64, 3 bool)',
         (2 * FLOAT64_BYTES + FLOAT32_BYTES + 3) * int(mesh.n_cells)),
        ('illumination: blocks of cells x wavelengths', _WORK_BLOCKS * FLOAT64_BYTES * _BLOCK_VALUES)])


_LIGHT_TABLE = (('wavelength', 'm'), ('irradiance', 'W/m^3'))
_BLACK = (('spectrum', (BLACK_BODY,)),)
FEATURE = FeatureType(
    ILLUMINATION_FEATURE, 'Illumination (sunlight, lamp, laser)', 'domain_condition', 'domain',
    params=(
        Param('lit_face', 'choice', 'y_hi', choices=FACES_3D, choice_labels=tuple(FACE_LABELS_3D.items()),
              label='Lit face',
              help='Face of the model the light comes from, straight along that axis. The depth counts from the first '
                   'selected absorbing cell, not from the face: air or a glass in front is transparent.',
              tip='Side of the model that faces the light.'),
        Param('spectrum', 'choice', SPECTRA[0], choices=SPECTRA, label='Spectrum',
              choice_labels=((SPECTRA[0], 'Sunlight on the ground (AM1.5G)'), (BLACK_BODY, 'Black body'),
                             (TABLE, 'Table'), (SINGLE_WAVELENGTH, 'One wavelength')),
              help="'am15g': the global reference spectrum ASTM G173-03, 280 to 4000 nm, 1000.37 W/m^2 (2002 published "
                   "rows); 'black_body': Planck at black_body_temperature seen under solid_angle; 'table': "
                   "spectrum_table; 'single_wavelength': a laser of `wavelength` and incident_power.",
              tip='Colour mix of the light: standard sunlight, an ideal hot body, your own table, or a laser.'),
        Param('incident_power', 'float', None, optional=True, label='Incident power', unit='W/m^2', min=0.0,
              min_exclusive=True,
              help='Scales the whole spectrum to this power per lit area. Empty: the spectrum as it is (am15g 1000.37, '
                   'black body at the defaults 1361 = sunlight above the air). Solar cell tests: 1000.',
              tip='Power of the light per square metre, all colours together. Empty keeps the power of the spectrum.'),
        Param('wavelength', 'float', None, optional=True, label='Wavelength', unit='m', min=0.0, min_exclusive=True,
              visible_if=(('spectrum', (SINGLE_WAVELENGTH,)),), help='Vacuum wavelength of single_wavelength.',
              tip='Wavelength of the laser in vacuum.'),
        Param('black_body_temperature', 'float', SUN_TEMPERATURE, label='Black body temperature', unit='K', min=0.0,
              min_exclusive=True, visible_if=_BLACK, help='5772 K: the effective temperature of the sun.',
              tip='Temperature of the glowing body; the sun has 5772 K.'),
        Param('solid_angle', 'float', float(f'{SUN_SOLID_ANGLE:.5g}'), label='Solid angle of the source', unit='sr',
              min=0.0, min_exclusive=True, visible_if=_BLACK,
              help='Solid angle the source fills seen from the device; power = solid_angle / pi x sigma T^4. Default: '
                   'the sun from the earth.', tip='How large the source looks from the device. Default: the sun in the sky.'),
        Param('spectrum_table', 'table', None, optional=True, label='Spectrum table', columns=_LIGHT_TABLE, min=0.0,
              visible_if=(('spectrum', (TABLE,)),),
              help='Rows [wavelength, spectral irradiance], the wavelengths increasing; 1 W/(m^2 nm) = 1e9 W/m^3. Linear '
                   'between the rows, dark outside.',
              tip='Wavelengths and the power per area and wavelength there.'),
        Param('reflectance', 'float', 0.0, label='Reflected share', unit='1', min=0.0, max=1.0,
              help='R of the front at every wavelength. Default 0: no reflection at all (bare silicon reflects 0.3 to '
                   '0.5, with one coating about 0.1).',
              tip='Share of the light the front throws back. 0 means that all light enters.'),
        Param('reflectance_table', 'table', None, optional=True, label='Reflected share by wavelength', min=0.0,
              columns=(('wavelength', 'm'), ('reflectance', '1')),
              help='Rows [wavelength, R] in place of reflectance, e.g. from thin_film or rcwa; linear, the end values '
                   'beyond the ends.',
              tip='Reflected share for each wavelength; replaces the single number.'),
        Param('back_reflectance', 'float', 0.0, label='Reflected share of the back', unit='1', min=0.0, max=1.0,
              help='R_b where the absorbing region ends: light comes back through it. 0: what arrives there is lost.',
              tip='Share of the light a mirror at the back sends through the device again.'),
        Param('front_internal_reflectance', 'float', 0.0, label='Reflected share of the front from inside', unit='1',
              min=0.0, max=1.0,
              help='R_i of returning light at the front; with back_reflectance all passes are summed (straight paths, no '
                   'interference).',
              tip='Share of the returning light that the front keeps inside.'),
        Param('library_material', 'str', '', label='Absorption of library material',
              help='Library name whose extinction table gives alpha = 4 pi k / lambda in every selected semiconductor, '
                   'e.g. silicon (0.25 to 1.45 um at 300 K). Empty: the library entry of each material itself.',
              tip='Takes the absorption of this library material. Empty: each material uses its own library entry.'),
        Param('absorption_table', 'table', None, optional=True, label='Absorption table', min=0.0,
              columns=(('wavelength', 'm'), ('absorption_coefficient', '1/m')),
              help='Rows [wavelength, alpha] for every selected semiconductor (1/cm = 100 1/m), linear between them; '
                   'below the first its value, beyond the last none.',
              tip='Your own absorption data instead of a library material.'),
        Param('longest_wavelength', 'float', None, optional=True, label='Longest wavelength that makes pairs', unit='m',
              min=0.0, min_exclusive=True,
              help='Longer waves are absorbed without a pair (free carriers). Empty: every absorbed photon makes one '
                   'pair.',
              tip='Limit above which absorbed light makes no carriers. Empty: no limit.'),
        Param('time_factor', 'float', 1.0, label='Time factor', unit='1', time_dependent=True,
              help='Factor of the light in time (the waveform base); 0 = dark.',
              tip='Multiplies the light; may change in time.'), AC_FACTOR_PARAM)
    + waveform_params('time_factor', '1', 'light'),
    result_kind='table',
    summary='Shines sunlight, a lamp or a laser on a flat face of a solar cell or photodiode and creates the '
            'electron-hole pairs where the light is absorbed.',
    description='Pair generation G = (1 - R) int alpha Phi exp(-alpha x depth) dlambda on the selected domains, the mean '
                'over each cell or element exact in the depth (thick top cells keep all blue light); added to '
                'generation_ext like `generation`. Every row of the spectrum and of the absorption data is a node, '
                'between them 2 nm steps. One pair per absorbed photon. Select everything that absorbs in the path of '
                'the light: the contact layers too (their pairs are lost) and, on tensor meshes, windows and mirrors of '
                'library materials with an absorption table (only semiconductors make pairs). Selected insulators '
                'without one and everything unselected are transparent; an unselected absorbing library material in '
                'front is refused. A partly covered cell: select the uncovered part alone. Straight light without '
                'diffraction, interference or scattering (no light trapping beyond the two inner reflections): for '
                'those take the absorbed power of fdfd or rcwa through em_semiconductor_generation. Tensor meshes: a '
                'stack of several materials; triangles and tetrahedra: one material in a box. Table and scalar outputs '
                'of the light at time factor 1, per lit area: absorbed_current_density = q x pairs, the largest '
                'possible photocurrent; generated_current_density without the pairs in contact cells; '
                'incident_power_density of the whole spectrum (efficiency = largest I V / (this x area)); '
                'reflected_share and transmitted_share of that power.',
    apply=_apply, result=_result, validate=_validate, memory_estimate=_memory,
    grids=(TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH))
