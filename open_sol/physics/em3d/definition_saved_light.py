"""Model-layer definition of saved_light, the feature of em_fdfd_3d on tetrahedra that writes its resonances into a file
for the optomechanical coupling of another model, and what the reading side checks of a file before a run (no cupy at
module level)."""
import json
import math
import os

from ...core.constants import C0, TETRAHEDRON_MESH
from ...core.memory_estimate import MemoryEstimate
from ...model.definition_helpers import EXPORT_CLASH_NOTE, merged_materials
from ...model.schema import EIGENFREQUENCY_STUDY, OPTOMECHANICS_STUDY, FeatureType, Issue, Param, feature_path
from ..em.memory_estimates import _study_values
from .saved_light import EXTENSION, changed_sections, model_record, write_light

SAVED_LIGHT_FEATURE = 'saved_light'
SAVED_LIGHT_STUDIES = (EIGENFREQUENCY_STUDY, OPTOMECHANICS_STUDY)
COLUMNS = ('resonance', 'wavelength', 'frequency', 'q_factor', 'pml_fraction', 'absorption_rate')
_UNITS = ('1', 'm', 'Hz', '1', '1', 'rad/s')
_INDEX_RTOL = 0.01                 # refractive index of the solid's material against the file's
_PARENTS = 3                       # folders above the file in which the light model is looked for

_PARAMS = (
    Param('n_resonances', 'int', 0, label='Resonances to save', min=0, max=100,
          help='The first n resonances of the solve (nearest the target first), under their numbers there; 0 = all. '
               'About 10 MB each and 3 MB for the mesh per 100 000 elements of the window (quadratic elements). With 2 '
               'or more the coupling that reads the file also says when another one couples much better.',
          tip='How many light resonances go into the file, starting with the first in the list (0 = all).\n\n'
              'With 2 or more the program compares them where the file is used and says if another one fits better.'),
)
_DESCRIPTION = (
    'Writes the solved resonances into the run directory as <feature>' + EXTENSION + f' ({EXPORT_CLASH_NOTE}), for an '
    'optomechanical_coupling of another model (light_source file): light and vibrations then need not fit into the '
    'memory together, and the light may be a half, quarter or eighth of the structure while the solid is drawn in '
    'full. From a script Results.save_light(path) writes the same file without the feature. em_fdfd_3d on tetrahedra '
    'only, no periodic faces, no off-diagonal permittivity. The file (numpy .npz without pickles) holds the mesh of '
    'the window without perfect conductors, region names, relative permittivity per element, the Nedelec coefficients '
    '(complex, exp(+j omega t)), and per resonance omega [rad/s], Q and its limit, the closed energy, the norm of the '
    'open form over the absorbing layers, the absorption rate; the mirror planes with the parity of the light, a '
    'digest of its content and of the geometry, materials, mesh, physics and parameters of the light model. In '
    f"a sweep it is that of the last value. Result 'table', one row per resonance: {', '.join(COLUMNS)}; extras "
    'export_file, size [bytes], mirror_planes, digest.')


def _apply(ctx, solver, feature_spec, values, selection):
    return dict(values)


def _result(session, solver, values, feature_spec, options):
    data, header = write_light(solver, values['n_resonances'], model_record(session.spec, solver.name),
                               session.parameters)
    rows = [[number, mode['wavelength'], mode['omega'][0] / (2.0 * math.pi), float(mode['q_factor']),
             float(mode['pml_fraction']), math.nan if mode['absorption_rate'] is None else mode['absorption_rate']]
            for number, mode in enumerate(header['modes'], start=1)]
    return {'kind': 'table', 'columns': list(COLUMNS), 'units': list(_UNITS), 'rows': rows, 'size': len(data),
            'mirror_planes': [f"{plane['axis']}_{plane['side']}" for plane in header['mirror_planes']],
            'digest': header['digest'], 'export_file': feature_spec.name + EXTENSION, 'export_bytes': data}


def _validate(vctx, physics_spec, feature_spec, values):
    path, settings = feature_path(physics_spec, feature_spec), physics_spec.settings
    settings = settings if isinstance(settings, dict) else {}
    periodic = sorted(f'{axis}' for axis in 'xyz' if settings.get(f'bc_{axis}_lo') == 'periodic')
    if periodic:
        return [Issue('error', path, f"periodic faces along {', '.join(periodic)}: the coupling of a Bloch resonance "
                                     'to vibrations is not modelled, so nothing could read the file')]
    return []


def saved_light_bytes(mesh, unknowns) -> tuple:
    """(bytes of the mesh, of one resonance) in a file of the elements of a mesh estimate (all taken as window)."""
    return int(24 * (mesh.n_nodes + mesh.n_elements)), int(16 * unknowns)


def _memory(values, n_selected_cells, mesh, context):
    """Host: the arrays of the file and the file itself."""
    from .definition_fdfd3d import nedelec_unknowns
    settings, study = context.physics_spec.settings, _study_values(context)
    solved = int(study.get('n_resonances') or study.get('n_optical_resonances') or 1)
    count = min(int(values['n_resonances']) or solved, solved)
    parts = saved_light_bytes(mesh, nedelec_unknowns(mesh, settings))
    return MemoryEstimate.from_items(host_items=(
        ('saved light: mesh and fields, as arrays and as the file', 2 * (parts[0] + count * parts[1])),))


SAVED_LIGHT = FeatureType(
    SAVED_LIGHT_FEATURE, 'Light for another model (file)', 'monitor', None, params=_PARAMS, min_entities=0,
    result_kind='table', description=_DESCRIPTION,
    summary='Writes the light resonances into a file that the optomechanical coupling of another model can read: solve '
            'the light once, on a quarter of the structure, and use it with the full vibrating body.',
    apply=_apply, result=_result, validate=_validate, memory_estimate=_memory, memory_estimate_context=True,
    grids=(TETRAHEDRON_MESH,), result_studies=SAVED_LIGHT_STUDIES)


# ---- the reading side, before a run ----
def stale_issues(light, folder, path) -> list:
    """Warning when the light model, found by its file name beside the reading model (folder) or the file or in a folder
    above it, is no longer what was solved."""
    record = light.header['source']
    if not record.get('file'):
        return []
    places, above = [folder or os.getcwd()], os.path.dirname(light.path)
    for _ in range(_PARENTS + 1):
        places.append(above)
        above = os.path.dirname(above)
    file = next((os.path.join(place, record['file']) for place in places
                 if os.path.isfile(os.path.join(place, record['file']))), None)
    if file is None:
        return []
    from ...model.spec import ModelSpec
    try:
        with open(file, encoding='utf-8-sig') as stream:
            spec = ModelSpec.from_dict(json.load(stream))
        changed = changed_sections(record, spec, light.header['physics'])
    except (OSError, ValueError, KeyError, StopIteration):
        return []
    if not changed:
        return []
    return [Issue('warning', path, f"{light.name} is not the light of {record['file']} as it is now: "
                                   f"other {', '.join(changed)} than when it was solved (a parameter may have been set "
                                   'for the run). Solve and save the light again if the change matters')]


def material_issues(vctx, light, path, piezoelectric) -> list:
    """Where a part of the light model has the name of an object here, the refractive index of its material against that
    of the file (at the frequency of the light): the coupling uses the file's."""
    from ..em.definition_common import _complex_index
    properties = vctx.registry.physics_type('em_fdfd_3d').material_properties
    wavelength, indices = light.header['solved_wavelength'], {}
    for material, own, poles in merged_materials(vctx):
        given = own is not None and (poles or any(own.get(name) is not None
                                                  for name in ('eps_r', 'eps_xx', 'eps_yy', 'eps_zz')))
        for name in material.selection:
            indices[name] = (material.name, abs(complex(_complex_index(
                material, vctx.parameters, properties, [wavelength])[0]))) if given else None
    issues = []
    for region in light.header['regions']:
        found = indices.get(region['name'])
        if not region['name'] or found is None or not math.isfinite(found[1]) or len(region['eps']) != 1:
            continue
        saved = math.sqrt(max(abs(complex(*value)) for value in region['eps'][0]))
        if abs(found[1] / saved - 1.0) > _INDEX_RTOL:
            issues.append(Issue('info' if piezoelectric else 'warning', path,
                                f"'{region['name']}' has refractive index {saved:.5g} in {light.name}, its material "
                                f"'{found[0]}' here {found[1]:.5g} at {C0 / wavelength / 1e12:.4g} THz: the coupling "
                                'uses that of the file' + (' (eps_r of a piezoelectric solid is its static one)'
                                                      if piezoelectric else '')))
    return issues
