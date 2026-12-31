"""One resonance of em_fdfd_3d on tetrahedra as the readers of its field take it (TetrahedraLight), from the solved
physics or from a file that carries it into another model: writing, reading and checking that file (host numpy)."""
# File (.npz without pickles, uncompressed): 'header', the UTF-8 bytes of a JSON text, and the arrays it lists with
# their sha256. Everything lies on the elements of the window that are no perfect conductor, in the order of the solve
# (ascending nodes kept), so fem.mesh3d.build_tetrahedron_mesh finds the same edges, faces and dofs again:
#   points (n, 3) [m], tets (m, 4), region (m,) into region_names, eps_index (m,) into eps_table (k, 3) relative
#   permittivities at the frequency the solve was aimed at, edge_midpoints (n_edges, 3) [m] of a curved mesh,
#   mode_<k> (n_dofs,): Nedelec coefficients of resonance k (1-based, numbered as in the solve; real if the field is).
# What the elements alone cannot give is in the header: per resonance the closed energy of the drawn part (a check of
# what is read), the open norm over the whole domain with its absorbing layers (or why it does not exist), Q, its limit,
# the shares of energy and the absorption rate; the mirror planes with the parity of the light; what was solved.
# Fields ~ exp(+j omega t), exp(-j k r); omega [rad/s] is complex, its imaginary part > 0 for a decay. Dofs of degree 2
# take 6.4 numbers of 16 B per element, the mesh about 30 B: 10 MB per resonance and 3 MB for 100 000 elements.
#
# Mirror images: a mode even or odd under a reflection R has E(R x) = +- R E(x), so every product E_a E_b that the
# coupling reads is known on the image without the parity. A parity that does not fit the field therefore shows in no
# coupling; `mirror_plane_problem` asks the field itself (odd, 'antisymmetric': no tangential E on the plane; even,
# 'symmetric': no normal E).
import functools
import hashlib
import io
import json
import math
import os
import zipfile
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0, EPS0
from ...core.model_check import model_check_of
from ..em.eigenfrequency import EigenSolve, Resonance
from ..em.open_norm import OpenNormError, nedelec_energy
from .absorbed_light import absorption_rate, resonance_coefficients

FORMAT, VERSION = 'open_sol.saved_light', 1
EXTENSION = '.light.npz'
UNITS = {'length': 'm', 'omega': 'rad/s', 'field': 'V/m, any scale', 'energy': 'J, of that field',
         'phasor': 'exp(+j omega t)'}
MIRROR_KINDS = ('symmetric', 'antisymmetric')
ENERGY_RTOL = 1e-3            # recomputed against stored energy: a file whose numbers no longer belong together
UNIT_RTOL = 1e-9              # wavelength against 2 pi C0 / Re omega
PARITY_SHARE = 0.5            # share of |E|^2 on a mirror plane in the components that vanish for the parity
_SECTIONS = ('geometry', 'materials', 'mesh', 'physics', 'parameters')
_TWO_PI = 2.0 * math.pi
_CHUNK = 1 << 12              # elements per block of the energy check


class SavedLightError(ValueError):
    """A file of a saved resonance that is missing, no such file, damaged or of another version; the text says which."""


@dataclass(frozen=True, eq=False)
class TetrahedraLight:
    """A resonance on tetrahedra (module header): Nedelec coefficients (n_dofs,) of dofs on mesh, diagonal complex
    relative permittivity (m, 3) per element, usable (m,) bool: window elements that are no perfect conductor;
    open_norm() -> U of the open form (OpenNormError: why there is none); energy: the closed one of the drawn part as it
    was saved (None: solved just now)."""
    name: str
    resonance: object
    mesh: object
    dofs: object
    coefficients: np.ndarray
    element_eps: np.ndarray
    usable: np.ndarray
    open_norm: object
    energy: float | None = None


def solved_light(optical, number) -> TetrahedraLight:
    """TetrahedraLight of resonance `number` (1-based) of the last eigen solve of a FEMResonancePhysics3D; ValueError
    for a Bloch resonance, a missing one and (a refusal of the model check) a permittivity that is not diagonal."""
    fem = optical.fem
    if optical.eigen_solve is None:
        raise ValueError(f"optical physics '{optical.name}' has no eigenfrequency solve")
    resonance = resonance_of(optical, number)
    if fem.bloch is not None:
        raise ValueError(f"optical physics '{optical.name}': the optomechanical overlap of a Bloch resonance "
                         '(periodic faces) is not modelled')
    if fem.element_tensors(fem.omega) is not None:
        model_check_of(fem).refuse(
            f"optical physics '{optical.name}': the optomechanical overlap knows a diagonal permittivity only, but a "
            'material has off-diagonal entries or a gyration',
            'the overlap integrals and the energy use the diagonal alone, so the coupling is off by about the ratio '
            'of the off-diagonal entries to the diagonal', key='optomechanics tensor permittivity')
    element_eps, _, pec = fem.element_materials(fem.omega)
    usable = np.asarray(fem.mesh.window_elements(), dtype=bool) & ~np.asarray(pec, dtype=bool)
    if not usable.any():
        raise ValueError(f"optical physics '{optical.name}': no window element outside PEC")
    return TetrahedraLight(optical.name, resonance, fem.mesh, fem.dofs, resonance_coefficients(fem, resonance),
                           np.asarray(element_eps, dtype=np.complex128), usable,
                           lambda: nedelec_energy(optical, number))


def resonance_of(optical, number):
    """Resonance `number` (1-based) of the last eigen solve of a solved or saved light; ValueError when missing."""
    solve = optical.eigen_solve
    if solve is None:
        raise ValueError(f"optical physics '{optical.name}' has no eigenfrequency solve")
    if not 1 <= number <= len(solve.resonances):
        raise ValueError(f"optical resonance {number} of '{optical.name}' does not exist: "
                         + (f'the file holds {len(solve.resonances)}' if isinstance(optical, SavedLight) else
                            f'the eigen-solve found {len(solve.resonances)} (raise n_optical_resonances)'))
    return solve.resonances[number - 1]


# ---- writing ----
def model_record(spec, physics_name) -> dict:
    """{'model': title, 'file': name of the model file or '', 'digests': {section: sha256}} of what a light model
    draws and solves, to tell later that it was changed."""
    data = spec.to_dict()
    light = next(physics for physics in data['physics'] if physics['name'] == physics_name)
    meshes = [mesh for mesh in data['meshes'] if not light.get('mesh') or mesh['name'] == light['mesh']]
    parts = {'geometry': [data['domain'], data['geometry'], data['selections']], 'materials': data['materials'],
             'mesh': meshes,
             'physics': [light['type'], light['settings'],
                         [feature for feature in light['features']
                          if feature.get('enabled', True) and feature['type'] not in _WITHOUT_EFFECT]],
             'parameters': [[parameter['name'], parameter['expression']] for parameter in data['parameters']]}
    return {'model': str(data.get('title') or ''), 'file': os.path.basename(str(spec.source_file or '')),
            'digests': {name: hashlib.sha256(json.dumps(parts[name], sort_keys=True).encode('utf-8')).hexdigest()
                        for name in _SECTIONS}}


_WITHOUT_EFFECT = ('saved_light', 'resonance_table')   # features that change nothing of the solve


def changed_sections(record, spec, physics_name) -> list:
    """Names of the sections of a model_record that differ in a spec now; ['physics'] when it lacks that physics."""
    if all(physics.name != physics_name for physics in spec.physics):
        return ['physics']
    now = model_record(spec, physics_name)['digests']
    return [name for name in _SECTIONS if record['digests'].get(name) != now[name]]


def write_light(optical, n_resonances=0, source=None, parameters=None) -> tuple:
    """(bytes of the file, header dict) of the first n_resonances (0: all) of the last eigen solve of a
    FEMResonancePhysics3D; source: a model_record, parameters: {name: number} it was solved with."""
    if getattr(optical, 'type_label', None) != 'em_fdfd_3d' or getattr(optical, 'fem', None) is None:
        raise ValueError(f"'{getattr(optical, 'name', optical)}' cannot be saved for another model: only em_fdfd_3d on "
                         'a tetrahedra mesh can (no em_fdfd_3d on a tensor grid, no em_fdfd_bor, no 2D light)')
    if optical.eigen_solve is None or not optical.eigen_solve.resonances:
        raise ValueError(f"'{optical.name}' has no resonance to save: solve it in an eigenfrequency or optomechanics "
                         'study')
    resonances = optical.eigen_solve.resonances
    count = min(int(n_resonances) or len(resonances), len(resonances))
    lights = [solved_light(optical, number) for number in range(1, count + 1)]
    light = lights[0]
    mesh, used = light.mesh, np.flatnonzero(light.usable)
    part, nodes = _part_mesh(mesh, used)
    sub_dofs = _dofs(part, light.dofs.order)
    places = sub_dofs.element_dofs, light.dofs.element_dofs[used]
    eps_table, eps_index = np.unique(light.element_eps[used], axis=0, return_inverse=True)
    arrays = {'points': part.points, 'tets': part.tets, 'region': part.region,
              'eps_table': eps_table, 'eps_index': eps_index.reshape(-1).astype(np.int32)}
    if part.edge_midpoints is not None:
        arrays['edge_midpoints'] = part.edge_midpoints
    modes = []
    for number, light in enumerate(lights, start=1):
        coefficients = np.zeros(sub_dofs.n_dofs, dtype=np.complex128)
        coefficients[places[0]] = light.coefficients[places[1]]
        arrays[f'mode_{number}'] = coefficients if np.any(coefficients.imag) else coefficients.real.copy()
        modes.append(_mode_record(optical, number, light, used))
    header = {
        'format': FORMAT, 'version': VERSION, 'open_sol': _program_version(), 'units': UNITS,
        'physics': optical.name, 'type': 'em_fdfd_3d', 'element_order': int(light.dofs.order),
        'window': [float(value) for value in mesh.window], 'n_solved': len(resonances),
        'solved_wavelength': _TWO_PI * C0 / float(optical.fem.omega),
        'curved': bool(part.curved), 'counts': _counts(part, sub_dofs, light.element_eps[used]),
        'mirror_planes': _mirror_planes(optical.boundary_config, mesh.window),
        'region_names': list(part.region_names), 'regions': _region_records(part, eps_table, arrays['eps_index']),
        'modes': modes, 'source': source or {}, 'parameters': {name: _text(value) for name, value in
                                                               (parameters or {}).items()},
        'arrays': {name: {'shape': list(values.shape), 'dtype': values.dtype.str, 'sha256': _digest(values)}
                   for name, values in arrays.items()}}
    header['digest'] = _header_digest(header)
    text = np.frombuffer(json.dumps(header, ensure_ascii=False).encode('utf-8'), dtype=np.uint8)
    stream = io.BytesIO()
    np.savez(stream, header=text, **arrays)
    return stream.getvalue(), header


def _part_mesh(mesh, used) -> tuple:
    """(TetrahedronMesh of the elements `used` alone, their nodes): the same order of nodes, edges, faces, elements."""
    from dataclasses import replace
    from ...fem.mesh3d import build_tetrahedron_mesh
    nodes, corners = np.unique(mesh.tets[used], return_inverse=True)
    part = build_tetrahedron_mesh(mesh.points[nodes], corners.reshape(-1, 4), mesh.window, mesh.region[used],
                                  mesh.region_names)
    if mesh.curved:
        midpoints = np.empty((part.n_edges, 3))
        midpoints[part.element_edges] = mesh.edge_midpoints[mesh.element_edges[used]]
        part = replace(part, edge_midpoints=midpoints)
    return part, nodes


def _counts(mesh, dofs, element_eps) -> dict:
    pairs = mesh.face_elements[mesh.face_elements[:, 1] >= 0]
    between = (element_eps[pairs[:, 0]] != element_eps[pairs[:, 1]]).any(axis=1)
    return {'nodes': len(mesh.points), 'edges': mesh.n_edges, 'faces': len(mesh.faces), 'elements': mesh.n_elements,
            'dofs': int(dofs.n_dofs), 'interface_faces': int(between.sum())}


def _dofs(mesh, order):
    from ...fem.dofs3d import nedelec_dofs_3d
    return nedelec_dofs_3d(mesh, order)


def _mode_record(optical, number, light, used) -> dict:
    resonance = light.resonance
    try:
        norm, reason = light.open_norm(), ''
    except OpenNormError as exc:
        norm, reason = None, str(exc)
    rate = absorption_rate(optical, number)
    return {'omega': _pair(resonance.omega), 'wavelength': float(resonance.wavelength),
            **{name: _text(getattr(resonance, name)) for name in ('q_factor', 'q_limit', 'pml_fraction',
                                                                 'region_fraction')},
            'energy': float(closed_energy(light)), 'open_norm': None if norm is None else _pair(norm),
            'open_reason': reason, 'absorption_rate': None if rate is None else float(rate)}


def closed_energy(light) -> float:
    """eps0 int Re(eps) |E|^2 dV [V^2 F] of a TetrahedraLight over its usable elements."""
    from ...fem.quadrature3d import tetrahedron_rule
    from ...fem.sampling3d import nedelec_at_reference
    rule, total = tetrahedron_rule(2 * int(light.dofs.order)), 0.0
    elements, volumes = np.flatnonzero(light.usable), light.mesh.volumes()
    scale = 1.0 / float(np.sum(rule.weights))
    for start in range(0, len(elements), _CHUNK):
        chunk = elements[start:start + _CHUNK]
        places = np.broadcast_to(rule.points, (len(chunk), *rule.points.shape)).reshape(-1, 3)
        field = nedelec_at_reference(light.dofs, light.coefficients, np.repeat(chunk, len(rule.weights)),
                                     places)[0].reshape(len(chunk), -1, 3)
        density = np.einsum('ec,eqc->eq', light.element_eps[chunk].real, np.abs(field) ** 2)
        total += float(volumes[chunk] @ (density @ rule.weights)) * scale
    return EPS0 * total


def _mirror_planes(config, window) -> list:
    planes = []
    for axis, name in enumerate('xyz'):
        for side in ('lo', 'hi'):
            kind = getattr(config, f'{name}_{side}')
            if kind in MIRROR_KINDS:
                planes.append({'axis': name, 'side': side, 'parity': kind,
                               'position': float(window[axis + (3 if side == 'hi' else 0)])})
    return planes


def _region_records(mesh, eps_table, eps_index) -> list:
    """[{'name' ('' = outside every object), 'elements', 'eps': up to four [[re, im] per axis]}] of the regions."""
    records = []
    for number in np.unique(mesh.region):
        rows = mesh.region == number
        kinds = np.unique(eps_index[rows])
        records.append({'name': mesh.region_names[number] if number >= 0 else '', 'elements': int(rows.sum()),
                        'eps': [[_pair(value) for value in eps_table[kind]] for kind in kinds[:4]]})
    return records


def _program_version() -> str:
    from ... import __version__
    return __version__


def _pair(value) -> list:
    return [float(complex(value).real), float(complex(value).imag)]


def _text(value):
    """A float for JSON: 'inf' and 'nan' as text."""
    value = float(value)
    return value if math.isfinite(value) else str(value)


def _digest(values) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _header_digest(header) -> str:
    rest = {name: value for name, value in header.items() if name != 'digest'}
    return hashlib.sha256(json.dumps(rest, sort_keys=True).encode('utf-8')).hexdigest()


# ---- reading ----
def read_header(path) -> dict:
    """The checked header of a saved resonance (kept until the file changes); SavedLightError otherwise."""
    path = os.path.abspath(path)
    try:
        state = os.stat(path)
    except OSError:
        raise SavedLightError(f'no file {path}') from None
    return _header(path, state.st_mtime_ns, state.st_size)


@functools.lru_cache(maxsize=16)
def _header(path, _changed, _size) -> dict:
    name = os.path.basename(path)
    try:
        with np.load(path, allow_pickle=False) as data:
            if not hasattr(data, 'files') or 'header' not in data.files:
                raise SavedLightError(f"{name} holds no saved light: it needs a file <feature>{EXTENSION} of a "
                                      "saved_light feature or of Results.save_light")
            header, names = json.loads(bytes(data['header']).decode('utf-8')), set(data.files)
    except SavedLightError:
        raise
    except (ValueError, OSError, zipfile.BadZipFile, EOFError, KeyError) as exc:
        raise SavedLightError(f'{name} cannot be read as saved light ({exc})') from exc
    if not isinstance(header, dict) or header.get('format') != FORMAT:
        raise SavedLightError(f"{name} holds no saved light (format {str(header)[:40]!r})")
    if header.get('version') != VERSION:
        raise SavedLightError(f"{name} is saved light of version {header.get('version')!r}, written by open_sol "
                              f"{header.get('open_sol')}; this program reads version {VERSION}: save the light again")
    if header.get('digest') != _header_digest(header):
        raise SavedLightError(f'{name}: its description was changed after it was written: save the light again')
    if header['units'] != UNITS:
        raise SavedLightError(f"{name} states other units ({header['units']}) than this program reads ({UNITS})")
    missing = sorted(set(header['arrays']) - names)
    if missing:
        raise SavedLightError(f"{name} is not complete: {', '.join(missing)} missing")
    for number, mode in enumerate(header['modes'], start=1):
        wavelength = _TWO_PI * C0 / mode['omega'][0]
        if not abs(wavelength / mode['wavelength'] - 1.0) <= UNIT_RTOL:
            raise SavedLightError(f"{name}: resonance {number} has omega = {mode['omega'][0]:.6g} rad/s, which is "
                                  f"{wavelength:.6g} m and not its wavelength {mode['wavelength']:.6g} m: omega is not "
                                  'in rad/s, or the wavelength not in m')
    return header


def elements_in_boxes(path, boxes) -> tuple:
    """(elements of a checked file that meet at least one of the boxes ((lower (3,), upper (3,)) [m], ...), their sum
    over the boxes), kept until the file changes."""
    return _in_boxes(os.path.abspath(path), read_header(path)['digest'],
                     tuple(tuple(tuple(float(value) for value in end) for end in box) for box in boxes))


@functools.lru_cache(maxsize=16)
def _in_boxes(path, _digest_now, boxes) -> tuple:
    with np.load(path, allow_pickle=False) as data:
        corners = data['points'][data['tets']]
    least, most = corners.min(axis=1), corners.max(axis=1)
    held = [(most >= lower).all(axis=1) & (least <= upper).all(axis=1) for lower, upper in boxes]
    return int(np.logical_or.reduce(held).sum()), sum(int(rows.sum()) for rows in held)


def file_label(path) -> str:
    """The name of the light of a file in tables and messages: that of the file, no name a physics can have."""
    return os.path.basename(path)


class SavedLight:
    """The resonances of a file in place of a solved em_fdfd_3d physics: name, eigen_solve (without fields) and
    light(number), whose arrays are read when asked for and not kept."""
    type_label = 'em_fdfd_3d'

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.header = header = read_header(self.path)
        self.name = file_label(self.path)
        self.absorption_rates = [mode['absorption_rate'] for mode in header['modes']]
        self.mirror_planes = tuple(header['mirror_planes'])
        self.eigen_solve = EigenSolve([Resonance(
            omega=complex(*mode['omega']), wavelength=mode['wavelength'], q_factor=float(mode['q_factor']),
            pml_fraction=float(mode['pml_fraction']), field=np.zeros(0),
            region_fraction=float(mode['region_fraction']), q_limit=float(mode['q_limit']))
            for mode in header['modes']], {})

    def light(self, number) -> TetrahedraLight:
        """TetrahedraLight of resonance `number`, checked against the header (digests, parities of the field)."""
        from dataclasses import replace
        from ...fem.mesh3d import build_tetrahedron_mesh
        resonance, header = resonance_of(self, number), read_header(self.path)
        if header['digest'] != self.header['digest']:
            raise SavedLightError(f'{self.name} was written again since this model was built: build it again')
        arrays = {}
        with np.load(self.path, allow_pickle=False) as data:
            for name, record in header['arrays'].items():
                if name.startswith('mode_') and name != f'mode_{number}':
                    continue
                try:
                    arrays[name] = data[name]
                except (zipfile.BadZipFile, ValueError, EOFError) as exc:
                    raise SavedLightError(f'{self.name} is damaged ({exc}): save the light again') from exc
                if _digest(arrays[name]) != record['sha256']:
                    raise SavedLightError(f'{self.name}: the numbers of {name} were changed after it was written: save '
                                          'the light again')
        mesh = build_tetrahedron_mesh(arrays['points'], arrays['tets'], header['window'], arrays['region'],
                                      header['region_names'])
        if 'edge_midpoints' in arrays:
            mesh = replace(mesh, edge_midpoints=arrays['edge_midpoints'])
        dofs = _dofs(mesh, int(header['element_order']))
        coefficients = np.asarray(arrays[f'mode_{number}'], dtype=np.complex128)
        if len(coefficients) != dofs.n_dofs:
            raise SavedLightError(f'{self.name}: {len(coefficients)} numbers of the field for {dofs.n_dofs} unknowns '
                                  'of its mesh: save the light again')
        mode = header['modes'][number - 1]

        def open_norm():
            if mode['open_norm'] is None:
                raise OpenNormError(mode['open_reason'])
            return complex(*mode['open_norm'])
        light = TetrahedraLight(self.name, resonance, mesh, dofs, coefficients,
                                arrays['eps_table'][arrays['eps_index']], np.ones(mesh.n_elements, dtype=bool),
                                open_norm, mode['energy'])
        energy = closed_energy(light)
        if not abs(energy - light.energy) <= ENERGY_RTOL * abs(light.energy):
            raise SavedLightError(f'{self.name}: the field of resonance {number} holds {energy / light.energy:.6g} x '
                                  'the energy it was saved with: save the light again with this program')
        for plane in self.mirror_planes:
            problem = mirror_plane_problem(light, plane)
            if problem:
                raise SavedLightError(f'{self.name}, resonance {number}: {problem}')
        return light


def mirror_plane_problem(light, plane) -> str:
    """'' or what does not fit between the field on a mirror plane of its window and the parity said for it."""
    from ...fem.elements3d import LOCAL_FACES
    from ...fem.mesh3d import plane_slack
    from ...fem.sampling3d import nedelec_at_reference
    mesh, axis = light.mesh, 'xyz'.index(plane['axis'])
    corners = mesh.points[mesh.faces][:, :, axis]
    outer = mesh.face_elements[:, 1] < 0
    faces = np.flatnonzero(outer & (np.abs(corners - plane['position']) <= plane_slack(mesh.window)).all(axis=1))
    name = f"{plane['axis']}_{plane['side']}"
    if not faces.size:
        return f"no face of its mesh lies on the mirror plane {name} ({plane['axis']} = {plane['position']:g} m)"
    owners = mesh.face_elements[faces, 0].astype(np.int64)
    local = np.argmax(mesh.element_faces[owners] == faces[:, None], axis=1)
    shares = np.zeros((len(faces), 4))
    np.put_along_axis(shares, np.asarray(LOCAL_FACES)[local], 1.0 / 3.0, axis=1)
    points = mesh.points[mesh.faces[faces]]
    areas = np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    squares = areas @ np.abs(nedelec_at_reference(light.dofs, light.coefficients, owners, shares[:, 1:])[0]) ** 2
    total, normal = float(squares.sum()), float(squares[axis])
    forbidden = total - normal if plane['parity'] == 'antisymmetric' else normal
    if forbidden <= PARITY_SHARE * total:
        return ''
    what = 'along' if plane['parity'] == 'antisymmetric' else 'normal to'
    return (f"the light is said to be {plane['parity']} at {name}, which allows no electric field {what} that plane, "
            f'but {100.0 * forbidden / total:.3g} % of |E|^2 there is: the parity or the field is wrong')
