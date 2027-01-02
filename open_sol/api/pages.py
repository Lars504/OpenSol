"""Web page data of Results (export_html): the field, flow, deformed-shape, body-of-revolution, volume, mirror and
DFT page builders (ResultsPages), their raster helpers and the per-physics field tables they read; curves and tables
come from curve_pages."""
import re
import shlex
import warnings
from pathlib import Path

import numpy as np

from ..core.constants import TETRAHEDRON_MESH
from ..core.mirror import AXIS_UNFOLD_TYPES, field_parity, field_plane_signs, image_sign, mirror_faces, unfold_faces
from ..core.wavelengths import wavelength_label
from ..coupling.definitions_superfluid_motion import FLAT_FILM, MOTION_COUPLING
from ..model.definition_helpers import is_axisymmetric
from ..model.field_data import CUTS_ARE_SAMPLED, display_data, finer_picture, phase_animates, phasor_partner
from ..model.geometry import bounding_box, domain_map, domain_size, domain_size_z, expand_entities, resolve_geometry
from ..model.meshing import physics_settings
from ..model.parameter_study import run_label
from ..model.scene_3d import build_scene, plane_outlines
from ..model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, LINEAR_BUCKLING_STUDY,
                            NONLINEAR_VIBRATION_STUDY, OPTOMECHANICAL_STUDIES, get_registry, with_gui_run_features)
from ..viz.common import drawn_cuts, field_line, grid_line
from ..viz.field_viewer import (MAX_VOLUME_FRAMES, ViewerFlow, ViewerFrame, ViewerGeometry, ViewerLayer, ViewerMirror,
                                ViewerMotion, ViewerQuantity, ViewerRevolution, ViewerVectors, ViewerVolume,
                                layer_from_field, mirror_plane, plan_frames, reduced_volume, snap_to_mirrors,
                                strided_layer, time_label, write_field_viewer)
from ..viz.film_viewer import FILM_VIEW_KIND, film_viewer_from_results
from ..viz.mode_player import mode_player_from_results
from ..viz.page_common import figure_settings
from .field_pictures import holds_values
from .curve_pages import CURVE_KINDS, curve_page_names, write_curve_page, write_line_field_page
from .run_page import RUN_PAGE_ENDING, write_results_page

# web page deformed shapes (2D models): physics type -> (ViewerMotion components, displacement fields, their imaginary
# parts when the run has them, the stiffness field whose cells <= 0 are void or ''), and the studies whose states
# oscillate (modes, harmonic responses: the page animates them)
_MOTION_FIELDS = {'solid_mechanics': (('u', 'v'), ('u_x', 'u_y'), ('u_x_im', 'u_y_im'), 'youngs_modulus'),
                  'membrane': (('n',), ('w_re',), ('w_im',), '')}
_OSCILLATING_STUDIES = (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, NONLINEAR_VIBRATION_STUDY,
                        *OPTOMECHANICAL_STUDIES)
# their displacements have an arbitrary amplitude
_MODE_STUDIES = (EIGENFREQUENCY_STUDY, *OPTOMECHANICAL_STUDIES, LINEAR_BUCKLING_STUDY)
_PAGE_NAMES = {FILM_VIEW_KIND: 'film', 'mode_shapes': 'modes'}   # result kind -> ending of its page's file name
_MODES_ADVICE = ('add a mode_shapes feature to the model, or run it again with python -m open_sol run MODEL.json '
                 '--html (api.run(..., html=True)), which adds it')
_NEGLIGIBLE_IMAGINARY = 1e-6   # imaginary displacement parts below this x the real maximum: a real (standing) mode
# web page flow particles (2D Cartesian field pages of these physics types; their vectors are steady flows, not waves or
# displacements): the vector a field's page animates, by base name: a field '<base>_abs' / '<base>_x' / '<base>_y' its
# own base, else _FLOW_BASES (tried in order); components '<base>_x' / '<base>_y' (or '<base>x' / '<base>y'). heat has
# no flux components: -grad T scaled to heat_flux_abs (_FLOW_GRADIENTS: type -> (potential, magnitude) names)
_FLOW_TYPES = ('laminar_flow', 'electric_currents', 'electrostatics', 'drift_diffusion', 'magnetostatics',
               'magnetic_fields_transient', 'heat')
_FLOW_BASES = {'V': ('J', 'E', 'D'), 'q_joule': ('J',), 'current_source': ('J',), 'current_source_ext': ('J',),
               'rho_free': ('E',), 'rho_free_ext': ('E',), 'rho_ion': ('E',), 'A': ('B',), 'w_mag': ('B',),
               'J_coupled': ('B',), 'J_applied': ('B',), 'pressure': ('u',), 'vorticity': ('u',), 'viscosity': ('u',),
               'N': ('Jn', 'J'), 'P': ('Jp', 'J'), 'phi_n': ('Jn',), 'phi_p': ('Jp',), 'recombination': ('J',),
               'generation': ('J',), 'net_doping': ('J', 'E'), 'space_charge': ('E',)}
_FLOW_GRADIENTS = {'heat': ('T', 'heat_flux_abs')}


def _raster_centres(field_data, axis):
    """float64 cell centres of a FieldData raster along axis 0 (x_centers) / 1 (y_centers); uniform cells over its
    extent when they are None."""
    given = field_data.x_centers if axis == 0 else field_data.y_centers
    if given is not None:
        return np.asarray(given, dtype=np.float64).reshape(-1)
    low, high = (float(edge) for edge in field_data.extent[2 * axis:2 * axis + 2])
    count = np.shape(field_data.values)[axis]
    return low + (np.arange(count) + 0.5) * (high - low) / count


def _gradient_flow(potential, magnitude):
    """ViewerVectors along -grad of the potential FieldData's raster (heat flows down the temperature), with length
    the magnitude FieldData's (heat_flux_abs: q = -k grad T in an isotropic material) when given, else |grad|."""
    values = np.asarray(potential.values, dtype=np.float64)
    u_centres, v_centres = _raster_centres(potential, 0), _raster_centres(potential, 1)
    if values.ndim != 2 or min(values.shape) < 2:
        raise ValueError(f'a flow from the gradient needs a 2D raster of at least 2 x 2, got {values.shape}')
    grad_x, grad_y = np.gradient(values, u_centres, v_centres)
    if magnitude is not None:
        size = np.asarray(magnitude.values, dtype=np.float64)
        if size.shape != values.shape:
            raise ValueError(f'flow magnitude raster {size.shape} differs from the potential raster {values.shape}')
        length = np.hypot(grad_x, grad_y)
        with np.errstate(invalid='ignore', divide='ignore'):
            factor = np.where(length > 0, size / length, 0.0)
        grad_x, grad_y = grad_x * factor, grad_y * factor
    return ViewerVectors(x=-grad_x, y=-grad_y, u_centres=u_centres, v_centres=v_centres)


def flow_plan(spec, key, available, any_type=False):
    """What the in-plane vector of field key ('physics.component') is read from, among the available field keys:
    ('gradient', potential key, magnitude key or None) for _FLOW_GRADIENTS types, ('pair', x key, y key) for the
    components of the field's own base ('<base>_abs' / '_x' / '_y') or of its _FLOW_BASES; None for 3D, polar /
    spherical and 1D models, when no pair is available, and (any_type False: the page's flow particles) for types
    outside _FLOW_TYPES. any_type True (static figures' streamlines and arrows): every 2D Cartesian physics with a
    component pair."""
    if spec is None or spec.domain.size_z is not None or spec.domain.coordinates != 'cartesian' \
            or spec.dimensions == 1:
        return None
    physics, _, name = key.partition('.')
    kind = next((entry.type for entry in spec.physics if entry.name == physics), None)
    if kind is None or (not any_type and kind not in _FLOW_TYPES):
        return None
    if kind in _FLOW_GRADIENTS:
        potential, magnitude = (f'{physics}.{part}' for part in _FLOW_GRADIENTS[kind])
        if potential not in available:
            return None
        return ('gradient', potential, magnitude if magnitude in available else None)
    bases = [*_FLOW_BASES.get(name, ())]
    for suffix in ('_abs', '_x', '_y'):
        if name.endswith(suffix):
            bases.insert(0, name[:-len(suffix)])
    pair = next(((f'{physics}.{base}{sep}x', f'{physics}.{base}{sep}y') for base in bases for sep in ('_', '')
                 if f'{physics}.{base}{sep}x' in available and f'{physics}.{base}{sep}y' in available), None)
    return None if pair is None else ('pair', *pair)


def flow_vectors(plan, get):
    """ViewerVectors of a flow_plan from the FieldData getter get(key) (one state: a snapshot or the current one)."""
    if plan[0] == 'gradient':
        return _gradient_flow(get(plan[1]), None if plan[2] is None else get(plan[2]))
    x_field, y_field = get(plan[1]), get(plan[2])
    if np.shape(x_field.values) != np.shape(y_field.values):
        raise ValueError(f'{plan[1]} and {plan[2]} have different sample grids')
    return ViewerVectors(x=x_field.values, y=y_field.values, u_centres=_raster_centres(x_field, 0),
                         v_centres=_raster_centres(x_field, 1))


def flow_label(plan, get):
    """(ViewerFlow (label, unit), (x info, y info) whose parities mirror the flow) of a flow_plan."""
    if plan[0] == 'gradient':
        info = get(plan[1]).info
        label = 'Heat flux' if plan[2] else f'-grad {info.label}'
        unit = get(plan[2]).info.shown_unit if plan[2] else f'{info.unit}/m'
        return ViewerFlow(label=label, unit=unit), (info, info)
    x_info, y_info = get(plan[1]).info, get(plan[2]).info
    label = re.sub(r' (x|r)( \(.*\))?$', '', x_info.label)   # 'Magnetic flux density x (axisymmetric: r)'
    return ViewerFlow(label=label, unit=x_info.shown_unit), (x_info, y_info)


def _shown(field_data, partner):
    """(FieldData a page layer draws, its phasor partner or None): the display image (model.field_data.display_data);
    with a partner that animates it the cell samples of both (Re / Im combine linearly on the same samples only), or the
    finer pictures of both (study cut_samples: samples too)."""
    if partner is None:
        return display_data(field_data), None
    if (finer_picture(field_data) and finer_picture(partner)
            and field_data.display.values.shape == partner.display.values.shape):
        return field_data.display, partner.display
    return field_data, partner


def _viewer_layers(fields, partners, partner_sign, samples=None, longest=None):
    """ViewerLayers of one frame's cuts. samples: ValueError for a drawn cut with fewer points than `samples` along the
    longest window side [m] give it."""
    layers = []
    for field_data, partner in zip(fields, partners, strict=True):
        shown, partner = _shown(field_data, partner)
        if samples is not None:
            u0, u1, v0, v1 = shown.extent
            slack = 1 if shown.unfolded else 0   # both halves rounded together
            if any(count < int(round(samples * side / longest)) - slack
                   for count, side in zip(shown.values.shape, (u1 - u0, v1 - v0))):
                axis, position = field_data.plane
                held = max(count * longest / side for count, side in zip(shown.values.shape, (u1 - u0, v1 - v0)))
                raise ValueError(f'the stored cut {axis} = {position:.4g} m has {shown.values.shape[0]} x '
                                 f'{shown.values.shape[1]} points (at most {held:.0f} along the longest window side), '
                                 f'fewer than the {samples} asked for: {CUTS_ARE_SAMPLED}')
        layers.append(layer_from_field(shown, partner, partner_sign))
    return layers


def _samples_like(layer, field_data):
    """float64 values of field_data on the samples of a 2D ViewerLayer (its display triangulation nodes, else its
    raster: the field's cell samples or its display image, whichever the layer shows), None when they are not the
    same samples."""
    if layer.triangulation is not None:
        if getattr(field_data, 'triangulation', None) is None:
            return None
        companion = layer_from_field(field_data)
        if len(companion.triangulation[0]) != len(layer.triangulation[0]):
            return None
        return np.asarray(companion.values, dtype=np.float64)
    for candidate in (field_data, display_data(field_data)):
        values = np.asarray(candidate.values, dtype=np.float64)
        if values.shape == np.shape(layer.values):
            return values
    return None


def _hide_void(frames, stiffness, mirror_sides=()):
    """Hide the void cells of a solid (stiffness FieldData <= 0) on 2D viewer frames in place, so the page shows (and
    fits) the body alone: grid layers get NaN values and zero displacement there and are cropped to the solid cells
    (not on the mirror_sides faces, whose planes the page reflects at), display triangulations lose the triangles
    whose centroid lies in a void cell and the nodes only those used. Skipped when the stiffness marks no solid or no
    void cell, or (grids) a void cell moves (a solid without that stiffness, e.g. given by its c_ij only: hiding it
    would hide material)."""
    solid_raster = np.asarray(stiffness.values, dtype=np.float64) > 0.0
    if solid_raster.all() or not solid_raster.any():
        return
    layers = [frame.layers[0] for frame in frames]
    if layers[0].triangulation is None:
        if solid_raster.shape != np.shape(layers[0].values):
            return
        void = ~solid_raster
        if any(np.any(np.asarray(channel)[void] != 0.0) for layer in layers for channel in layer.displacement):
            return
        rows, columns = np.flatnonzero(solid_raster.any(axis=1)), np.flatnonzero(solid_raster.any(axis=0))
        axes = layers[0].axes
        i0 = 0 if f'{axes[0]}_lo' in mirror_sides else max(int(rows[0]), 0)
        i1 = solid_raster.shape[0] if f'{axes[0]}_hi' in mirror_sides else int(rows[-1]) + 1
        j0 = 0 if f'{axes[1]}_lo' in mirror_sides else max(int(columns[0]), 0)
        j1 = solid_raster.shape[1] if f'{axes[1]}_hi' in mirror_sides else int(columns[-1]) + 1
        if i1 - i0 < 2 or j1 - j0 < 2:   # a map needs 2 x 2 samples
            i0, i1, j0, j1 = 0, solid_raster.shape[0], 0, solid_raster.shape[1]
        crop = (slice(i0, i1), slice(j0, j1))
        for layer in layers:
            layer.values = np.where(void, np.nan, np.asarray(layer.values, dtype=np.float64))[crop]
            if layer.quadrature is not None:
                layer.quadrature = np.where(void, np.nan, np.asarray(layer.quadrature, dtype=np.float64))[crop]
            layer.displacement = tuple(np.where(void, 0.0, np.asarray(channel, dtype=np.float64))[crop]
                                       for channel in layer.displacement)
            layer.u_centres, layer.v_centres = layer.u_centres[i0:i1], layer.v_centres[j0:j1]
        return
    u0, u1, v0, v1 = (float(edge) for edge in stiffness.extent)
    nu, nv = solid_raster.shape
    u_centres = (np.asarray(stiffness.x_centers, dtype=np.float64) if stiffness.x_centers is not None
                 else u0 + (np.arange(nu) + 0.5) * (u1 - u0) / nu)
    v_centres = (np.asarray(stiffness.y_centers, dtype=np.float64) if stiffness.y_centers is not None
                 else v0 + (np.arange(nv) + 0.5) * (v1 - v0) / nv)
    nodes, triangles = layers[0].triangulation
    centroids = np.asarray(nodes, dtype=np.float64)[np.asarray(triangles)].mean(axis=1)
    iu = np.clip(np.searchsorted(0.5 * (u_centres[1:] + u_centres[:-1]), centroids[:, 0]), 0, nu - 1)
    iv = np.clip(np.searchsorted(0.5 * (v_centres[1:] + v_centres[:-1]), centroids[:, 1]), 0, nv - 1)
    keep = solid_raster[iu, iv]
    if not keep.any():
        return
    triangles = np.asarray(triangles)[keep]
    used = np.unique(triangles)
    renumber = np.full(len(nodes), -1, dtype=np.int64)
    renumber[used] = np.arange(used.size)
    kept = (np.asarray(nodes)[used], renumber[triangles])
    for layer in layers:
        layer.triangulation = kept
        layer.values = np.asarray(layer.values)[used]
        if layer.quadrature is not None:
            layer.quadrature = np.asarray(layer.quadrature)[used]
        layer.displacement = tuple(np.asarray(channel)[used] for channel in layer.displacement)


def _held_cuts(snapshot, key):
    """FieldData of key that a 3D snapshot holds on a placed plane: its mid-height z cut and its stored cuts."""
    return [fields[key] for fields in (snapshot.fields, *snapshot.cuts)
            if key in fields and fields[key].plane is not None]


def _same_samples(field_data, other):
    """True when two FieldData sample the same points: same plane and display triangulation node count, or the
    same grid shape."""
    if field_data.plane != other.plane:
        return False
    mesh, other_mesh = getattr(field_data, 'triangulation', None), getattr(other, 'triangulation', None)
    if (mesh is None) != (other_mesh is None):
        return False
    if mesh is not None:
        return np.shape(mesh[0]) == np.shape(other_mesh[0])
    return np.shape(field_data.values) == np.shape(other.values)


def _nearest_held_cuts(snapshot, key, planes):
    """Per (axis, position [m]) of planes the held cut of key on that axis nearest the position (the GUI's snapshot
    rule, so each sweep value keeps its own positions), each once; ValueError when an axis has none."""
    held, chosen = _held_cuts(snapshot, key), []
    for axis, position in planes:
        on_axis = [field_data for field_data in held if field_data.plane[0] == axis]
        if not on_axis:
            raise ValueError(f'snapshot {snapshot.label or snapshot.time!r} holds no {axis} cut of {key!r} (study '
                             'stored_cuts)')
        nearest = min(on_axis, key=lambda field_data: abs(float(field_data.plane[1]) - position))
        if all(nearest is not other for other in chosen):
            chosen.append(nearest)
    return chosen


class ResultsPages:
    """export_html and its page builders, a base of Results: they read the run through its methods and attributes
    (spec, session, is_live, field, result, field_names, sweep_value_results, run_results, run_index, _sweep_summary,
    _study_summary, _field_matches,
    _field_lookup_error, _stored_snapshots, _scene_planes, _state_spec, _built_parameters, _data)."""

    def export_html(self, path, what=None, physics=None, title=None, geometry=True, planes=None, figure=None,
                    fields=None, max_bytes=None, sweep_index=None, samples=None, run=None) -> str:
        """Write a self-contained web page (no network: hand-written WebGL2, data embedded) to turn, zoom and colour
        in a browser; returns the written path (.html added when missing). what: a field ('physics.component' or a
        component unique among field_names(), narrowed by physics) -> viz.field_viewer: every stored snapshot holding
        it is a frame (time snapshots play, labelled ones such as wavelengths or modes get a slider; a '<base>_re' /
        '_im' field whose partner is stored beside it, or rendered from kept snapshot solutions (GUI runs), is
        animated over one period, Re / Im[A exp(j wt)]), else the current (live) or saved state; a 2D Cartesian page
        of a steady-flow physics (_FLOW_TYPES) carries the in-plane vector of its field (_viewer_flow, from the same
        snapshot / state) for flow arrows (the default) or moving particles; a 2D map of an axisymmetric (r, z)
        physics or a spherical (r, theta) domain opens on the drawn half, then mirrors and turns about its rotation
        axis into a 3D view inside see-through surfaces of revolution of the domain and the objects
        (_viewer_revolution; the 3D button, remembered by the browser); a field of a
        2D solid_mechanics / membrane physics is drawn on
        the deformed body (its displacement u_x / u_y or w_re, plus the imaginary parts when held, per frame; a Deform
        magnification; the solid's void cells, youngs_modulus <= 0, hidden and cropped away; modes and frequency
        responses oscillate, static states ramp their load with Animate); a 3D field is shown on its cut planes in
        place (live state: the study stored_cuts, and on every other axis one cut at a mirror plane of the field's
        physics (drawn on the plane), else through the middle of the material objects not spanning the window on that
        axis, else the window middle; snapshots and closed / loaded runs: the mid-height z cut plus the stored_cuts,
        without those beside the field; live Results of a
        Cartesian 3D model also put the whole field on the page (viz.field_viewer.ViewerVolume: the current state,
        or every snapshot's kept solution in GUI runs, up to MAX_VOLUME_FRAMES), drawn as movable slices, a lit
        isosurface, nested see-through shells or a glowing cloud); planes [(axis,
        position [m])] (3D field pages; the GUI passes its shown cut) picks them instead: the live state on exactly
        those planes, a snapshot its held cut on each plane's axis nearest the position (live: the current state
        when the snapshots hold no cut on an axis, named in the subtitle). A dft_fields result
        'physics.feature': its intensity map per monitored frequency (slider). A mode_shapes result: viz.mode_player
        (animated mode shapes beside the band diagram, coloured by any quantity the page derives from the kept
        displacement, stress and strain); fields (mode_shapes pages; ValueError elsewhere): the kept groups to put on
        the page, a list of 'stress' / 'strain' (None = every kept one; the potential goes with the stress);
        max_bytes (mode_shapes pages): viz.mode_player.ModePageTooLarge, nothing written, when the mode data would
        pass it (its sizes per group let a caller choose fields). A film_view result ('physics.film_view', every helium
        film has one): viz.film_viewer, the film as a lit liquid on its solid with its waves, vortices, flow and
        thickness (figure: film_viewer.FILM_FIGURE_KEYS and 'view', what the page opens on; its Copy view writes them).
        A result of curves or numbers (xy, table, timeseries, flux_spectrum, far_field, line_profile): viz.curve_viewer,
        its curves as figure() draws them (values at the pointer, curves on / off, linear or log axes, zoom; a table:
        the columns to draw; S-parameters: dB and phase) over the sortable table of values, with CSV; of a sweep every
        swept value together. The other pages of that kind go by the names of their figures: 'sweep_derived',
        'sweep_series_<name>', 'derived_series', 'derived_<plot>', 'spread_<name>',
        'study_<name>_vs_<parameter>', 'parameter_study'
        (curve_page_names). A field on one row of cells (a 1D model, a strip one cell wide) is a curve per stored state;
        of a 3D window one cell thick the cuts through that layer are shown. More than 20,000 rows of a table (or
        2 million numbers a page): every k-th row, and long curves by their extremes, as the page then says
        (figure: curve_viewer.CURVE_FIGURE_KEYS).
        None: the page of the whole run (api.run_page): title and description, errors and warnings, the film_view
        results, else the mode_shapes results, else the first stored field, of a sweep or a parameter study with a
        choice of the values or runs whose fields were kept, then every curve and the table of the derived values; geometry, planes, figure, fields and
        samples go to its field player, max_bytes limits its players together (run_page.MAX_PAGE_BYTES: coarser or fewer
        cases, which the page says and a RuntimeWarning too). geometry (field pages):
        the model objects (built parameters) go on the page, the outlines on every map / cut plane and in 3D the
        object edges and surfaces, shown or hidden there. A model with mirror planes (field pages:
        core.mirror.unfold_faces, also the rotation axis of an axisymmetric field; 2D DFT maps; mode_shapes pages):
        the page draws the mirror images of the field (its parity's signs) and objects, or of the mode, too,
        the whole structure, with a Mirror button to show the simulated part alone. Large data is thinned (grid
        stride, evenly kept frames; the page subtitle says so). figure: {setting: value} the page's Plot settings
        panel opens with (viz.page_common.figure_settings: font sizes, colour and axis limits, colour bar and label
        places, PNG size; a mode_shapes page takes viz.mode_player.MODE_FIGURE_KEYS of them). sweep_index (field
        pages): the kept snapshots and geometry of that sweep value instead of the last one's (sweep_value_results);
        of a curve or table result only that value's. run (field pages): the same of one run of a parameter study, by its
        name or number (run_results). samples (3D fields on tetrahedra): the cuts with that many points
        along the longest window side, sampled from the live or a kept solution; ValueError where only a coarser stored
        cut is left (never interpolated). The page thins a cut of more than viz.field_viewer.MAX_LAYER_CELLS points and
        says so."""
        if what is None:
            if physics is not None or sweep_index is not None or run is not None:
                raise ValueError('physics= / sweep_index= / run= need what=: without it the page shows the whole run')
            written, told = write_results_page(self, path, title, geometry, max_bytes, planes=planes, figure=figure,
                                               fields=fields, samples=samples)
            for _, text in told:
                warnings.warn(f'web page: {text}', RuntimeWarning, stacklevel=2)
            return written
        if samples is not None:
            self._check_samples(what, physics, samples)
        if sweep_index is not None and self._swept_curves(what) and not self._field_matches(what, physics):
            self._check_curve_options(what, planes, fields, max_bytes)
            return write_curve_page(self, path, what, title or '', figure, sweep_index)
        if sweep_index is not None or run is not None:
            if sweep_index is not None and run is not None:
                raise ValueError('give sweep_index= or run=: no run has both a sweep and a parameter study')
            if what in self._result_kinds() and not self._field_matches(what, physics):
                raise ValueError('run= shows a stored field of one run of a parameter study; the results of its '
                                 f'features, as {what!r}, are kept of the last run only' if sweep_index is None else
                                 f'sweep_index= shows a stored field, curve or table of one sweep value, not {what!r}')
            if fields is not None or max_bytes is not None:
                raise ValueError('fields= / max_bytes= choose the kept groups of a mode_shapes page, not of a field')
            if run is not None:
                case_results, case = self.run_results(run), run_label(self._study_summary(), self.run_index(run))
            else:
                sweep, case_results = self._sweep_summary(), self.sweep_value_results(sweep_index)
                case = f"{sweep['parameter']} = {float(sweep['values'][sweep_index]):.6g}"
            value_title = f'{self._page_title(title)} ({case})'
            return case_results.export_html(path, what, physics=physics, title=value_title, geometry=geometry,
                                             planes=planes, figure=figure, samples=samples)
        kinds = self._result_kinds()
        field_keys = self._field_matches(what, physics)
        if not field_keys and kinds.get(what, 'xy') in CURVE_KINDS and what in curve_page_names(self):
            self._check_curve_options(what, planes, fields, max_bytes)
            return write_curve_page(self, path, what, title or '', figure)
        if not field_keys and what not in kinds:
            raise KeyError(f'no field or result {what!r}{self._left_out_text(what)}{self._outcome_text()}; '
                           + self._html_choices())
        if not field_keys:
            kind = kinds[what]
            if kind == 'mode_shapes':
                faces = {} if self.spec is None else self._page_mirror_faces(what.partition('.')[0])
                return mode_player_from_results(self, path, key=what, title=title, fields=fields,
                                                max_bytes=max_bytes, mirror_faces=faces, figure=figure)
            if fields is not None or max_bytes is not None:
                raise ValueError(f'fields= / max_bytes= choose the kept groups of a mode_shapes page; {what!r} is a '
                                 f'{kind} result')
            if kind == FILM_VIEW_KIND:
                return film_viewer_from_results(self, path, what, title=title or self._page_title(None), figure=figure)
            if kind == 'dft_fields':
                return self._dft_viewer(path, what, title, geometry, figure)
            raise ValueError(f'a {kind} result ({what!r}) has no web page; web pages show ' + self._html_choices())
        if len(field_keys) != 1:
            raise self._field_lookup_error(what, physics, field_keys)
        if fields is not None or max_bytes is not None:
            raise ValueError(f'fields= / max_bytes= choose the kept groups of a mode_shapes page; {what!r} is a field')
        if planes is not None:
            if self.spec is None or self.spec.domain.size_z is None:
                raise ValueError('planes= picks cut planes of a 3D model (needs the model spec)')
            planes = [(str(axis), float(position)) for axis, position in planes]
            if not planes or any(axis not in ('x', 'y', 'z') for axis, _ in planes):
                raise ValueError(f"planes= needs at least one (axis 'x' | 'y' | 'z', position [m]), got {planes}")
        if samples is None or not self.is_live:
            return self._field_viewer(path, field_keys[0], title, geometry, planes, figure, samples)
        kept, self.session.cut_samples = self.session.cut_samples, samples
        try:
            return self._field_viewer(path, field_keys[0], title, geometry, planes, figure, samples)
        finally:
            self.session.cut_samples = kept

    def _check_samples(self, what, physics, samples):
        """ValueError unless samples= applies: a field of a physics on tetrahedra."""
        if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
            raise ValueError(f'samples must be a whole number above 0, got {samples!r}')
        keys = self._field_matches(what, physics)
        if not keys:
            raise ValueError(f'samples= applies to the cut planes of a 3D field; {what!r} is no field')
        if self.spec is None or self.spec.mesh_of(keys[0].partition('.')[0]).kind != TETRAHEDRON_MESH:
            raise ValueError(f'samples= applies to fields on tetrahedron meshes; {keys[0]!r} is drawn on the cells or '
                             'nodes of its mesh: refine the mesh for a finer picture')

    def _swept_curves(self, what) -> bool:
        """True for a curve or table result of a sweep."""
        return any(values[what].get('kind') in CURVE_KINDS for values in self._data.sweep_results if what in values)

    @staticmethod
    def _check_curve_options(what, planes=None, fields=None, max_bytes=None):
        if planes is not None:
            raise ValueError(f'planes= picks cut planes of a 3D field; {what!r} is drawn as curves')
        if fields is not None or max_bytes is not None:
            raise ValueError(f'fields= / max_bytes= choose the kept groups of a mode_shapes page; {what!r} is drawn as '
                             'curves')

    def _shown_maps(self) -> list:
        """The stored fields, without any the dft_fields results: what the page of the run shows a picture of when it
        has no film_view and no mode_shapes result (the first one)."""
        held = self.field_names()
        return [key for key in self._data.summary.get('stored_fields') or held if key in held] \
            or self._results_of(self._result_kinds(), 'dft_fields')

    def page_file_name(self, what=None) -> str:
        """File name of the page of what: '<model file stem>_page.html' (None: the whole run), '<stem>_film.html' (a film_view
        result), '<stem>_modes.html' (a mode_shapes result) or '<stem>_<physics>_<name>.html'."""
        model_file = (self._data.summary.get('model') or {}).get('file')
        name = RUN_PAGE_ENDING if what is None else (_PAGE_NAMES.get(self._result_kinds().get(what))
                                            or re.sub(r'[^\w-]+', '_', what))
        return f"{Path(model_file or 'model').stem}_{name}.html"

    def page_hint(self, model_file) -> str:
        """The command that gives this run a web page, '' when it has nothing to show: show --html on its run directory
        or, when the modes were not kept or no arrays were saved, run --html on the model file."""
        again = f'python -m open_sol run {shlex.quote(str(model_file))} --html'
        kinds = list(self._result_kinds().values())
        if FILM_VIEW_KIND not in kinds and self._lacks_mode_shapes():
            return f'{again}  (animated mode shapes; runs the model again)'
        maps = self._data.summary.get('stored_fields') or 'dft_fields' in kinds or self._data.summary.get('derived')
        if not maps and not set(_PAGE_NAMES) & set(kinds) and not curve_page_names(self):
            return ''
        if self.out_dir is None or not (self._data.summary.get('files') or {}).get('arrays'):
            return again
        return f'python -m open_sol show {shlex.quote(str(self.out_dir))} --html'

    @staticmethod
    def _modes_lost_text() -> str:
        return f'The mode shapes of this run were not kept: {_MODES_ADVICE}.'

    def _lacks_mode_shapes(self) -> bool:
        """True when the model's study solves modes a mode_shapes feature could have kept, and it has none."""
        return self.spec is not None and with_gui_run_features(self.spec, get_registry()) is not self.spec

    def _result_kinds(self):
        """{'physics.feature': result kind} without fetching any result (live: the build summary without what the run
        summary left out; else the saved dicts' 'kind')."""
        if self.is_live and self.build_summary is not None:
            return {key: kind for physics, feature, kind in self.build_summary.feature_results
                    if (key := f'{physics}.{feature}') not in self._left_out}
        return {key: stored.get('kind') for key, stored in self._data.results.items()}

    @staticmethod
    def _results_of(kinds, wanted):
        return [key for key, kind in kinds.items() if kind == wanted]

    def _html_choices(self):
        """'fields ...; results ...' that export_html takes."""
        results = [f'{key} ({kind})' for key, kind in self._result_kinds().items()
                   if kind in ('mode_shapes', 'dft_fields', FILM_VIEW_KIND)]
        return (f"fields {', '.join(self.field_names()) or 'none'}; film_view / dft_fields / mode_shapes results "
                f"{', '.join(results) or 'none'}; curves and tables {', '.join(curve_page_names(self)) or 'none'}")

    def _page_title(self, title):
        model_title = (self._data.summary.get('model') or {}).get('title') or getattr(self.spec, 'title', None)
        return title or model_title or ''

    def _refined_cuts(self, snapshot, key, fields):
        """The held cuts of key with pictures at Session.cut_samples where the live session still has the snapshot's
        solution, else as they are."""
        if not self.is_live or self.session.cut_samples is None:
            return fields
        index = next((i for i, entry in enumerate(self.session.snapshots) if entry is snapshot), None)
        physics, _, component = key.partition('.')
        return fields if index is None else [self.session.snapshot_field(index, component, physics, field_data.plane)
                                             for field_data in fields]

    def _field_viewer(self, path, key, title, geometry, planes=None, figure=None, samples=None):
        """export_html of the field key ('physics.component'); planes, samples: export_html's (3D, checked there). On one
        row of cells (1D models, strips one cell wide) a curve per stored state."""
        def line_page(states):
            info = states[0][1].info
            return write_line_field_page(self, path, key, [(label, field_line(fields)) for label, fields in states],
                                         info.label, info.shown_unit, info.temperature, title or '', figure)

        figure_settings(figure)   # a wrong setting raises before any field is read
        stored = [snapshot for snapshot in self._stored_snapshots() if key in snapshot.fields]
        note, one_layer = '', False   # one_layer: some of the cuts are edge views of a window one cell thick
        if len(stored) > 1 and planes is not None:
            missing = sorted({axis for axis, _ in planes} - {field_data.plane[0] for snapshot in stored
                                                             for field_data in _held_cuts(snapshot, key)})
            if missing and not self.is_live:
                raise ValueError(f"the snapshots of {key!r} hold no {' / '.join(missing)} cut (study stored_cuts): "
                                 'those planes need live Results')
            if missing:   # live: the current state is there on any plane
                stored, note = [], f", the snapshots hold no {' / '.join(missing)} cut"
        three_d = self.spec is not None and self.spec.domain.size_z is not None
        if len(stored) > 1 and planes is None and three_d:   # a cut beside the field is empty in every snapshot
            filled = [index for index in range(1 + max(len(snapshot.cuts) for snapshot in stored))
                      if any(key in fields and holds_values(fields[key]) for snapshot in stored
                             for fields in [snapshot.fields, *snapshot.cuts][index:index + 1])]
            if not filled:
                stored, note = [], ', the cuts of the snapshots lie beside the field'
        parameters = {} if samples is None else self._built_parameters()
        longest = None if samples is None else max(*domain_size(self.spec, parameters),
                                                   domain_size_z(self.spec, parameters))
        partner, partner_sign = phasor_partner(key, self.field_names())   # the canvas animation's rule too
        if len(stored) > 1:
            frames = []
            frame_kind = 'time' if all(snapshot.label is None for snapshot in stored) else 'labelled'

            def held(snapshot, name):
                if planes is not None:
                    fields = _nearest_held_cuts(snapshot, name, planes)
                elif three_d:
                    cuts = [snapshot.fields, *snapshot.cuts]
                    fields = [cuts[index][name] for index in filled if index < len(cuts) and key in cuts[index]]
                else:
                    fields = [snapshot.fields[name]]
                nonlocal one_layer
                fields = self._refined_cuts(snapshot, name, fields)
                shown = drawn_cuts(fields)
                one_layer |= len(shown) < len(fields)
                return [fields[index] for index in shown]

            held_fields = [held(snapshot, key) for snapshot in stored]
            if field_line(held_fields[0][0]) is not None:
                return line_page([(snapshot.label or fields[0].time_label, fields[0])
                                  for snapshot, fields in zip(stored, held_fields)])
            partner_fields = (None if partner is None or frame_kind == 'time'
                              else self._snapshot_partners(key, stored, held_fields, partner, held))
            for index, (snapshot, fields) in enumerate(zip(stored, held_fields)):
                if three_d and any(field_data.plane is None for field_data in fields):
                    raise ValueError(f'the snapshots of {key!r} have no cut-plane records (an older run directory): '
                                     'their planes cannot be placed in 3D')
                partners = [None] * len(fields) if partner_fields is None else partner_fields[index]
                label = snapshot.label or fields[0].time_label or time_label(snapshot.time)
                frames.append(ViewerFrame(_viewer_layers(fields, partners, partner_sign, samples, longest), label,
                                          float(snapshot.time)))
            sources = [snapshot.fields for snapshot in stored]
            info = stored[0].fields[key].info
            unfolded = bool(getattr(stored[0].fields[key], 'unfolded', False))
            source = f'{len(stored)} snapshots'
        else:
            fields = self._state_fields(key, planes)
            shown = drawn_cuts(fields)
            one_layer = len(shown) < len(fields)
            if field_line(fields[shown[0]]) is not None:
                return line_page([('', fields[shown[0]])])
            partners = [None] * len(fields) if partner is None else self._state_fields(partner, planes)
            fields, partners = ([cuts[index] for index in shown] for cuts in (fields, partners))
            frames = [ViewerFrame(_viewer_layers(fields, partners, partner_sign, samples, longest),
                                  fields[0].time_label or '', float(fields[0].time))]
            frame_kind = 'labelled'
            sources = [None]   # the current / saved state
            info = fields[0].info
            unfolded = bool(getattr(fields[0], 'unfolded', False))
            source = ('current state' if self.is_live else 'saved state') + note
        if planes is not None and one_layer:
            source += ', without the cuts one cell wide'
        quantity = ViewerQuantity(label=info.label, unit=info.shown_unit, signed=bool(info.signed),
                                  phase=str(info.parity or '').startswith('phase_'), temperature=info.temperature)
        if not phase_animates(info):   # a '_re' / '_im' name on a field the phase cannot animate
            for frame in frames:
                for layer in frame.layers:
                    layer.quadrature = None
        motion, motion_note = (None, '') if planes is not None or unfolded else self._viewer_motion(key, frames,
                                                                                                     sources)
        source += motion_note
        if motion is not None and motion.oscillate:   # the shape oscillates on its own clock: no second phase animation
            for frame in frames:
                for layer in frame.layers:
                    layer.quadrature = None
        flow, flow_infos = self._viewer_flow(key, frames, stored if len(stored) > 1 else None)
        if not quantity.phase and not unfolded and not one_layer:   # a phase wraps at +-pi; unfolded sectors are no session volume
            volumes = self._viewer_volumes(key, stored if len(stored) > 1 else None)
            if volumes is not None:
                for frame, volume in zip(frames, volumes):
                    frame.volume = volume
                    for layer in frame.layers:   # 3D: the volume views (isosurfaces, slices), not a phase animation
                        layer.quadrature = None
        # parity-sector snapshots are stored unfolded already: no images of them
        mirrors = [] if unfolded else self._viewer_mirrors(
            key.partition('.')[0], info, [(layer.axes, layer.extent) for layer in frames[0].layers], flow_infos)
        revolution, mirrors = ((None, mirrors) if unfolded
                               else self._viewer_revolution(key, info, frames[0].layers, mirrors))
        snap_to_mirrors(frames, mirrors)   # before the outlines: a cut next to a mirror plane is drawn on it
        objects = self._viewer_geometry([layer.plane for layer in frames[0].layers]) if geometry else None
        beside = {} if revolution is None else self._films_from_above(key.partition('.')[0])
        if beside:                             # drawn beside the section, no part of the body of revolution
            for profile in revolution.profiles:
                profile[:, 0] = np.minimum(profile[:, 0], max(min(beside.values()), 0.0))
            if objects is not None:
                objects.outlines = [[item for item in items if item.name not in beside] for items in objects.outlines]
        return write_field_viewer(path, frames, quantity, title=self._page_title(title) or info.label,
                                  subtitle=f'{key}, {source} (open_sol)', frame_kind=frame_kind, geometry=objects,
                                  mirrors=mirrors, figure=figure, flow=flow, motion=motion, revolution=revolution)

    def _films_from_above(self, physics) -> dict:
        """{object: its left end [m]} of the superfluid films on a solid's face that are drawn, seen from above, beside
        the section of that solid physics (coupling solid_superfluid_motion)."""
        spec = self.spec
        films = {coupling.target for coupling in spec.couplings if coupling.enabled
                 and coupling.type == MOTION_COUPLING and coupling.source == physics}
        shapes, found = resolve_geometry(spec, self._built_parameters(), errors={}), {}
        for film in spec.physics:
            if film.name in films and film.type == FLAT_FILM:
                for feature in film.features:
                    if feature.enabled and feature.type == 'film':
                        found.update({name: float(bounding_box(name, shapes)[0])
                                      for name in expand_entities(spec, feature.selection) if name in shapes})
        return found

    def _viewer_revolution(self, key, info, layers, mirrors):
        """(ViewerRevolution, mirrors) of a 2D map that is the meridional half plane of a body of revolution about
        the drawing plane's y axis (x = 0): a field of an axisymmetric (r, z) physics on a Cartesian domain (profile:
        the map's window rectangle) or any field of a spherical (r, theta) domain (profile: the sector outline);
        mirrors normal to x off the axis are dropped (RuntimeWarning: their images are no part of the body).
        (None, mirrors) for every other page. The far half (Cartesian): the x_lo mirror _viewer_mirrors took from
        unfold_faces (AXIS_UNFOLD_TYPES at azimuthal_order 0, a helium film at any); spherical: an x mirror on the axis added
        here for an unsigned or scalar-parity field (FieldInfo info) of an AXIS_UNFOLD_TYPES physics whose sector reaches the axis,
        signed by the type (the (r, theta) components keep their sign under the rotation, which no reflection sign
        reproduces: vector components get no far half). Else the drawn half shows alone."""
        spec = self.spec
        if spec is None or spec.dimensions != 2 or len(layers) != 1 or layers[0].plane is not None \
                or tuple(layers[0].axes) != ('x', 'y'):
            return None, mirrors
        physics_spec = next((entry for entry in spec.physics if entry.name == key.partition('.')[0]), None)
        if physics_spec is None:
            return None, mirrors
        parameters = self._built_parameters()
        far = None
        if spec.domain.coordinates == 'spherical':
            profile, label = domain_map(spec, parameters).outline(), 'spherical (r, theta)'
            axis_sign = AXIS_UNFOLD_TYPES.get(physics_spec.type)
            parity = field_parity(info) if info.parity or not info.signed else None
            if axis_sign and parity in ('even', 'scalar') \
                    and float(np.min(profile[:, 0])) <= 1e-6 * float(np.max(np.abs(profile))):
                far = ViewerMirror(face='x_lo', position=0.0, value_sign=image_sign(parity, 'x', axis_sign))
        elif spec.domain.coordinates == 'cartesian' and is_axisymmetric(physics_settings(
                get_registry().physics_type(physics_spec.type), physics_spec, parameters)):
            u0, u1, v0, v1 = layers[0].extent
            u0 = max(float(u0), 0.0)   # the window starts on the axis; a cropped solid keeps its axis face
            profile = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1], [u0, v0]], dtype=np.float64)
            label = 'axisymmetric (r, z)'
        else:
            return None, mirrors
        tolerance = 1e-6 * max(abs(float(edge)) for edge in layers[0].extent)
        kept = [mirror for mirror in mirrors if mirror.face[0] != 'x' or abs(mirror.position) <= tolerance]
        if len(kept) < len(mirrors):
            dropped = sorted({mirror.face for mirror in mirrors} - {mirror.face for mirror in kept})
            warnings.warn(f"web page mirror images: not across {', '.join(dropped)} (a plane normal to the radius off "
                          'the rotation axis is no symmetry of the body of revolution)', RuntimeWarning, stacklevel=4)
        return ViewerRevolution(profiles=[profile], axis_position=0.0, label=label), kept + ([far] if far else [])

    def _viewer_motion(self, key, frames, sources):
        """(ViewerMotion, subtitle note) of a 2D field page whose physics has a displacement (_MOTION_FIELDS), the
        frames' layers given their displacement channels in place (sources: per frame the snapshot's field dict, None
        = the current / saved state); solids also hide their void cells (stiffness <= 0: values NaN, triangles
        dropped) when the stiffness field marks them consistently. (None, '') for other physics and 3D models;
        (None, note) when the displacement is not on the shown field's samples."""
        if self.spec is None or self.spec.domain.size_z is not None:
            return None, ''
        physics = key.partition('.')[0]
        physics_type = next((entry.type for entry in self.spec.physics if entry.name == physics), None)
        if physics_type not in _MOTION_FIELDS or any(len(frame.layers) != 1 for frame in frames):
            return None, ''
        components, real_names, imag_names, stiffness_name = _MOTION_FIELDS[physics_type]
        names = set(self.field_names())

        def fetch(source, name):
            if source is None:
                return self.field(f'{physics}.{name}') if f'{physics}.{name}' in names else None
            return source.get(f'{physics}.{name}')

        reals = [[fetch(source, name) for name in real_names] for source in sources]
        if any(field_data is None for row in reals for field_data in row):
            return None, ''   # snapshots without the displacement: no deformed shape to draw
        imags = [[fetch(source, name) for name in imag_names] for source in sources]
        complex_parts = all(field_data is not None for row in imags for field_data in row)
        if complex_parts:
            real_peak = max(float(np.nanmax(np.abs(field_data.values))) for row in reals for field_data in row)
            imag_peak = max(float(np.nanmax(np.abs(field_data.values))) for row in imags for field_data in row)
            complex_parts = imag_peak > _NEGLIGIBLE_IMAGINARY * real_peak
        channel_rows = [row + (imags[index] if complex_parts else []) for index, row in enumerate(reals)]
        for frame, row in zip(frames, channel_rows):
            layer = frame.layers[0]
            channels = [_samples_like(layer, field_data) for field_data in row]
            if any(channel is None for channel in channels):
                return None, ', no deformed shape (the displacement lies on other samples than this field)'
            layer.displacement = tuple(channels)
        if stiffness_name and f'{physics}.{stiffness_name}' in names:
            _hide_void(frames, self.field(f'{physics}.{stiffness_name}'), set(self._page_mirror_faces(physics)))
        mirror_signs = {}
        if 'n' in components:   # the normal displacement's images follow its own parity, not the shown field's
            spans = [(layer.axes, layer.extent) for layer in frames[0].layers]
            mirror_signs = {mirror.face: mirror.value_sign
                            for mirror in self._viewer_mirrors(physics, reals[0][0].info, spans)}
        motion = ViewerMotion(components=components, complex=complex_parts,
                              oscillate=self.spec.study.type in _OSCILLATING_STUDIES, mirror_signs=mirror_signs,
                              physical=self.spec.study.type not in _MODE_STUDIES)
        return motion, ''

    def _viewer_flow(self, key, frames, snapshots):
        """(ViewerFlow, (x info, y info) whose parities mirror the flow) after putting the in-plane vector the page of
        field key animates (_FLOW_TYPES / _FLOW_BASES / _FLOW_GRADIENTS) on every frame's layer as ViewerVectors, read
        from each frame's snapshot (snapshots, else the current / saved state); (None, None) for 3D, polar /
        spherical models, other types and when a frame lacks the components."""
        if any(len(frame.layers) != 1 for frame in frames):
            return None, None
        if snapshots is not None:
            getters = [snapshot.fields.get for snapshot in snapshots]
            available = set.intersection(*(set(snapshot.fields) for snapshot in snapshots))
        else:
            available = set(self.field_names())
            getters = [lambda field_key: self.field(field_key) if field_key in available else None]
        if len(getters) != len(frames):
            raise RuntimeError(f'{len(frames)} page frames but {len(getters)} flow sources')
        plan = flow_plan(self.spec, key, available)
        if plan is None:
            return None, None
        for frame, get in zip(frames, getters):
            frame.layers[0].vectors = flow_vectors(plan, get)
        return flow_label(plan, getters[0])

    def _snapshot_partners(self, key, stored, held_fields, partner, held):
        """Per snapshot of stored the FieldData of the phasor partner key on the planes of held_fields (the field's
        held FieldData per snapshot): stored beside the field, else (live GUI runs) rendered from the snapshot's kept
        solution; None unless every snapshot has it on the same samples (a page animates all its frames or none)."""
        physics, _, component = partner.partition('.')
        live = self.session.snapshots if self.is_live else []
        out = []
        for snapshot, fields in zip(stored, held_fields):
            if partner in snapshot.fields and all(partner in cut for cut in snapshot.cuts if key in cut):
                others = held(snapshot, partner)
            else:
                index = next((i for i, entry in enumerate(live) if entry is snapshot), None)
                if index is None or physics not in live[index].solutions:
                    return None
                others = [self.session.snapshot_field(index, component, physics, field_data.plane)
                          for field_data in fields]
            if len(others) != len(fields) or any(not _same_samples(a, b) for a, b in zip(fields, others)):
                return None
            out.append(others)
        return out

    def _viewer_volumes(self, key, snapshots=None):
        """ViewerVolumes (reduced to the page's lattice) of the 3D field key for the page's frames: the live state
        (snapshots None), else one per snapshot from its kept solution (GUI runs: Snapshot.solutions); None when
        not offered (2D, closed / loaded runs, polar / cylindrical domains, snapshots without kept solutions, a
        field above the volume size limit: RuntimeWarning)."""
        if self.spec is None or self.spec.domain.size_z is None or self.spec.domain.coordinates != 'cartesian':
            return None
        if not self.is_live:   # a 3D page without its volume views: say so
            advice = ('run it with run --html / api.run(..., html=True)' if snapshots is None
                      else 'its several snapshots have one only in the GUI')
            warnings.warn(f'web page volume of {key}: not offered (a saved run and an earlier value of a sweep hold '
                          f'cut planes only; {advice}); the cut planes are shown', RuntimeWarning, stacklevel=4)
            return None
        physics, _, component = key.partition('.')
        count = 1 if snapshots is None else len(snapshots)
        try:
            if snapshots is None:
                return [self._reduced_volume(component, physics, count)]
            if count > MAX_VOLUME_FRAMES:
                warnings.warn(f'web page volume of {key}: not offered for {count} snapshots (at most '
                              f'{MAX_VOLUME_FRAMES}: each is a whole 3D field read); the cut planes are shown',
                              RuntimeWarning, stacklevel=4)
                return None
            roots = {id(snapshot): index for index, snapshot in enumerate(self.session.snapshots)}
            if any(id(snapshot) not in roots or physics not in snapshot.solutions for snapshot in snapshots):
                warnings.warn(f'web page volume of {key}: not offered (the {count} snapshots keep no whole field: only '
                              'GUI runs keep it); the cut planes are shown', RuntimeWarning, stacklevel=4)
                return None
            volumes = []
            for snapshot in snapshots:
                with self.session.restored_snapshot(roots[id(snapshot)], [physics]):
                    volumes.append(self._reduced_volume(component, physics, count))
            return volumes
        except ValueError as exc:   # session.volume: above its size limit
            warnings.warn(f'web page volume of {key}: not offered ({exc})', RuntimeWarning, stacklevel=4)
            return None

    def _reduced_volume(self, component, physics, n_frames):
        """The session volume as the page's lattice; on an element mesh averaged over half the smallest element
        size (its sample lattice is finer than the elements)."""
        volume = self.session.volume(component, physics=physics)
        record = next(record for record in self.session.mesh_records() if physics in record['physics'])
        min_step = 0.5 * float(record['dx_min']) if record['kind'] == TETRAHEDRON_MESH else None
        return reduced_volume(ViewerVolume(values=volume.values, centres=volume.centres), n_frames, min_step)

    def _page_mirror_faces(self, physics):
        """{face: sign} a web page of physics' fields reflects at: core.mirror.unfold_faces (the model's mirror planes
        plus the rotation axis x_lo of an axisymmetric AXIS_UNFOLD_TYPES physics, as Results.field(unfold=True));
        mirror_faces and a RuntimeWarning when the axis cannot be unfolded (an azimuthal_order other than 0; a
        helium film: one that is no plain number);
        mirror_faces on a polar / spherical domain (unfold_faces' x_lo is the Cartesian (r, z) axis; a spherical
        window's axis is no outer face: _viewer_revolution draws its far half)."""
        spec = self._state_spec()
        if spec.domain.coordinates != 'cartesian':
            return mirror_faces(spec, physics)
        try:
            return unfold_faces(spec, physics)
        except ValueError as exc:
            warnings.warn(f'web page mirror images: not across the rotation axis: {exc}', RuntimeWarning, stacklevel=5)
            return mirror_faces(spec, physics)

    def _viewer_mirrors(self, physics, info, spans, flow_infos=None):
        """ViewerMirrors of the page's mirror faces (_page_mirror_faces) for a field of physics (FieldInfo info; None =
        an even intensity), placed on the window edges of spans [(axes, extent)]; RuntimeWarning for what is not
        offered. flow_infos (x, y FieldInfos of the page's flow vectors): each image's flow_sign = the image sign of
        the component along the plane (+1: the reflected paths, -1: run backwards)."""
        if self.spec is None:
            return []
        all_faces = self._page_mirror_faces(physics)
        faces = all_faces
        if info is not None:
            faces = field_plane_signs(faces, info)
        if not faces:
            return []
        if self.spec.domain.coordinates != 'cartesian':
            warnings.warn('web page mirror images: not offered on a polar / spherical domain (the image is no '
                          'reflection of the drawn box)', RuntimeWarning, stacklevel=4)
            return []
        try:
            parity = 'even' if info is None else field_parity(info)
        except ValueError as exc:
            warnings.warn(f'web page mirror images: not offered: {exc}', RuntimeWarning, stacklevel=4)
            return []
        mirrors, unplaced = [], []
        for face, plane_sign in sorted(faces.items()):
            position = mirror_plane(spans, face)
            if position is None:
                unplaced.append(face)
                continue
            flow_sign = 1
            if flow_infos is not None:   # the tangential component: y along an x plane, x along a y plane
                along = flow_infos[1] if face[0] == 'x' else flow_infos[0]
                flow_sign = image_sign(field_parity(along), face[0], field_plane_signs(all_faces, along)[face])
            mirrors.append(ViewerMirror(face=face, position=position,
                                        value_sign=image_sign(parity, face[0], plane_sign), flow_sign=flow_sign))
        if unplaced:
            warnings.warn(f"web page mirror images: not across {', '.join(unplaced)} (no shown plane spans that axis)",
                          RuntimeWarning, stacklevel=4)
        return mirrors

    def _viewer_geometry(self, planes):
        """ViewerGeometry of the model objects (built parameters) on the page's layers (planes: each layer's cut,
        None = a 2D map) plus, in 3D, the objects' edges, surfaces and point / line glyphs; objects that fail to
        resolve are a RuntimeWarning."""
        if self.spec is None:
            raise ValueError('geometry needs the model spec of the run (missing from this run directory): export '
                             'with geometry=False')
        parameters = self._built_parameters()
        three_d = self.spec.domain.size_z is not None
        if three_d and any(plane is None for plane in planes):
            raise ValueError('geometry of a 3D model needs every layer on a cut plane')
        outlines, glyphs, problems = [], [], []
        for plane in planes:
            plane_items, plane_glyphs, plane_problems = plane_outlines(self.spec, parameters, plane)
            outlines.append(plane_items)
            glyphs = glyphs or plane_glyphs
            problems += [text for text in plane_problems if text not in problems]
        solids, box = [], None
        if three_d:
            scene = build_scene(self.spec, parameters, get_registry())
            solids, glyphs, box = scene.solids, scene.glyphs, scene.size
            problems += [text for text in scene.problems if text not in problems]
        if problems:
            warnings.warn(f"web page geometry: not drawn: {'; '.join(problems)}", RuntimeWarning, stacklevel=4)
        return ViewerGeometry(material_names=[material.name for material in self.spec.materials], outlines=outlines,
                              solids=solids, glyphs=glyphs, box=box)

    def _state_fields(self, key, planes=None):
        """FieldData of the field key in the current / saved state: a 2D map, or the 3D cut planes of scene_figure
        (default its _scene_planes; live also any planes; closed / loaded with planes the last snapshot's held cuts
        nearest them)."""
        if self.spec is None or self.spec.domain.size_z is None:
            return [self.field(key)]
        if planes is None or self.is_live:
            return self._scene_planes(key, None, planes)
        stored = [snapshot for snapshot in self._stored_snapshots() if key in snapshot.fields]
        if not stored:
            raise ValueError(f'planes= of a closed / loaded run read the stored snapshot cuts: {key!r} has none')
        return _nearest_held_cuts(stored[-1], key, planes)

    def _dft_viewer(self, path, key, title, geometry, figure=None):
        """export_html of a dft_fields result: its intensity map per monitored frequency, loaded one at a time (only
        the frames the page keeps, strided at once); geometry: the object outlines over the box (2D models)."""
        figure_settings(figure)   # a wrong setting raises before any map is loaded
        meta = self.result(key)
        wavelengths = np.atleast_1d(np.asarray(meta['wavelength'], dtype=np.float64))
        x_centres = np.asarray(meta['x_centers'], dtype=np.float64)
        y_centres = np.asarray(meta['y_centers'], dtype=np.float64)
        quantity = f"{meta.get('quantity', 'intensity')} (DFT)"
        if min(x_centres.size, y_centres.size) < 2:
            return write_line_field_page(self, path, key, [
                (wavelength_label(wavelength), grid_line(self.result(key, freq_index=index)['intensity'],
                                                         meta['extent'], (x_centres, y_centres)))
                for index, wavelength in enumerate(wavelengths)], quantity, 'a.u.', False, title or '', figure)
        template = ViewerLayer(values=np.empty((x_centres.size, y_centres.size), dtype=np.float32),
                               u_centres=x_centres, v_centres=y_centres)
        plan = plan_frames([template], wavelengths.size)
        frames = []
        for index in plan.indices:
            intensity = np.asarray(self.result(key, freq_index=index)['intensity'], dtype=np.float64)
            layer = ViewerLayer(values=intensity, u_centres=x_centres, v_centres=y_centres)
            frames.append(ViewerFrame([strided_layer(layer, plan.stride)], wavelength_label(wavelengths[index])))
        quantity = ViewerQuantity(label=quantity, unit='a.u.', signed=False)
        flat = self.spec is None or self.spec.domain.size_z is None   # a 3D DFT map has no placed plane
        objects = self._viewer_geometry([None]) if geometry and flat else None
        return write_field_viewer(path, frames, quantity, title=self._page_title(title) or f'DFT {key}',
                                  subtitle=f'{key}: {wavelengths.size} monitored frequencies (open_sol)',
                                  frame_kind='labelled', plan=plan, geometry=objects,
                                  mirrors=self._dft_mirrors(key) if flat else [], figure=figure)

    def _dft_mirrors(self, key):
        """ViewerMirrors of a 2D dft_fields map (an even intensity): the planes on the window edges of a field of its
        physics (the DFT box may stop short of them); none when the physics has no field to take the window from."""
        physics = key.partition('.')[0]
        if self.spec is None or not mirror_faces(self.spec, physics):
            return []
        names = [name for name in self.field_names() if name.partition('.')[0] == physics]
        if not names:
            warnings.warn(f'web page mirror images: not offered (no field of {physics!r} gives the window edges)',
                          RuntimeWarning, stacklevel=4)
            return []
        window = self.field(names[0])
        return self._viewer_mirrors(physics, None, [(tuple(getattr(window, 'axes', ('x', 'y'))), window.extent)])
