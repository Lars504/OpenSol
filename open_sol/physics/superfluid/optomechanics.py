"""Runtimes that connect a superfluid film with a solved optical resonance: the coupling table of the optomechanics and
quantum studies, the static deformation of the film by stored light, and the mode weights of a bath temperature."""
# The numbers per facet come from optics.py (its header derives pull, coupling and potential); here they meet the waves.
#
# Shapes. A mode has max |eta| = 1 m at a film point. The pull is linear in eta, so a complex shape (damping, a flow under
# the wave) gives a complex amplitude: real and imaginary part are pulled separately and the table shows its magnitude with
# the sign of the real part. g0 = pull x x_zpf does not depend on the reference point.
#
# Two couplings, never mixed in one column:
#   forward              film order 0 (3D: any shape) shifts the light:  H = hbar g0 a+ a (b + b+), columns g_om .. g0_closed
#   counter_propagating  film order 2 |M| scatters the resonance of order M into its partner of order -M:  H = hbar g a_+^+
#                        a_- (b + b'^+) + h.c., column counter_propagating_rate; the dispersive columns are NaN, so that no
#                        reader (cooling, readout) takes g for a frequency shift
# The film's order is a setting of the film: its mesh, held axis and matrices exist before the optics are solved, and the
# optical order alone says which one is needed. axial_wavenumber (the studies call it between both solves) compares them.
#
# Standing pattern (film_wave). cos(m phi) is a mode only where the waves exp(-+j m phi) have one frequency. A flow
# around the axis splits them, to first order by |omega_+ - omega_-| / omega = |Im eta^H N phi^| / E, E the total energy
# of the wave (H_aa of vortices.py): any wave with a splitting is refused, one on a film part without flow has none.
#
# Mirror planes: solver.mirror_factor = whole film / drawn part multiplies the mass; the pull per amplitude is that of the
# drawn part alone (optics header).
#
# Filled volumes. Their free surfaces are film elements whose inner side is the helium: pull, coupling and force hold there as
# they stand, and no thickness lies between the surface and the place of the fields (thickness_error: 0). The helium inside
# belongs to the optical model (material helium_4); _filling says by how much it moves the resonance and whether it is there.
# Holes that fill by themselves (hole_states): the light may move them, so the push of the light is sampled on whichever film
# space a pass of the static solve stands on.
#
# All the helium at rest. A layer h on a face lets E_par and D_n pass through, so to first order in h it is the pull
# of the displacement eta = h on the light of the bare solid (optics header), whatever eps_h; a mouth adds the height
# of its meniscus over its plane (< 0), and the helium of full holes up to that plane is filling_shift:
#   d omega = int pull_density h dA + d omega_filling,   d lambda = -lambda d omega / omega   (> 0: longer),
# against the solid without helium, whether or not the light was solved with helium in the holes. Under a uniform film
# without holes d omega = uniform_g_om h. With mirror planes integral and energy are both of the drawn part. Errors:
#   thickness  the squares fall as exp(-2 g z) over the film, int_0^h exp(-2 g z) dz = h (1 - g h + ..): the film part
#              is overstated by half of thickness_error, relative order h;
#   walls      a film on a wall of radius R fills h (1 - h / 2R) (hollow), h (1 + h / 2R) (round) per area;
#   holes      filling_shift, relative order eps_h - eps_a.
# A full hole solved as empty space: the free surface moves in the field of an empty hole, whose |E_par|^2 and |D_n|^2
# differ from those over helium by up to about eps_h / eps_a - 1 (_face_error).
#
# On a vibrating solid (wall_motion.py) a joint mode moves the solid by u (w = n . u) and the surface of the film by w + eta. On
# a coated face the jump solid | helium moves by w and helium | ambient by w + eta; the weights telescope:
#   (eps_s - eps_h) w + (eps_h - eps_a) (w + eta) = (eps_s - eps_a) w + (eps_h - eps_a) eta   (the same for 1 / eps of D_n),
# the bare solid moved by w and the pull of eta alone. So with G_j the shift per amplitude a_j of the solid's own coupling
# (moving boundary and photoelastic; its rows: g_om_j per 1 m of a shape of mass m_j, G_j = g_om_j / sqrt(m_j)):
#   d omega = pull(eta) + sum_j a_j G_j,   complex amplitudes; g0 = |d omega| x_zpf / 2 pi with x_zpf of the whole mode.
# Counter-propagating light: both parts are linear in the jumps with the signs of B_x (optics.py), so they telescope
# alike, with G_j of the solid's own coupling (mechanics.optomechanics_fem). With a flow under the wave amplitudes and G
# are complex (a phase of b), x_zpf holds the energy that is conserved (modes.py), and the partner is the joint wave of
# the reversed flow. The free surface of a full hole has no solid under it: its height in space, eta + w, counts in the
# film part; the faces of the solid beside it are the interfaces solid | what the light model holds there (vacuum
# instead of helium_4: up to (eps_h - 1) / (eps_s - 1) too much for them). Left out: the change of the area and place of
# the film at rest by the strain and the tangential motion of its wall, and the solid's own shift under the film, both
# (eps_h - 1) / (eps_s - 1) x d / size against the solid part.
#   Over all modes sum (2 pi g0)^2 / Omega = (hbar / 2) G^T K^-1 G, K the static stiffness of film and solid: where a film
# wave crosses a mode of the solid the two joint modes share this sum, whatever their mixing; the parts of film and solid add in
# one of them and cancel in the other.
#
# Helium in inner corners (corners.py "Light"): the change a of its cross-section and the cross-section A at rest are
# pulled as the solved field at the round surface and below it says, int p_arc a ds and int p_in A ds (_CornerLight;
# forward, counter-propagating, open, closed form), beside the film in g_om, g0 and helium_optical_shift. The static
# push on it is the potential N hbar p_arc / rho (corner_potential), the dual of that pull, so that over all waves
# sum (2 pi g0)^2 / Omega stays the static shift by N photons / 2 N.
#
# Static deformation. The light does not know about the film in its solve, so the light comes first and the film at rest
# is then solved with mu_opt as a static potential, once: the change of the field by the deformed film is of the order
# (eps_h - 1) x thickness / decay length and left out. The studies hand over the solved optics between the two solves
# (solver_hooks.OpticalLoadSolver).
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ...core.backend import to_host
from ...model.definition_quantum import (HEAT_FIELDS, HEAT_STATED, LIGHT_HEATING_COLUMNS, LIGHT_HEATING_FEATURE,
                                         SAME_PHOTONS, noticed_heating)
from ..mechanics.optomechanics import OPTOMECHANICS_TABLE_COLUMNS, OPTOMECHANICS_TABLE_UNITS
from ..mechanics.optomechanics_open import OPTICAL_NORMALISATIONS, finish_table, resonance_messages
from ..mechanics.other_resonances import compare_resonances, with_optical_mode
from .crests import resonance_crests
from .optics import (FILM_WAVES, THIN_FILM_ERROR, counter_propagating_coupling, counter_propagating_vacuum_rate,
                     fields_at, filling_shift, forward_pull, light_near_film, optical_chemical_potential, pull_density,
                     sampled_thickness_error, stored_photon_energy, surface_optical_samples)
from .sharp_edges import edge_errors, no_edges
from .typed_light import TypedResonance

SEEN = ('yes', 'hardly', 'no', 'not known')         # does the light see a wave
FORWARD, COUNTER_PROPAGATING = 'forward', 'counter_propagating'
SCATTERING = (FORWARD, COUNTER_PROPAGATING)
RATE_COLUMN = 'counter_propagating_rate'
FILM_COLUMNS = ((RATE_COLUMN, 'Hz'), ('single_photon_shift', 'Hz'), ('rate_over_linewidth', '1'),
                ('mechanical_quality', '1'), ('single_photon_cooperativity', '1'), ('thickness_error', '1'),
                ('edge_error', '1'))
# only on a vibrating solid: the two parts whose sum g_om and g0 are, and the share of the energy in the solid
JOINT_COLUMNS = (('g_om_film', 'rad/s/m'), ('g_om_solid', 'rad/s/m'), ('g0_film', 'Hz'), ('g0_solid', 'Hz'),
                 ('solid_share', '1'))
# only on a vibrating solid with counter-propagating light: the parts whose sum counter_propagating_rate is
TURNED_COLUMNS = (('rate_film', 'Hz'), ('rate_solid', 'Hz'))
# waves below give no edge warning, their coupling is zero or cancels: x the largest one, x an even film as high
_HARDLY, _DARK = 0.05, 0.01
_NOTHING = 1e-6                                     # x an even film as high: light does not see the wave (round-off)
_CANCEL = 0.05                                      # |film + solid| below this x (|film| + |solid|): a note follows
DEFORMATION_COLUMNS = (('photon_number', '1'), ('stored_energy', 'J'), ('largest_pressure', 'Pa'),
                       ('largest_potential', 'm^2/s^2'), ('largest_thickening', 'm'), ('largest_thinning', 'm'),
                       ('optical_shift', 'Hz'), ('thickness_error', '1'))
WEIGHTINGS = ('dissipation', 'strain', 'kinetic')   # = model.definition_quantum.BATH_WEIGHTINGS
HIDDEN, LARGEST_HIDDEN = 0.1, 0.5                   # share of an arc outside the free space of light: warning, error
_DEPTHS = 4                                         # Gauss points from the corner to the arc
NO_SPLITTING = 1e-9                                 # relative_splitting up to here is round-off (a flow: about v0 / c3)
FAR_SHARE = 1e-3                                    # optics.light_near_film below which a warning follows
FACE_ERROR = 0.02                                   # _face_error from which on a warning follows
_INSET = 1e-3                                       # x the element size: temperature points lie this far in the solid
_TWO_PI = 2.0 * math.pi


# ---- samples of the light on the film ----
def solved_resonance(optical, number, asker):
    """Resonance `number` (1-based) of the last eigen solve of an optical physics; ValueError without it."""
    solve = getattr(optical, 'eigen_solve', None)
    name = getattr(optical, 'name', '')
    if solve is None:
        raise ValueError(f"{asker}: the optical physics '{name}' has no solved resonance yet")
    if not 1 <= number <= len(solve.resonances):
        raise ValueError(f"{asker}: optical resonance {number} of '{name}' was not found ({len(solve.resonances)} are "
                         'there): raise n_optical_resonances or choose another optical_mode')
    return solve.resonances[number - 1]


def _behind_helium(solver) -> np.ndarray:
    """(film elements,) bool: on the wall of an open hole (hole_filling 'automatic') that the drawing paints as liquid helium,
    where the light sees no surface."""
    space, result = solver.static_space, np.zeros(solver.static_space.n_elements, dtype=bool)
    if solver.holes is not None:
        for _, mask in solver.helium_regions:
            result |= np.asarray(to_host(mask), dtype=bool)[space.outer_elements]
        result &= (solver.holes.hole_of[space.outer_elements] >= 0) & ~space.free_surface
    return result


def _refuse_painted(solver, behind) -> None:
    if behind.any():
        numbers = np.unique(solver.holes.hole_of[solver.static_space.outer_elements[behind]])
        names = ', '.join(sorted({solver.holes.names[number] for number in numbers}))
        raise ValueError(f'{solver.label}: {len(numbers)} hole(s) ({names}) are open at this amount of helium, but the light was '
                         "solved with liquid helium in them: give their objects the material 'vacuum', or take more helium")


def film_samples(solver, optical, number, eps_helium, eps_ambient=None, optical_normalisation='automatic', degree=None,
                 elements=None):
    """optics.SurfaceOpticalSamples of an optical resonance on every element of the film (elements: those), in their order;
    ValueError when film and light do not share the mesh. A typed_light.TypedResonance gives them on the whole film."""
    if isinstance(optical, TypedResonance):
        if elements is not None or optical_normalisation == 'open':
            raise ValueError(f'{optical.label} is no solved field: it has no open-cavity form and only the whole film')
        return optical.samples(solver, eps_helium, eps_ambient)
    if elements is None:
        _refuse_painted(solver, _behind_helium(solver))
        elements = slice(None)
    space = solver.static_space
    solid = np.zeros(solver.n_grid_elements, dtype=bool)
    solid[space.parent_elements] = True
    mesh = getattr(getattr(optical, 'domain', None), 'mesh', None)
    if mesh is not solver.mesh:
        raise ValueError(f"{solver.label}: the optical physics '{getattr(optical, 'name', '')}' runs on another mesh; the "
                         'film and its light need the same one')
    return surface_optical_samples(optical, number, space.element_entities[elements], solid, eps_helium, eps_ambient=eps_ambient,
                                   mirror_factor=solver.mirror_factor, optical_normalisation=optical_normalisation,
                                   degree=degree)


def _on_samples(solver, samples, fields) -> np.ndarray:
    """(n, k, q) values of film fields (n_dofs, n) at the samples."""
    matrix = solver.static_space.sampling_matrix(samples.facets, samples.reference)
    return (matrix @ fields).T.reshape((fields.shape[1],) + samples.weights.shape)


def solid_index(solver, optical) -> float:
    """Largest refractive index of the coated solid in a 3D optical model: the shortest decay length its light can have
    in front of the surface."""
    fem = optical.fem
    permittivity = np.asarray(fem.element_materials(fem.omega)[0], dtype=np.complex128)
    largest = float(permittivity[np.unique(solver.static_space.parent_elements)].real.max())
    if not largest > 0.0:
        raise ValueError(f'{solver.label}: the coated solid has no positive permittivity in the optical model, so its '
                         'index does not bound the decay of the light: type effective_index')
    return math.sqrt(largest)


def thickness_error(solver, optical, samples, effective_index=None) -> float:
    """optics.sampled_thickness_error at the solved thickness (0..1); effective_index None: |M| / (k0 r) of a ring
    resonance, the solid's largest index in 3D; 0 for typed light, whose shift is taken as that of the film as it is."""
    if effective_index is None and samples.is_typed:
        return 0.0
    if effective_index is None and samples.azimuthal_order is None:
        effective_index = solid_index(solver, optical)
    thickness = _on_samples(solver, samples, solver.profile.thickness[:, None])[0]
    thickness[solver.static_space.free_surface] = 0.0                     # samples lie in the order of the film elements
    return sampled_thickness_error(samples, thickness, effective_index)


def _thickness_message(solver, samples, error) -> list:
    if error <= THIN_FILM_ERROR:
        return []
    return [('warning', f'the film is up to {solver.profile.maximum:.3g} m thick and the light ({samples.wavelength:.4g} m) '
                        f'falls off so fast in front of the solid that pull and force are overstated by about {error:.0%}: '
                        'they are taken at the surface of the solid (thin film)')]


def _far_message(samples, number) -> list:
    share = light_near_film(samples)
    if share >= FAR_SHARE or samples.is_typed:                # typed: definition_typed_light says it before the run
        return []
    return [('warning', f'optical resonance {number} has hardly any light at the film: about {share:.1g} of its energy '
                        'within a wavelength / 2 pi of it. It may belong to metal walls, an absorber or another body: look '
                        'at its field, choose another optical_mode, and compare helium_optical_shift')]


def _filling(solver, optical, number, samples) -> tuple:
    """(shift [Hz] of the resonance by the helium in filled volumes, faces, [(level, text)]); (0.0, .., []) without one.
    faces (film elements,): bool, a free surface of a hole that filled by itself and was empty space to the light."""
    faces = np.zeros(solver.static_space.n_elements, dtype=bool)
    if solver.holes is not None:
        return _hole_shift(solver, optical, number, samples)
    if solver.filled is None:
        return 0.0, faces, []
    shift, eps = filling_shift(samples, optical, number, solver.filled.bulk.elements)
    shift /= _TWO_PI
    if eps == samples.eps_helium:
        return shift, faces, [('info', 'the helium in the filled volumes is part of the light model and lowers the '
                                       f'resonance by about {-shift:.4g} Hz')]
    return shift, faces, [('warning', 'the light was solved without the helium in the filled volumes, which would '
                                      f'lower its resonance by about {-shift:.4g} Hz: give their objects the material '
                                      'helium_4 (after the solid)')]


def _hole_shift(solver, optical, number, samples) -> tuple:
    """_filling with hole_filling 'automatic', where the drawing may paint a hole otherwise than it came out."""
    space, hole_of = solver.static_space, solver.holes.hole_of
    inside, added, outside, opened = 0.0, 0.0, [], []        # added, outside: full, but empty space to the light
    for hole in solver.holes.holes:
        full = solver.holes.is_full(hole)
        elements = (np.flatnonzero(hole_of == hole.number) if hole.number >= 0 else
                    solver.filled.bulk.elements[hole_of[solver.filled.bulk.elements] < 0])
        shift, eps = filling_shift(samples, optical, number, elements)
        if full and eps == samples.eps_helium:
            inside += shift / _TWO_PI
        elif full:
            added += shift / _TWO_PI
            outside.append(hole)
        elif eps == samples.eps_helium:
            opened.append(hole)
        if hole.number < 0:                                               # all drawn volumes at once
            break
    messages = []
    if inside:
        messages.append(('info', 'the helium in the full holes is part of the light model and lowers the resonance by '
                                 f'about {-inside:.4g} Hz'))
    if outside:
        messages.append(('info', f'{_named(outside)} full of helium at this amount of helium, the light was solved '
                                 'with empty space there: the helium lowers the resonance by about '
                                 f'{-added:.4g} Hz to first order, good to about {_mismatch(samples):.0%} of that. '
                                 'filling_optical_shift and helium_optical_shift contain it, the solved resonance '
                                 'does not'))
    if opened:
        messages.append(('warning', f'{_named(opened)} open at this amount of helium, but the light was solved with '
                                    "helium in them: give their objects the material 'vacuum' (after the solid)"))
    faces = space.free_surface & np.isin(hole_of[space.parent_elements], [hole.number for hole in outside])
    return inside + added, faces, messages


def _named(holes) -> str:
    return f"{len(holes)} hole(s) ({', '.join(sorted({hole.name for hole in holes}))}) are"


def _mismatch(samples) -> float:
    """Relative change of the squared field at a face by helium in place of the ambient, at most about this."""
    return samples.eps_helium / samples.eps_ambient - 1.0


def _face_error(samples, moved, faces):
    """Largest relative error (...) of the pull of displacements moved (..., k, q) through the free surfaces `faces`
    (k,) whose light was solved without the helium behind them: their share of the pull (magnitudes) x _mismatch."""
    pulls = np.abs(moved) * np.abs(samples.weights * pull_density(samples, closed=True))
    whole = pulls.sum(axis=(-2, -1))
    return _mismatch(samples) * pulls[..., faces, :].sum(axis=(-2, -1)) / np.where(whole > 0.0, whole, 1.0)


def _face_message(what, error) -> tuple:
    return ('warning', f'{what} is off by up to about {error:.1%}: it moves free surfaces of full holes, where the '
                       'light was solved with empty space behind them. The shift by the helium at rest is not '
                       'affected; for exact rates at one amount of helium draw these holes as objects with the '
                       'material helium_4')


def _signed(amplitude) -> float:
    """Magnitude of a complex amplitude with the sign of its real part (module header)."""
    return math.copysign(abs(amplitude), complex(amplitude).real)


def _ratio(value, reference) -> float:
    """value / reference; a zero reference gives inf (nan for 0 / 0)."""
    if reference != 0.0:
        return value / reference
    return math.nan if value == 0.0 or math.isnan(value) else math.copysign(math.inf, value)


# ---- helium in inner corners ----
class _CornerLight:
    """The light in the helium of the inner corners (corners.py "Light"): held, a CornerHelium; samples, the
    SurfaceOpticalSamples of the film in resonance `number` of `optical`; inside False: on the round surface alone."""

    def __init__(self, held, optical, number, samples, inside=True):
        self.held, lines = held, held.lines
        way, normals, shares = held.arcs()
        nodes, weights = np.polynomial.legendre.leggauss(_DEPTHS)
        depths = 0.5 * (1.0 + nodes)
        self.inner = weights * depths                                       # 2 t dt on [0, 1]; row 0 is the arc itself
        scales = np.concatenate([[1.0], depths]) if inside else np.ones(1)
        points = lines.points[:, :, None, None] + scales[:, None, None] * way[:, :, None]             # (e, q, t, a, d)
        field, seen = fields_at(samples, optical, number, points.reshape(-1, points.shape[-1]))
        field, seen = field.reshape(points.shape[:-1] + (3,)), seen.reshape(points.shape[:-1])
        normals = normals[:, None, None]
        if samples.azimuthal_order is None:
            along = (normals * field).sum(axis=-1)
            tangential = field - along[..., None] * normals
        else:                                                               # normals (r, z), field (r, phi, z)
            along = normals[..., 0] * field[..., 0] + normals[..., 1] * field[..., 2]
            tangential = np.stack([normals[..., 0] * field[..., 2] - normals[..., 1] * field[..., 0], field[..., 1]],
                                  axis=-1)
        self.samples = replace(samples, tangential=tangential, normal=samples.eps_ambient * along)
        self.shares = shares[:, None, None] * seen
        self.hidden = 1.0 - self.shares.sum(axis=-1).min(axis=(1, 2))                                           # (e,)

    def _means(self, density) -> tuple:
        """(e, q) means of densities (e, q, t, a) over the arc and over the helium below it (None without `inside`); 0
        where no point is seen."""
        whole = self.shares.sum(axis=-1)
        rows = (density * self.shares).sum(axis=-1) / np.where(whole > 0.0, whole, 1.0)
        return rows[..., 0], rows[..., 1:] @ self.inner if rows.shape[-1] > 1 else None

    def pulls(self, scattering=FORWARD, closed=True) -> tuple:
        """(arc, inside): (e, q) numbers whose sum with a, or A, (e, q) [m^2] is the shift [rad/s]."""
        counter = scattering == COUNTER_PROPAGATING
        density = pull_density(self.samples, counter_propagating=counter, closed=closed) * (0.5 if counter else 1.0)
        return tuple(None if part is None else self.held.lines.weights * part for part in self._means(density))

    def potential(self, density, drive) -> np.ndarray:
        """(e, q) [m^2/s^2] optical potential per mass at the arcs (closed form), density [kg/m^3] of the helium."""
        return self._means(optical_chemical_potential(self.samples, density, **drive))[0]

    def changes(self, modes) -> np.ndarray:
        """(n, e, q) a [m^2] of FilmModes."""
        lines = self.held.lines
        values = np.array([lines.values(mode.extra['corner']) for mode in modes])
        return values.reshape((len(modes),) + lines.weights.shape)

    def messages(self, label) -> list:
        """A warning where part of the round helium lies outside the free space of the light model, ValueError where
        half."""
        worst = int(self.hidden.argmax())
        if not self.hidden[worst] > HIDDEN:
            return []
        text = (f'{self.hidden[worst]:.0%} of the round helium in the inner corner near {self.held.lines.place(worst)} '
                f'(radius {self.held.fillet.radius[worst].max():.3g} m) lies where the light model has no free space '
                '(a bent face, another solid, the edge of the drawing)')
        if self.hidden[worst] > LARGEST_HIDDEN:
            raise ValueError(f'{label}: {text}: its pull on the light is not known. Take less helium or leave '
                             'corner_helium out')
        return [('warning', f'{text}: the light on the rest stands for it')]


def _at_film_points(solver, asker, sample):
    """sample(degree) -> SurfaceOpticalSamples, with the degree that gives the film's own quadrature points: a Gauss
    rule of that many points per edge (optics adds 2 on quadratic edges), a face rule of degree 4 or 6."""
    reference = solver.static_space.reference_points
    points = len(reference)
    for degree in ((2 * points - 1, 2 * points - 3) if reference.ndim == 1 else (4, 6)):
        samples = sample(degree)
        if samples.reference.shape == reference.shape and np.allclose(samples.reference, reference, atol=1e-12):
            return samples
    raise RuntimeError(f'{asker}: no optical quadrature rule matches the {points} points per film element')


# ---- coupling table ----
def relative_splitting(film, mode) -> float:
    """|omega_+ - omega_-| / omega of an outline's wave (modes.FilmMode of the LinearFilm) and its partner that runs the
    other way, first order in the background flow (module header; on a vibrating wall P - T omega of vortices.py)."""
    if film.flow is None:
        return 0.0
    moved = mode.eta if film.corners is None else np.concatenate([mode.eta, mode.extra['corner']])
    work = np.vdot(moved, film.grown_flow @ mode.phi_amplitude)
    if film.wall is not None:
        amplitude, own = mode.extra['solid'], film.wall_flow
        work += np.vdot(amplitude, own.stretched @ mode.phi_amplitude) - mode.omega.real * (
            np.vdot(mode.eta, own.carried @ amplitude) - 0.5 * np.vdot(amplitude, own.turning @ amplitude))
    return abs(work.imag) / mode.total_energy


def _turned_pulls(closed, opened) -> np.ndarray:
    """(n,) pull of light that is turned around, in the closed form with the size of the table's rate, of `_amplitudes`
    (opened None: closed cavity): the pattern of the light pulls with twice G (optics.py header)."""
    even = np.abs(closed[:, 0])
    used = even if opened is None else np.abs(opened[:, 0])
    return 2.0 * closed[:, 0] * np.divide(used, even, out=np.ones_like(even), where=even > 0.0)


class FilmOptomechanicalCoupling:
    """Runtime of an optomechanical_coupling feature on a film: its settings and the table of the last evaluate. The
    studies read name, optical_physics, optical_mode, axial_wavenumber, evaluate, messages, mode_messages, table,
    opposite_waves (quantum_noise with counter-propagating light), quality_factor (Q of waves the film model leaves
    undamped; None) and quality_from (always None: a film has no thermoelastic feature)."""
    quality_from = None
    tells_orders = True                        # warns when the order of the waves does nothing to the light
    light_only = False                         # a copy that compares resonances: evaluate leaves the light's heat out
    solid_couplings = None                     # couplings of a vibrating solid to read, None: those of its features

    def __init__(self, name, optical_physics, optical_mode, *, eps_helium, eps_ambient=None, scattering=FORWARD,
                 film_wave='travelling', reference_point=None, effective_index=None, quality_factor=None,
                 optical_normalisation='automatic', film_order=0, typed_light=None):
        """typed_light: function without arguments that gives a typed_light.TypedResonance in place of a light model,
        which optical_physics then only names."""
        if scattering not in SCATTERING:
            raise ValueError(f"scattering must be one of {', '.join(SCATTERING)}, got {scattering!r}")
        if film_wave not in FILM_WAVES:
            raise ValueError(f"film_wave must be one of {', '.join(FILM_WAVES)}, got {film_wave!r}")
        if optical_normalisation not in OPTICAL_NORMALISATIONS:
            raise ValueError(f"optical_normalisation must be one of {', '.join(OPTICAL_NORMALISATIONS)}, got "
                             f'{optical_normalisation!r}')
        self.name, self.optical_physics, self.optical_mode = name, optical_physics, int(optical_mode)
        self.eps_helium, self.eps_ambient = eps_helium, eps_ambient
        self.scattering, self.film_wave, self.film_order = scattering, film_wave, int(film_order)
        self.reference_point = None if reference_point is None else np.asarray(reference_point, dtype=np.float64)
        self.effective_index, self.quality_factor = effective_index, quality_factor
        self.optical_normalisation = optical_normalisation
        self._typed_light = typed_light
        self.table = None
        self.messages, self.mode_messages = [], []   # (log level, text) of the last evaluate, of its optical mode
        self.tells_heat = False                # its messages say how hard heat that is left out pushes
        self.sight = []                        # (SEEN entry, why not '') per wave of the last evaluate

    @property
    def label(self) -> str:
        return f"optomechanical_coupling '{self.name}'"

    @property
    def typed_light(self):
        """typed_light.TypedResonance this coupling reads; None: a solved optical physics."""
        return None if self._typed_light is None else self._typed_light()

    def axial_wavenumber(self, optical):
        """None: a film has no wavenumber to set. The studies call it once the light is solved and before the film is, so
        an optical resonance whose order does not fit the film stops the run here."""
        resonance = solved_resonance(optical, self.optical_mode, self.label)
        if self.scattering == COUNTER_PROPAGATING:
            order = getattr(resonance, 'azimuthal_order', None)
            if order is None:
                raise ValueError(f"{self.label}: counter-propagating light needs a resonance that travels around the axis "
                                 f"(em_fdfd_bor); '{self.optical_physics}' has standing ones")
            if order == 0:
                raise ValueError(f"{self.label}: optical resonance {self.optical_mode} of '{self.optical_physics}' has "
                                 'azimuthal order 0 and no partner that travels the other way')
            needed = 2 * abs(int(order))
            if self.film_order != needed:
                raise ValueError(f"{self.label}: optical resonance {self.optical_mode} of '{self.optical_physics}' has "
                                 f'azimuthal order {order}; only film waves of order {needed} scatter it into its partner. '
                                 f'Set the azimuthal_order of the film (now {self.film_order}) to {needed}')
        return None

    @property
    def energy_share(self) -> float:
        """Energy of the wave the rates count / that of the travelling one."""
        return 0.5 if self.scattering == COUNTER_PROPAGATING and self.film_wave == 'standing' else 1.0

    def _references(self, solver, shapes) -> tuple:
        """(complex shapes (n,) at the reference point (1: the largest value), text)."""
        if self.reference_point is None:
            return np.ones(shapes.shape[1], dtype=np.complex128), (
                'largest thickness change' if solver.wall_motion is None else
                'larger of thickness change and displacement of the solid under the film')
        space = solver.static_space
        points = space.dof_points
        distance = np.linalg.norm(points - self.reference_point, axis=1)
        nearest = int(np.argmin(distance))
        if (distance[space.element_dofs].min(axis=1) > solver.element_sizes).all():    # by more than an element there
            raise ValueError(f'{self.label}: the reference point {tuple(self.reference_point.tolist())} m does not lie on '
                             f'the film: its nearest point is {distance[nearest]:.3g} m away')
        return (np.asarray(shapes[nearest], dtype=np.complex128),
                'thickness change at the film point (' + ', '.join(f'{value:.6g}' for value in points[nearest]) + ') m')

    def evaluate(self, optical, solver) -> dict:
        """Coupling table of every resonance of the film's last eigen solve against the optical resonance."""
        self.table, self.messages, self.mode_messages, self.tells_heat = None, [], [], False
        solve = solver.eigen_solve
        if solve is None:
            raise ValueError(f'{self.label}: the film has no solved resonances')
        self.axial_wavenumber(optical)
        if self.scattering == COUNTER_PROPAGATING and self.film_wave == 'standing':
            for resonance in solve.resonances:
                splitting = relative_splitting(solver.film, resonance.mode)
                if splitting > NO_SPLITTING:
                    raise ValueError(f'{self.label}: film_wave standing, but the vortices and persistent currents give '
                                     f'film wave {resonance.number} and its partner that runs the other way '
                                     f'frequencies {splitting * resonance.frequency:.3g} Hz apart: no pattern '
                                     'stands still. Set film_wave to travelling, or disable the flow')
        samples = film_samples(solver, optical, self.optical_mode, self.eps_helium, self.eps_ambient,
                               self.optical_normalisation)
        error = thickness_error(solver, optical, samples, self.effective_index)
        filling, faces, messages = _filling(solver, optical, self.optical_mode, samples)
        rest = _on_samples(solver, samples, solver.profile.thickness[:, None])[0]      # mouths: their height
        layer = complex(forward_pull(samples, rest)).real / _TWO_PI
        held, corners, gathered = solver.corner_helium(), None, 0.0
        if held is not None:
            corners = _CornerLight(held, optical, self.optical_mode, samples)
            messages = [*messages, *corners.messages(self.label)]
            gathered = float(np.sum(corners.pulls(closed=False)[1] * held.fillet.area).real) / _TWO_PI
        shift = layer + filling + gathered
        modes = solve.modes
        shapes = (np.stack([mode.eta for mode in modes], axis=1) if modes
                  else np.zeros((solver.static_space.n_dofs, 0)))
        references, reference_text = self._references(solver, shapes)
        at_samples = _on_samples(solver, samples, shapes)
        solid = None
        if solver.wall_motion is not None:
            solid = (_TypedSolidPart(self, solver) if samples.is_typed else
                     _SolidPart(self, solver, 'open' if samples.is_open else 'closed'))
            solid_closed, solid_used = solid.changes(modes)
            at_samples = at_samples + _mouth_motion(solver, samples, modes)
        closed = self._amplitudes(samples, at_samples, True)
        opened = self._amplitudes(samples, at_samples, False) if samples.is_open else None
        if corners is not None and modes:
            changes = corners.changes(modes)
            closed = closed + self._corner_amplitudes(corners, changes, True)
            opened = None if opened is None else opened + self._corner_amplitudes(corners, changes, False)
        film = closed if opened is None else opened
        if solid is not None:
            closed = closed + solid_closed
            opened = None if opened is None else opened + solid_used
        edges = no_edges(samples) if samples.is_typed else edge_errors(solver, optical, samples)
        motion = edges.on_edges(shapes) * float(self._shifts(samples))
        pulls = closed[:, 0] * (1.0 if self.scattering == FORWARD else 2.0)
        edge_error = edges.relative(motion, pulls)
        self.sight = self._sight(solver, samples, at_samples, pulls, film[:, 0] if solid is not None else None)
        rows = [self._row(resonance, reference, closed[index], None if opened is None else opened[index], samples, solver,
                          error) + [float(edge_error[index])]
                for index, (resonance, reference) in enumerate(zip(solve.resonances, references))]
        extra = FILM_COLUMNS
        if solid is not None:
            extra += JOINT_COLUMNS + (() if self.scattering == FORWARD else TURNED_COLUMNS)
            rows = [solid.row(row, film[index, 0], reference, mode)
                    for index, (row, reference, mode) in enumerate(zip(rows, references, modes))]
        heating, names = solver.light_heating, (*OPTOMECHANICS_TABLE_COLUMNS, *(name for name, _ in extra))
        rates, even_rates, qualities = (
            [row[names.index(name)] for row in rows]
            for name in ('g0' if self.scattering == FORWARD else RATE_COLUMN, 'g0_closed', 'mechanical_quality'))
        if self.light_only:
            heating = None
        elif heating is not None and heating.coupling.name == self.name:         # itself, or its copy (light_coupling)
            # the force of the heat is that of the closed form; its ratio is to the rate of the table (open cavities)
            if self.scattering == FORWARD:
                pulls = [pull * rate / even if even else pull
                         for pull, rate, even in zip(closed[:, 0], rates, even_rates)]
            else:
                pulls = _turned_pulls(closed, opened)
            found = heating.rows(solver, optical, samples, pulls, rates, qualities)
            extra += LIGHT_HEATING_COLUMNS
            rows = [row + own for row, own in zip(rows, found)]
            messages = [*messages, *heating.messages]
        else:
            from .light_heating import heat_left_out
            found = heat_left_out(self, solver, optical, samples, modes,
                                  pulls if self.scattering == FORWARD else 2.0 * closed[:, 0], rates)
            heating, messages, self.tells_heat = None, [*messages, *(found or ())], found is not None
        uniform = forward_pull(samples, np.ones(samples.weights.shape))
        forward = self.scattering == FORWARD
        table = {
            'kind': 'table', 'columns': [*OPTOMECHANICS_TABLE_COLUMNS, *(name for name, _ in extra)],
            'units': [*OPTOMECHANICS_TABLE_UNITS, *(unit for _, unit in extra)], 'rows': rows,
            'optical_physics': self.optical_physics, 'optical_mode': self.optical_mode,
            'optical_frequency': samples.omega / _TWO_PI, 'optical_wavelength': samples.wavelength, 'n_eff': None,
            'n_group': None, 'length': None, 'mirror_factor': samples.mirror_factor, 'scattering': self.scattering,
            'axial_wavenumber': None, 'normalisation': 'max' if self.reference_point is None else 'point',
            'reference': reference_text, 'reference_node': None, 'optical_azimuthal_order': samples.azimuthal_order,
            'mechanical_azimuthal_order': None if samples.azimuthal_order is None else solver.azimuthal_order,
            'film_wave': 'rings' if solver.azimuthal_order == 0 else ('travelling' if forward else self.film_wave),
            'helium_permittivity': samples.eps_helium, 'ambient_permittivity': samples.eps_ambient,
            'film_thickness': float(solver.profile.volume.sum() / solver.part_areas.sum()), 'thickness_error': error,
            'filling_optical_shift': filling, 'film_optical_shift': layer, 'helium_optical_shift': shift,
            'helium_wavelength_shift': -samples.wavelength * shift * _TWO_PI / samples.omega,
            'uniform_g_om': complex(uniform).real, 'rate_column': 'g0' if forward else RATE_COLUMN,
            'dispersive': forward}
        if heating is not None:
            table[HEAT_STATED] = True
            table.update(heating.rest_numbers)
        if corners is not None:
            table['corner_optical_shift'] = gathered
        if solid is not None:
            table.update(solid_physics=solver.solid_name, solid_coupling=solid.name)
        finish_table(table, self, SimpleNamespace(open=True if samples.is_open else None, q_factor=samples.q_factor,
                                                  open_reason=samples.open_reason), optical)
        counted = np.abs(pulls) >= np.maximum(_HARDLY * np.abs(pulls).max(initial=0.0),
                                              _DARK * abs(uniform) * np.abs(shapes).max(axis=0, initial=0.0))
        self.messages = [*self.messages, *messages, *self._notes(solver, samples, error, references),
                         *self._edge_messages(solver, edges, motion, pulls, np.where(counted, edge_error, -1.0),
                                              _TWO_PI * layer)]
        self.messages.append(('info', f"the helium at rest shifts the resonance by {shift:.4g} Hz "
                                      f"({table['helium_wavelength_shift']:+.4g} m) to first order: film {layer:.4g} "
                                      f'Hz, full holes {filling:.4g} Hz'
                                      + ('' if corners is None else f', helium in inner corners {gathered:.4g} Hz')))
        if solid is not None:
            self.messages += solid.messages(solver)
        if faces.any() and modes:
            errors = _face_error(samples, at_samples, faces)
            if errors.max() > FACE_ERROR:
                worst = int(errors.argmax())
                self.messages.append(_face_message(f'the pull of film wave {worst + 1} on the light (g_om, g0)',
                                                   float(errors[worst])))
        table['notes'] = [text for _, text in (*self.mode_messages, *self.messages)]
        self.table = table
        return table

    def compare_resonances(self, optical, solver, read=()) -> bool:
        """other_resonances.compare_resonances after an evaluate; on a solid that vibrates too, with its own coupling to
        the same resonance."""
        def other_coupling(number):
            one = with_optical_mode(self, number)
            if solver.wall_motion is not None:
                own = self.solid_couplings or solver.solid_physics.optomechanical_couplings
                one.solid_couplings = [with_optical_mode(part, number) for part in own
                                       if part.table is not None and part.optical_physics == self.optical_physics
                                       and int(part.optical_mode) == self.optical_mode
                                       and part.table['scattering'] == self.scattering]
                for part in one.solid_couplings:
                    part.evaluate(optical, solver.solid_physics)
            return one
        return compare_resonances(self, optical, solver, other_coupling, read)

    def opposite_waves(self, optical, solver) -> list:
        """Counter-propagating table, one dict per row for the partner of that wave that runs around the axis the other
        way (order -m: the wave of the reversed flow): 'frequency' [Hz], 'rate' [Hz] as RATE_COLUMN, 'quality', 'share'
        of its energy in the shape of the wave, and HEAT_FIELDS where the light heats. Without a flow the numbers of the
        row itself. One more eigen solve with a flow."""
        if self.scattering != COUNTER_PROPAGATING or self.film_wave != 'travelling':
            raise ValueError(f'{self.label}: single running waves need scattering {COUNTER_PROPAGATING} and film_wave '
                             f'travelling (now {self.scattering}, {self.film_wave})')
        if self.table is None or solver.eigen_solve is None:
            raise ValueError(f'{self.label}: not evaluated yet')
        place = {name: self.table['columns'].index(name) for name in ('frequency', RATE_COLUMN, 'mechanical_quality')}
        heat = {name: self.table['columns'].index(name) for name in HEAT_FIELDS if name in self.table['columns']}
        if solver.film.flow is None:
            return [{'frequency': row[place['frequency']], 'rate': row[place[RATE_COLUMN]],
                     'quality': row[place['mechanical_quality']], 'share': 1.0,
                     **{name: row[column] for name, column in heat.items()}} for row in self.table['rows']]
        found = solver.vortices.opposite_waves(solver.eigen_solve)
        samples = film_samples(solver, optical, self.optical_mode, self.eps_helium, self.eps_ambient,
                               self.optical_normalisation)
        shapes = np.stack([mode.eta for mode, _ in found], axis=1)
        at_samples, waves = _on_samples(solver, samples, shapes), [mode for mode, _ in found]
        if solver.wall_motion is not None:
            at_samples = at_samples + _mouth_motion(solver, samples, waves)
        amplitudes = self._amplitudes(samples, at_samples, not samples.is_open)
        if solver.wall_motion is not None:
            solid = _SolidPart(self, solver, 'open' if samples.is_open else 'closed')
            amplitudes = amplitudes + solid.changes(waves)[1]
        held, changes = solver.corner_helium(), None
        if held is not None:
            corners = _CornerLight(held, optical, self.optical_mode, samples)
            changes = corners.changes(waves)
            amplitudes = amplitudes + self._corner_amplitudes(corners, changes, not samples.is_open)
        forces = [{}] * len(found)
        if heat:                                       # never with a wall that moves: refused beside a temperature
            closed = amplitudes
            if samples.is_open:
                closed = self._amplitudes(samples, at_samples, True)
                closed = closed if held is None else closed + self._corner_amplitudes(corners, changes, True)
            forces = [dict(zip(HEAT_FIELDS, (force.zeta.real, 0.0 - force.zeta.imag, force.power_per_photon)))
                      for force in solver.light_heating.opposite_forces(solver, optical, samples, waves,
                                                                        _turned_pulls(closed, amplitudes))]
        result = []
        for (mode, share), (coupling, _), force in zip(found, amplitudes, forces):
            mass = mode.effective_mass(1.0) * solver.mirror_factor
            rate = float(counter_propagating_vacuum_rate(abs(coupling), mass, mode.omega.real, self.film_wave))
            result.append({'frequency': mode.frequency, 'rate': rate / _TWO_PI,
                           'quality': self._quality(SimpleNamespace(q_factor=mode.q_factor)), 'share': share, **force})
        return result

    def _edge_messages(self, solver, edges, motion, pulls, errors, layer) -> list:
        """EdgeErrors.messages on the wave with the largest of `errors` (-1: a wave that hardly couples) and on the
        shift `layer` [rad/s] by the film at rest."""
        parts = []
        if len(edges) and np.any(pulls) and errors.max() >= 0.0:
            wave = int(errors.argmax())
            rate = 'g0' if self.scattering == FORWARD else RATE_COLUMN
            parts.append((f'{rate} of film wave {wave + 1}', motion[:, wave], pulls[wave]))
        parts.append(('the shift by the film at rest', edges.on_edges(solver.profile.thickness), layer))
        return edges.messages(parts, solver.profile.maximum)

    def _shifts(self, samples) -> bool:
        """Whether waves of the film's order act on the light at first order (optics.forward_pull,
        counter_propagating_coupling)."""
        if samples.azimuthal_order is None:
            return True
        return self.film_order == (0 if self.scattering == FORWARD else 2 * abs(samples.azimuthal_order))

    def _sight(self, solver, samples, shapes, pulls, film) -> list:
        """[(entry of SEEN, why the light does not see the wave)] per wave. shapes (n, k, q): thickness change at the
        samples; pulls (n,): of the closed form; film (n,): the film's part where a solid vibrates too, else None."""
        turned = self.scattering == COUNTER_PROPAGATING
        density = np.abs(pull_density(samples, counter_propagating=turned, closed=True))
        weights, count = samples.weights * density, len(pulls)
        even, light_order = float(weights.sum()), samples.azimuthal_order
        if not (count and even > 0.0):
            return [(SEEN[2], 'the light does not reach the film')] * count
        heights = np.abs(shapes)
        largest = np.array([1.0 if solver.wall_motion is not None else max(float(height.max()), 1e-300)
                            for height in heights])
        met = np.tensordot(heights, weights, axes=2) / (even * largest)
        lit = density[samples.weights > 0.0]
        level, found = samples.is_typed and np.ptp(lit) <= 1e-9 * lit.max(), []
        crests = None
        for index, (pull, height) in enumerate(zip(np.abs(pulls), largest)):
            share = float(pull) / (even * height)
            if math.isnan(share):
                found.append((SEEN[3], 'how far the solid moves the light is not typed'))
                continue
            if share >= _DARK:
                found.append((SEEN[0], ''))
                continue
            if film is not None and abs(film[index]) >= _DARK * even:
                text = 'the parts of film and solid cancel'
            elif not self._shifts(samples):
                order = abs(light_order)
                text = ('symmetry: ' + (f'light of order {order} sees waves of order 0 (shift) and {2 * order} (turned '
                                        f'round, {order} - -{order})' if order else
                                        'light that is even around the axis sees waves of order 0 only')
                        + f', this one has order {self.film_order}')
            elif met[index] < _DARK:
                text = 'the film hardly moves where the light is'
            elif level:
                text = 'the light is as strong everywhere (light_profile), so thicker and thinner places cancel'
            else:
                crests = crests or _crest_orders(solver)
                around = crests[index]
                text = ('thicker and thinner places under the light cancel'
                        + (f' ({around} crests around)' if around else ''))
            nothing = share <= _NOTHING
            found.append((SEEN[2] if nothing else SEEN[1],
                          text if nothing else f'{text}; {share:.1g} of the shift by an even film is left'))
        return found

    def _corner_amplitudes(self, corners, changes, closed) -> np.ndarray:
        """_amplitudes of the changes (n, e, q) [m^2] in the corners."""
        weights = corners.pulls(self.scattering, closed)[0] * float(self._shifts(corners.samples))
        in_phase, quarter = (np.tensordot(part, weights, axes=2) for part in (changes.real, changes.imag))
        return np.stack([np.real(in_phase) + 1j * np.real(quarter),
                         2.0 * (np.imag(in_phase) + 1j * np.imag(quarter))], axis=1)

    def _amplitudes(self, samples, shapes, closed) -> np.ndarray:
        """(n, 2) complex change of the optical frequency and of the linewidth [rad/s/m] per unit shape (counter
        propagating: coupling G and the like part of its imaginary response)."""
        def overlap(values):
            if self.scattering == COUNTER_PROPAGATING:
                return np.asarray(counter_propagating_coupling(samples, values, self.film_order, closed=closed))
            order = 0 if samples.azimuthal_order is None else self.film_order
            return np.asarray(forward_pull(samples, values, order, closed=closed))
        in_phase = overlap(shapes.real)
        quarter = overlap(shapes.imag) if np.iscomplexobj(shapes) else np.zeros_like(in_phase)
        return np.stack([np.real(in_phase) + 1j * np.real(quarter),
                         2.0 * (np.imag(in_phase) + 1j * np.imag(quarter))], axis=1)

    def _row(self, resonance, reference, closed, opened, samples, solver, error) -> list:
        """One table row; amplitudes are per 1 m of the largest thickness change, the g_om columns per 1 m at the
        reference point."""
        mode, omega = resonance.mode, float(resonance.omega)
        whole = samples.mirror_factor * self.energy_share
        zero_point = mode.zero_point_thickness(1.0) / math.sqrt(whole)
        frequency, linewidth = closed if opened is None else opened
        if self.scattering == FORWARD:
            pull, closed_pull = _signed(frequency), _signed(closed[0])
            if opened is not None:
                broadening = _signed(linewidth)
            else:
                broadening = 0.0 if math.isinf(samples.q_factor) else math.nan
            size = abs(complex(reference))
            sign = -1.0 if complex(reference).real < 0.0 else 1.0
            g_om, dkappa = sign * _ratio(pull, size), sign * _ratio(broadening, size)
            g0, g_kappa, g0_closed = (value * zero_point / _TWO_PI for value in (pull, broadening, closed_pull))
            rate, counter = abs(g0), math.nan
            shift = _ratio(g0 ** 2, omega / _TWO_PI)
        else:
            g_om = dkappa = g0 = g_kappa = g0_closed = shift = math.nan
            counter = rate = float(counter_propagating_vacuum_rate(abs(frequency), mode.effective_mass(1.0) * whole, omega,
                                                                   self.film_wave)) / _TWO_PI
        quality = self._quality(resonance)
        kappa, gamma = samples.kappa / _TWO_PI, omega / _TWO_PI / quality
        cooperativity = _ratio(4.0 * rate ** 2, kappa * gamma)
        return [resonance.number, resonance.frequency, mode.effective_mass(reference) * whole,
                zero_point * abs(complex(reference)), g_om, math.nan, g_om, math.nan, g0, math.nan, g0, math.nan, dkappa,
                g_kappa, g0_closed, counter, shift, _ratio(rate, kappa), quality, cooperativity, error]

    def _quality(self, resonance) -> float:
        """Q of the wave: from the damping in the film model, else the typed one, else inf; nan for a growing wave."""
        quality = float(resonance.q_factor)
        if quality < 0.0:
            return math.nan
        if math.isinf(quality) and self.quality_factor is not None:
            return float(self.quality_factor)
        return quality

    def _notes(self, solver, samples, error, references) -> list:
        notes = [] if self.mode_messages else _far_message(samples, self.optical_mode)
        notes += _thickness_message(solver, samples, error)
        if (self.scattering == FORWARD and samples.azimuthal_order is not None and solver.azimuthal_order
                and self.tells_orders):
            notes.append(('warning', f'film waves of azimuthal order {solver.azimuthal_order} change the light path as much '
                                     'as they shorten it: they do not shift a resonance that travels around the axis (g0 is '
                                     'exactly 0). Use order 0, or counter-propagating light with twice the optical order'))
        if self.scattering == COUNTER_PROPAGATING:
            notes.append(('info', f'{RATE_COLUMN} is the rate between the two light waves around the axis by one '
                                  f'{self.film_wave} film wave, no frequency shift: the g_om and g0 columns are empty'))
        if samples.is_typed:
            notes.append(('info', 'the light is typed: its shift by an even film is taken as it is, '
                                  'thickness_error and edge_error estimate nothing (0)'))
        if solver.mirror_factor != 1.0:
            notes.append(('info', f'effective masses are of the whole film, {solver.mirror_factor:g} x the drawn part '
                                  '(mirror planes)'))
        for text in dict.fromkeys(text.partition(';')[0] for _, text in self.sight if text):
            if not self._shifts(samples):      # said by the warning above
                break
            numbers = [str(number) for number, (_, own) in enumerate(self.sight, 1) if own.partition(';')[0] == text]
            notes.append(('info', f"the light hardly sees wave {', '.join(numbers)}: {text}"))
        still = [number for number, reference in enumerate(references, 1) if reference == 0.0]
        if still:
            notes.append(('warning', f"the film does not move at the reference point in wave {', '.join(map(str, still))}: "
                                     'its effective mass and g_om there are infinite (g0 is not affected)'))
        return notes


def _crest_orders(solver) -> tuple:
    """Crests around per wave of the last eigen solve, None where there is no single number."""
    crests = resonance_crests(solver)
    return (None,) * len(solver.eigen_solve.resonances) if crests is None else crests.orders


# ---- the vibrating solid under the film (module header) ----
class _SolidPart:
    """What the solid of the joint modes does to the light: its own optomechanical_coupling to the same optical resonance (name),
    evaluated on its bare modes just before."""

    def __init__(self, coupling, solver, form):
        self.coupling, forward = coupling, coupling.scattering == FORWARD
        found = [own for own in coupling.solid_couplings or solver.solid_physics.optomechanical_couplings
                 if own.table is not None and own.optical_physics == coupling.optical_physics
                 and int(own.optical_mode) == coupling.optical_mode and own.table['scattering'] == coupling.scattering]
        if not found:
            raise ValueError(f"{coupling.label}: the solid '{solver.solid_name}' under the film needs an optomechanical_coupling "
                             f"to the same optical mode {coupling.optical_mode} of '{coupling.optical_physics}' "
                             f'(scattering {coupling.scattering}): its own part belongs to every joint mode')
        if len(found) > 1:
            raise ValueError(f"{coupling.label}: {', '.join(repr(own.name) for own in found)} of '{solver.solid_name}' "
                             'all belong to its light: which one is the part of the solid is open. Keep one enabled')
        self.name, self.mirror_factor, table = found[0].name, solver.mirror_factor, found[0].table
        if table['optical_normalisation'] != form:
            raise ValueError(f"{coupling.label} uses the {form} optical normalisation, '{self.name}' of '{solver.solid_name}' "
                             f"the {table['optical_normalisation']} one: give both the same optical_normalisation")
        numbers = solver.solid_modes.numbers
        if len(table['rows']) != len(numbers):
            raise RuntimeError(f"{coupling.label}: '{self.name}' has {len(table['rows'])} modes, the film {len(numbers)}")
        rows = np.array(table['rows'], dtype=np.float64).reshape(len(numbers), -1)
        column = dict(zip(table['columns'], rows.T))
        # amplitudes a belong to shapes of unit mass of the drawn part; a wave around the axis shifts nothing (exactly)
        size = np.sqrt(column['effective_mass'] / table['mirror_factor'])
        weight = (0.0 if forward and solver.azimuthal_order else 1.0) / size
        if forward:
            closed = column['g0_closed'] * _TWO_PI / column['zero_point_motion']
            parts = column['g_om_moving_boundary'], column['g_om_photoelastic'], column['dkappa_dx']
        else:
            rates = found[0].turning
            closed, parts = rates.closed, (rates.moving, rates.photoelastic, rates.linewidth)
        self.moving, self.photoelastic, self.linewidth, self.closed = (weight * part for part in (*parts, closed))
        self.shares = []                       # (resonance number, |film + solid| / (|film| + |solid|))

    def changes(self, modes) -> tuple:
        """(closed, used) (n, 2): complex change of frequency and linewidth [rad/s/m] of each FilmMode, as
        FilmOptomechanicalCoupling._amplitudes, in the closed form and in the one the table uses."""
        amplitudes = np.array([mode.extra['solid'] for mode in modes]).reshape(len(modes), len(self.moving))
        linewidth = amplitudes @ self.linewidth
        return tuple(np.stack([amplitudes @ part, linewidth], axis=1)
                     for part in (self.closed, self.moving + self.photoelastic))

    def row(self, row, film, reference, mode) -> list:
        """The table row with its parts: each in phase with the sum, so that they add up to the signed g_om and g0, or to
        the rate of counter-propagating light."""
        moving, photoelastic = mode.extra['solid'] @ self.moving, mode.extra['solid'] @ self.photoelastic
        solid = moving + photoelastic
        total = film + solid
        whole = abs(film) + abs(solid)
        self.shares.append((row[0], abs(total) / whole if whole else 1.0))
        if self.coupling.scattering != FORWARD:
            phase = np.conj(total) / abs(total) if total else 1.0
            per_metre = float(counter_propagating_vacuum_rate(
                1.0, mode.effective_mass(1.0) * self.mirror_factor * self.coupling.energy_share, mode.omega.real,
                self.coupling.film_wave)) / _TWO_PI
            return row + [math.nan] * 4 + [mode.solid_share] + [per_metre * float((part * phase).real)
                                                                for part in (film, solid)]
        phase = np.conj(total) / abs(total) * math.copysign(1.0, total.real) if total else 1.0
        size = abs(complex(reference))
        sign = -1.0 if complex(reference).real < 0.0 else 1.0
        zero_point = mode.zero_point_thickness(1.0) / math.sqrt(self.mirror_factor)
        parts = [float((part * phase).real) for part in (film + moving, photoelastic, film, solid)]
        per_metre = [sign * _ratio(part, size) for part in parts]
        rates = [part * zero_point / _TWO_PI for part in parts]
        row[4:6], row[8:10] = per_metre[:2], rates[:2]
        return row + per_metre[2:] + rates[2:] + [mode.solid_share]

    def messages(self, solver) -> list:
        rate, belongs = ('g_om and g0', 'are') if self.coupling.scattering == FORWARD else (RATE_COLUMN, 'is')
        texts = [('info', f"{rate} {belongs} of joint modes: the film (its thickness change) and the solid "
                          f"'{solver.solid_name}' "
                          f"(its '{self.name}', taken with the film's amplitudes); the rows of '{self.name}' itself are of the "
                          'solid without helium')]
        dark = [f'{number} ({share:.1%} of both together)' for number, share in self.shares if share < _CANCEL]
        if dark:
            texts.append(('info', f"in joint mode {', '.join(dark)} the parts of film and solid cancel: what is left "
                                  f'of {rate} carries the errors of both (thickness_error)'))
        if solver.filled is not None:
            texts.append(('info', 'on the walls of full holes the solid is taken against what the light model holds in them: '
                                  "helium_4 is right, with 'vacuum' their part is too large by the relative order (eps_helium - "
                                  '1) / (eps_solid - 1)'))
        return texts


class _TypedSolidPart(_SolidPart):
    """The same under typed light: shift_per_displacement [Hz/m] of the coupling of film and solid, x a_x, the
    displacement of a vibration at its largest place (partner along x only, wall_in_time.py). Not typed: the parts of
    the solid and all sums are nan."""

    def __init__(self, coupling, solver):
        from .wall_in_time import mode_signs
        self.coupling, self.mirror_factor, self.name = coupling, solver.mirror_factor, 'shift_per_displacement'
        self.shift, self.shares, modes = solver.shift_per_displacement, [], solver.solid_modes
        if solver.static_space.kind == 'outline' and solver.azimuthal_order:
            self.shift = 0.0                   # light that is even around the axis: exactly
        count = len(modes.numbers)
        self.moving, self.photoelastic, self.linewidth = np.zeros((3, count))
        if self.shift:
            body = modes.body                  # a planar film (solver_flat.follow_solid): both partners of each mode
            alone = len(body.numbers)
            self.moving[:alone] = _TWO_PI * self.shift * mode_signs(solver.solid_face, body.entities, body.shapes) * [
                modes.largest_displacement(unit) for unit in np.eye(count)[:alone]]
        self.closed = self.moving

    def changes(self, modes) -> tuple:
        found = super().changes(modes)
        return found if self.shift is not None else tuple(np.full_like(part, math.nan) for part in found)

    def row(self, row, film, reference, mode) -> list:
        row = super().row(row, film, reference, mode)
        if self.shift is None:
            names = [name for name, _ in JOINT_COLUMNS]
            unknown = [names.index(name) - len(names) for name in ('g_om_solid', 'g0_solid')]
            for place in (4, 5, 8, 9, *unknown):
                row[place] = math.nan
        return row

    def messages(self, solver) -> list:
        if self.shift is not None:
            return [('info', f"g_om and g0 are of joint modes: the film, and '{solver.solid_name}' by "
                             f'shift_per_displacement = {self.shift:.6g} Hz/m')]
        flat = solver.static_space.kind == 'planar'
        return [('warning', f"'{solver.solid_name}' vibrates under the film, and how far that moves typed light is not "
                            'known: g0 is left empty, g0_film is the part of the film alone. '
                            + ('Type shift_per_displacement in the coupling solid_superfluid_motion (0: not at all)'
                               if flat else 'A light model (optical_physics) has both parts'))]


def _mouth_motion(solver, samples, modes) -> np.ndarray:
    """(n, k, q) displacement [m] along the normal of the plane of the free surfaces of full holes, which move with their rim;
    0 on coated faces."""
    motion, free = solver.wall_motion, solver.static_space.free_surface
    result = np.zeros((len(modes),) + samples.weights.shape, dtype=np.complex128)
    if not (free.any() and modes):
        return result
    amplitudes = np.array([mode.extra['solid'] for mode in modes]).T                                 # (k modes, n)
    for axis in range(samples.normals.shape[-1]):
        result += _on_samples(solver, samples, motion.shapes[:, axis] @ amplitudes) * samples.normals[..., axis]
    result[:, ~free] = 0.0
    return result


# ---- static deformation by light ----
class OpticalDeformation:
    """Runtime of an optical_deformation feature: the light of one resonance as a static potential of the film. drive:
    keywords of optics.stored_photon_energy. Registered with add_static_potential(name, self.potential) and in
    solver.optical_loads; without a solved light the potential is 0."""

    def __init__(self, name, optical_physics, optical_mode, drive, *, eps_helium, eps_ambient=None, effective_index=None):
        self.name, self.optical_physics, self.optical_mode = name, optical_physics, int(optical_mode)
        self.drive, self.eps_helium, self.eps_ambient = dict(drive), eps_helium, eps_ambient
        self.effective_index = effective_index
        self.reset()

    @property
    def label(self) -> str:
        return f"optical_deformation '{self.name}'"

    def reset(self) -> None:
        self.values = self.samples = self.dark_film = self.error = None
        self._optical = self._space = self._behind = None

    def potential(self, solver, space):
        """mu_opt [m^2/s^2] at the quadrature points; 0 before the light is known."""
        if self.values is None:
            return 0.0
        self._follow(solver)
        return self.values

    def bind(self, optical, solver, dark_film) -> list:
        """Take the light of a solved optical physics; dark_film: DarkFilm without any light. The caller invalidates the film.
        -> [(level, text)]."""
        solved_resonance(optical, self.optical_mode, self.label)
        self._optical, self.dark_film = optical, dark_film
        self._sample(solver)
        _refuse_painted(solver, self._behind)
        self.error = thickness_error(solver, optical, self.samples, self.effective_index)
        energy = stored_photon_energy(self.samples, **self.drive)
        about = resonance_messages(optical, self.optical_mode) or _far_message(self.samples, self.optical_mode)
        return [('info', f"'{self.name}': the light of '{self.optical_physics}' ({energy:.4g} J) pulls on the film with up to "
                         f'{solver.helium.density * float(np.abs(self.values).max()):.4g} Pa'),
                *about,
                *_thickness_message(solver, self.samples, self.error)]

    def face_messages(self, solver, change) -> list:
        """Warnings where the push peaks at sharp edges (sharp_edges.py) and where it moves free surfaces the light does
        not know (module header); change (n_dofs,) [m]."""
        self._follow(solver)
        edges = edge_errors(solver, self._optical, self.samples)
        moved = _on_samples(solver, self.samples, change[:, None])[0]
        pull = complex(forward_pull(self.samples, moved, closed=True)).real
        messages = edges.messages([(f"the pull of the light '{self.name}' on the film", edges.on_edges(change), pull)],
                                  solver.profile.maximum)
        if solver.holes is None or self._behind.any():                    # result() refuses the latter
            return messages
        faces = _hole_shift(solver, self._optical, self.optical_mode, self.samples)[1]
        if not faces.any():
            return messages
        error = float(_face_error(self.samples, moved, faces))
        if error > FACE_ERROR:
            messages.append(_face_message(f"the push of the light '{self.name}' on the film", error))
        return messages

    def corner_potential(self, solver, held) -> np.ndarray:
        """(e, q) mu_opt [m^2/s^2] on the helium `held` (corners.CornerHelium) in the inner corners of the present film
        space; 0 where the light model has helium in front of the wall."""
        self._follow(solver)
        light = self._corner_light(held)
        return np.where(self._behind[held.lines.faces].any(axis=1)[:, None], 0.0,
                        light.potential(solver.helium.density, self.drive))

    def _corner_light(self, held):
        return _CornerLight(held, self._optical, self.optical_mode, self.samples, inside=False)

    def corner_messages(self, solver) -> list:
        """A note where the light model has no free space for the helium in inner corners."""
        self._follow(solver)
        held = solver.corner_helium()
        return [] if held is None or self._behind.any() else self._corner_light(held).messages(self.label)

    def _follow(self, solver) -> None:
        """Sample the light again where holes filled or emptied since."""
        if solver.holes is not None and solver.static_space is not self._space:
            self._sample(solver)

    def _sample(self, solver) -> None:
        """samples and values on the present film space."""
        optical, space = self._optical, solver.static_space
        # while helium is added every solve starts with open holes: no pull on walls the light knows under helium
        self._behind = _behind_helium(solver)
        seen = np.flatnonzero(~self._behind)
        samples = _at_film_points(solver, self.label, lambda degree: film_samples(
            solver, optical, self.optical_mode, self.eps_helium, self.eps_ambient, degree=degree, elements=seen))
        values = optical_chemical_potential(samples, solver.helium.density, **self.drive)
        if values.shape != (len(seen), space.n_points):
            raise RuntimeError(f'{self.label}: potential of shape {values.shape} for {len(seen)} film elements')
        self.values = np.zeros((space.n_elements, space.n_points))
        self.values[seen] = values
        self.samples, self._space = samples, space

    def result(self, solver) -> dict:
        """Table of one row (DEFORMATION_COLUMNS) and the light it belongs to; ValueError before the light is known."""
        if self.values is None:
            raise ValueError(f'not solved yet: {self.label} needs an optomechanics or quantum noise study')
        from ...core.constants import HBAR
        change = self.dark_film.change(solver)
        self._follow(solver)
        _refuse_painted(solver, self._behind)
        samples = self.samples
        energy = stored_photon_energy(samples, **self.drive)
        at_samples = _on_samples(solver, samples, change[:, None])[0]
        largest = float(np.abs(self.values).max())
        shift = complex(forward_pull(samples, at_samples, closed=True)).real
        held = solver.corner_helium()
        if held is not None:
            shift += float(np.sum(self._corner_light(held).pulls()[0] * self.dark_film.corner_change(solver)))
        row = [energy / (HBAR * samples.omega), energy, solver.helium.density * largest, -largest,
               max(float(change.max()), 0.0), max(-float(change.min()), 0.0),
               shift / _TWO_PI, self.error]
        messages = self._heat_messages(solver, row[0])
        return {'kind': 'table', 'columns': [name for name, _ in DEFORMATION_COLUMNS],
                'units': [unit for _, unit in DEFORMATION_COLUMNS], 'rows': [row],
                'optical_physics': self.optical_physics, 'optical_mode': self.optical_mode,
                'optical_wavelength': samples.wavelength, 'helium_permittivity': samples.eps_helium,
                'ambient_permittivity': samples.eps_ambient,
                'warnings': [text for level, text in messages if level == 'warning'],
                'notes': [text for level, text in messages if level == 'info']}

    def held_photons(self) -> float:
        """Photons whose pull the film at rest has; nan before the light is known."""
        from ...core.constants import HBAR
        return (math.nan if self.samples is None else
                stored_photon_energy(self.samples, **self.drive) / (HBAR * self.samples.omega))

    def _heat_messages(self, solver, photons) -> list:
        """[(level, text)] whether the film at rest has the heat of these photons as well as their pull."""
        heating = solver.light_heating
        pull = f'the film at rest has the pull of {photons:.4g} photons'
        if heating is None:
            from .light_heating import not_with
            return [('info', f'{pull}, but not the heat they leave where the resonator absorbs light. ' + (
                not_with(solver) or f'{LIGHT_HEATING_FEATURE} with steady_photons {photons:.4g} adds it'))]
        if not heating.heats:
            return []
        light = heating.coupling
        if (light.optical_physics, light.optical_mode) != (self.optical_physics, self.optical_mode):
            return [('info', f"{pull}, but not their heat: {heating.label} knows that of the light of '{light.name}' "
                             'only')]
        return pull_without_heat(solver, pull, photons)


def pull_without_heat(solver, pull, photons) -> list:
    """[(level, text)] where the film at rest has the `pull` (text) of `photons`, but solver.light_heating the heat of
    another number."""
    heating = solver.light_heating
    steady = heating.steady_photons
    if steady and abs(photons - steady) <= SAME_PHOTONS * steady:
        return []
    rise = abs(photons - steady) * max((force.heating_per_photon for force in heating.forces), default=math.nan)
    noticed = rise > noticed_heating(solver.film_heat.start)
    if steady:
        return [('warning' if noticed else 'info', (
            f'{pull}, but the heat of {steady:.4g} (steady_photons of {heating.label})'
            + (f', a difference of about {rise:.2g} K' if math.isfinite(rise) else '')
            + ': one light has one photon number, so give both the same'))]
    return [('warning' if noticed else 'info', (
        f'{pull}, but not their heat' + (f', which would warm it by up to {rise:.2g} K' if math.isfinite(rise) else '')
        + f': give {heating.label} steady_photons {photons:.4g}'))]


class DarkFilm:
    """The film at rest without light, against which the light moves it."""

    def __init__(self, solver):
        self.thickness = solver.profile.thickness.copy()
        self.entities = solver.static_space.dof_entities
        self.full = None if solver.holes is None else solver.holes.full.copy()
        held = solver.corner_helium()
        self.corners = None if held is None else (held.lines, held.fillet.area)
        self._kept = None

    def keep(self, solver) -> None:
        """The film changes from now on for other reasons than this light: `change` stays that of the present film."""
        self._kept = None
        self._kept = self.change(solver), None if self.corners is None else self.corner_change(solver)

    def change(self, solver) -> np.ndarray:
        """(n_dofs,) [m] thickness now less this one; 0 where a hole changed its state and only one of both films lies."""
        if self._kept is not None:
            return self._kept[0]
        thickness, entities = solver.profile.thickness, solver.static_space.dof_entities
        if entities is self.entities or np.array_equal(entities, self.entities):
            return thickness - self.thickness
        place = np.minimum(np.searchsorted(self.entities, entities), len(self.entities) - 1)
        common = self.entities[place] == entities
        return np.where(common, thickness - self.thickness[place], 0.0)

    def corner_change(self, solver) -> np.ndarray:
        """(e, q) [m^2] cross-section of the helium in inner corners now less that without light; 0 on a corner line
        that only one of both films has (a hole changed its state)."""
        if self._kept is not None and self._kept[1] is not None:
            return self._kept[1]
        held = solver.corner_helium()
        if self.corners is None:
            return np.zeros(held.fillet.area.shape)
        lines, area = self.corners
        if held.lines is lines:
            return held.fillet.area - area
        from scipy.spatial import cKDTree
        distance, place = cKDTree(lines.middles).query(held.lines.middles)
        common = distance <= 1e-6 * held.lines.lengths
        return np.where(common[:, None], held.fillet.area - area[place], 0.0)

    def switched(self, solver) -> int:
        """Number of holes in another state than without light."""
        return 0 if self.full is None else int((self.full != solver.holes.full).sum())


def apply_optical_loads(solver, physics_by_name) -> list:
    """Solve the film without light, then give every OpticalDeformation of solver.optical_loads its solved light and drop
    the film solved so far -> [(level, text)]."""
    if not solver.optical_loads:
        return []
    if solver.light_heating is not None:
        solver.light_heating.forget_rest(solver)
    for load in solver.optical_loads:
        load.reset()
    solver.invalidate()
    dark = DarkFilm(solver)
    messages = []
    for load in solver.optical_loads:
        if load.optical_physics not in physics_by_name:
            raise ValueError(f"{load.label}: the model has no optical physics '{load.optical_physics}'")
        messages += load.bind(physics_by_name[load.optical_physics], solver, dark)
    solver.invalidate()
    change = dark.change(solver)
    for load in solver.optical_loads:
        messages += load.face_messages(solver, change) + load.corner_messages(solver)
    held = solver.corner_helium()
    if held is not None:                       # V / D: the arc without light over the one with it
        grown = float((-held.pushed * held.fillet.radius).max()) * solver.helium.density / solver.helium.surface_tension
        if grown > THIN_FILM_ERROR:
            messages.append(('warning', f'the light makes the round helium in inner corners grow by {grown:.0%} in '
                                        'radius, but its pull is taken where the surface was without light: the change '
                                        'of the corners at rest is right to about that part'))
    if dark.switched(solver):
        messages.append(('warning', f'the light changes the state of {dark.switched(solver)} hole(s), full or open: the light '
                                    'itself was solved without that change'))
    messages.append(('info', f'the light changes the film at rest by {float(change.min()):+.3g} to '
                             f'{float(change.max()):+.3g} m'))
    return messages


# ---- where a wave stores and loses its energy ----
def film_mode_weights(solver, number, weighting) -> tuple:
    """(points (n, d) [m], weights (n,)) of resonance `number`: the peak energy per quadrature point [J] of a unit wave.
    strain: 1/2 (rho f |eta|^2 + sigma |grad eta|^2), the energy of the surface; kinetic: 1/2 rho_s d |grad phi|^2;
    dissipation: the kinetic one, since the friction of the film model acts on the flow (linear damping loses rate x
    kinetic energy everywhere). Points lie just inside the solid, whose temperature the film takes. Helium in filled volumes
    takes that of the nearest coated wall: its energy and that of its free surface count at the nearest film point, as
    does the energy of the helium in inner corners."""
    if solver.wall_motion is not None:
        raise ValueError(f"{solver.label}: a bath temperature from a heat physics knows where the film loses energy, not the solid "
                         f"'{solver.solid_name}' that vibrates with it: give the mechanical_bath a bath_temperature")
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {', '.join(WEIGHTINGS)}, got {weighting!r}")
    mode = solved_mode(solver, number)
    space, film = solver.space, solver.film
    if weighting == 'strain':
        gradient = (np.abs(space.gradients_at_quadrature(mode.eta)) ** 2).sum(axis=-1)
        density = 0.5 * (film.density * solver.law.restoring(film.thickness)
                         * np.abs(space.values_at_quadrature(mode.eta)) ** 2 + film.surface_tension * gradient)
        edges = solver.edges_at_rest()
    else:
        gradient = (np.abs(space.gradients_at_quadrature(mode.phi_amplitude)) ** 2).sum(axis=-1)
        density = 0.5 * film.superfluid_density * film.thickness * gradient
    points = np.array(space.points, dtype=np.float64)
    if space.normals.shape == points.shape and points.shape[-1] > 1:      # a surface in the model, not its plane
        points -= _INSET * np.asarray(solver.element_sizes)[:, None, None] * space.normals
    weights = space.weights * density
    if weighting == 'strain' and edges is not None:
        weights = weights + edges.energy_at_points(mode.eta)
    held = solver.corner_helium()
    if held is not None:
        rho = solver.helium.density
        parts = held.energy_densities(mode.extra['corner'], mode.phi_amplitude, rho, rho * solver.bulk_fraction,
                                      solver.azimuthal_order)
        moved = (held.lines.weights * parts[0 if weighting == 'strain' else 1]).sum(axis=1)
        weights = weights + np.bincount(held.lines.nearest_points(space), moved, weights.size).reshape(weights.shape)
    if solver.filled is not None:
        return _on_walls(solver, mode, points, weights, weighting != 'strain')
    points = points.reshape(-1, points.shape[-1])
    if points.shape[1] == 1:                                              # a line
        points = np.column_stack([points[:, 0], np.zeros(len(points))])
    return points, weights.reshape(-1)


def _on_walls(solver, mode, points, weights, flowing) -> tuple:
    """film_mode_weights with filled volumes: (m, q) weights of free surfaces, and with `flowing` the kinetic energy inside the
    volumes, moved to the nearest points (m, q, d) of the film."""
    from scipy.spatial import cKDTree
    space, free, bulk = solver.space, solver.space.free_surface, solver.filled.bulk
    kept, result = points[~free].reshape(-1, points.shape[-1]), weights[~free].reshape(-1).copy()
    places, moved = [space.points[free].reshape(-1, points.shape[-1])], [weights[free].reshape(-1)]
    if flowing:
        squares = bulk.element_flow(bulk.dof_values(space, mode.phi_amplitude, mode.extra['bulk']))[2]
        corners = bulk.mesh.tets if bulk.solid else bulk.mesh.triangles
        places.append(bulk.mesh.points[corners[bulk.elements]].mean(axis=1))
        moved.append(0.5 * solver.helium.density * solver.bulk_fraction * squares * bulk.element_volumes)
    nearest = cKDTree(kept).query(np.concatenate(places))[1]
    np.add.at(result, nearest, np.concatenate(moved))
    return kept, result


def solved_mode(solver, number):
    """modes.FilmMode of resonance `number` (1-based); ValueError before an eigen solve."""
    solve = solver.eigen_solve
    if solve is None or not 1 <= int(number) <= len(solve.resonances):
        raise ValueError(f'{solver.label}: no resonance {number} (solve the film modes first)')
    return solve.resonances[int(number) - 1].mode
