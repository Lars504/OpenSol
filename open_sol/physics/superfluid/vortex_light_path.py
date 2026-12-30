"""Shift of a light resonance by the dents of vortices that move over a film at rest: one fixed field per light and two
flows per place, no solve of the film. Host numpy."""
# A pressure P on the film at rest changes its thickness to first order by the solution of F dh = -load(P), F the
# restoring forces (law, surface tension, edges) of the film without flow, with the held helium. A light with
# d omega = w . dh sees
#   d omega = w . dh = -int y P dA,   F y = w (- its mean, where helium is held),
# and P = w_m v0^2 / 2 of a flow of energy E, w_m = d(rho_s h) / dh, is dE / dh at the same vortices, so that
#   d omega = -dE/de of the energy at the thickness d + e y,
# with the core of E (hollow, a0), whatever the mesh shows of the dent. y is solved once per light, E twice per place.
#
# Deep dents. The film law makes a dent less deep than that. For the light it is as if the core were a > a0
# (vortex_dent.core_growth, by the film at the place of the vortex), which takes
#   (w_m kappa^2 n^2 / (4 pi)) ln(a / a0) y(place)
# off. One quantum, light much wider than the healing length: solved radially 7.339 MHz in proportion, 7.146 MHz in full on
# 10 nm of helium; four quanta 117 and 69 MHz.
#
# Left out: what the motion u of a vortex adds to the pressure beside it, -rho u . v0 (light_in_time.FlowShift has it for
# runs in time), smaller by u / v0, and that a film takes a while to follow (some oscillations of its waves).
#
# On an outline the film parts whose vortices rest (rings of spread vortices, currents alone) add a constant, by the
# pressure that the film at rest has there.
import math

import numpy as np

from .laws import CIRCULATION_QUANTUM
from .vortex_dent import core_growth

SERIES = 'light_shift_'        # + the name of the optomechanical_coupling
STEP = 1e-2                    # largest relative change of the thickness from which dE/de is taken
SAME_ENERGY = 0.02             # between the energy of a record and that of the same places here
NOTICED = 0.1                  # the start against the solved film, relative: above, the note is a warning
_TWO_PI = 2.0 * math.pi


def light_pull(solver, optical, coupling) -> np.ndarray:
    """(n_dofs,) load w [rad/s / m] of the shift of the light of an optomechanical_coupling by the thickness."""
    from .optics import pull_density
    from .optomechanics import film_samples
    samples = film_samples(solver, optical, coupling.optical_mode, coupling.eps_helium, coupling.eps_ambient,
                           coupling.optical_normalisation)
    weights = samples.weights * np.real(pull_density(samples))
    return solver.static_space.sampling_matrix(samples.facets, samples.reference).T @ weights.ravel()


def thickness_response(space, restoring, pull, held) -> np.ndarray:
    """(n_dofs,) y of the header for a restoring matrix. held: the helium that stays, 'parts' (each film part its own),
    'all' (one amount) or 'none' (a reservoir)."""
    import scipy.sparse
    from ...solvers.sparse_direct import SparseDirectSolver
    areas = np.asarray(space.mass() @ np.ones(space.n_dofs))
    parts = [space.component_of_dof == part for part in range(space.n_components)]
    rows = [areas * part for part in parts if not (part & space.held).any()] if held == 'parts' else (
        [areas] if held == 'all' else [])
    free, matrix = np.concatenate([~space.held, np.ones(len(rows), dtype=bool)]), restoring.tocsr()
    if rows:
        kept = scipy.sparse.csr_matrix(np.array(rows))
        matrix = scipy.sparse.bmat([[matrix, kept.T], [kept, None]], format='csr')
    found = np.zeros(len(free))
    found[free] = SparseDirectSolver(backend='cpu').factorize_host(matrix[free][:, free], real=True).solve_host(
        np.concatenate([pull, np.zeros(len(rows))])[free])
    return found[:space.n_dofs]


def rest_response(solver, pull) -> np.ndarray:
    """y of the film at rest without flow, with the helium it was solved with."""
    space, density, edges = solver.static_space, solver.helium.density, solver.vortices._rest_edges
    volume = solver._held_amount(solver.static_potential(space)).get('volume')
    force = solver.law.restoring(space.values_at_quadrature(solver.vortices._rest_thickness))
    terms = [(1.0, space.mass(density * force)), (1.0, space.stiffness(solver.helium.surface_tension))]
    if edges is not None:
        terms.append((1.0, edges.matrix()))
    return thickness_response(space, space.combine(*terms), pull,
                              'none' if volume is None else 'all' if np.ndim(volume) == 0 else 'parts')


def _nodal_force(solver) -> np.ndarray:
    """(n_dofs,) f(h) of the film at rest without flow; the law is given per element: the mean of those around."""
    space = solver.static_space
    dofs, count, areas = space.element_dofs, space.element_dofs.shape[1], space.element_areas
    values = space.element_average(solver.law.restoring(space.values_at_quadrature(
        solver.vortices._rest_thickness))) * areas
    return (np.bincount(dofs.ravel(), np.repeat(values, count), space.n_dofs)
            / np.bincount(dofs.ravel(), np.repeat(areas, count), space.n_dofs))


def _deep_dents(solver, response, history) -> np.ndarray:
    """(t,) [rad/s] what the cores of the header "Deep dents" take off."""
    from .vortex_light import film_mass, local_helium
    from .vortices import mobile_fractions
    helium, vortices, sources = solver.helium, solver.vortices, list(sources_along(history))
    record = np.repeat(np.arange(len(sources)), [len(quanta) for _, quanta in sources])
    if not len(record):
        return np.zeros(len(sources))
    places, quanta = (np.concatenate([own[side] for own in sources]) for side in (0, 1))
    thickness, mass, force, answer = (vortices.read_at(field, places) for field in (
        vortices._rest_thickness, film_mass(solver, vortices._rest_thickness), _nodal_force(solver), response))
    mobile, core = mass / (helium.density * thickness), vortices.motion.core_radius
    growth = core_growth(core, quanta, thickness, np.sqrt(mobile * thickness * np.maximum(force, 0.0)), mobile,
                         helium.density, helium.surface_tension)
    slope = helium.density * mobile_fractions(local_helium(solver), vortices._rest_thickness)[0]
    return np.bincount(record, vortices.read_at(slope, places) * CIRCULATION_QUANTUM ** 2 * quanta.astype(np.float64) ** 2
                       / (4.0 * math.pi) * growth * answer, len(sources))


def shift_along(solver, pull, history) -> np.ndarray:
    """(t,) [Hz] shift by the vortices and currents of a history over the film at rest, against the film without any."""
    from .vortex_light import film_mass
    vortices, response = solver.vortices, rest_response(solver, pull)
    if not response.any():
        return np.zeros(len(history.times))
    thickness = vortices._rest_thickness
    size, core = STEP * float(1.0 / np.abs(response / thickness).max()), vortices.motion.core_radius
    more, less = (vortices.flow_energies(history, film_mass(solver, thickness + side * size * response), core)
                  for side in (1.0, -1.0))
    known = np.asarray(history.energies)
    apart = float(np.abs(0.5 * (more + less) - known).max())
    if apart > SAME_ENERGY * float(np.abs(known).max()):
        raise RuntimeError(f'{solver.label}: the flow for the shift of the light along the path has another energy than '
                           f'the path itself, by up to {apart:.3g} J of {float(np.abs(known).max()):.3g} J: refine the '
                           'mesh around the way of the vortices')
    return ((less - more) / (2.0 * size) + _deep_dents(solver, response, history)
            + vortices.resting_shift(response)) / _TWO_PI


class LightPath:
    """The series of one vortex_motion feature, kept until the path or a light is new."""

    def __init__(self):
        self._known = self._found = None

    def series(self, solver, physics, history) -> tuple:
        """({name: (t,) [Hz]}, notes, warnings) for every optomechanical_coupling of the film whose light is known;
        physics: {name: solver}."""
        couplings = solver.optomechanical_couplings
        if not couplings:
            return {}, [], []
        lights = [coupling.typed_light or physics[coupling.optical_physics] for coupling in couplings]
        known = [history, solver._profile, *(getattr(light, 'eigen_solve', None) or light for light in lights)]
        if self._known is None or len(known) != len(self._known) or any(
                old is not new for old, new in zip(self._known, known)):
            self._known, self._found = known, self._make(solver, couplings, lights, history)
        return self._found

    @staticmethod
    def _make(solver, couplings, lights, history) -> tuple:
        series, notes, warnings = {}, [], []
        if solver.corner_helium() is not None or solver.filled is not None:
            return series, [f'no {SERIES}<coupling>: the light on helium in corners or filled volumes along a path is '
                            'not known'], warnings
        bent = solver.profile.thickness - solver.vortices._rest_thickness
        shifts = {}
        for coupling, light in zip(couplings, lights):
            name = f'{SERIES}{coupling.name}'
            if coupling.typed_light is None and light.eigen_solve is None:
                notes.append(f"{name} is left out: the resonances of '{coupling.optical_physics}' are not solved in this "
                             'study')
                continue
            pull = light_pull(solver, light, coupling)
            key = pull.tobytes()                               # several couplings may read one light
            if key not in shifts:
                shifts[key] = shift_along(solver, pull, history)
            series[name] = shifts[key]
            start, solved = float(shifts[key][0]), float(pull @ bent) / _TWO_PI
            far = abs(start - solved) > NOTICED * max(abs(start), abs(solved), 1e-3 * float(np.abs(shifts[key]).max()))
            (warnings if far else notes).append(
                f'{name} is {start:.5g} Hz at the start; the film that was solved with the dents of the vortices gives '
                f'{solved:.5g} Hz there (that part of film_optical_shift)'
                + ('. So far apart the dents are not shallow, or the mesh is too coarse for the light' if far else ''))
        return series, notes, warnings


def sources_along(history):
    """(places (n, ..), quanta (n,)) of the vortices there, per record of a history of any film type."""
    from .vortex_motion import quanta_at
    places = getattr(history, 'positions', None)
    for time, there in zip(history.times, history.places if places is None else places):
        quanta = quanta_at(history, time)
        rows = np.flatnonzero(np.isfinite(there[:, 0]) & (quanta != 0))
        yield there[rows], quanta[rows]
