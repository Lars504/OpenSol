"""Self-tests of the rotating sliding interface of magnetic_fields_transient_3d (sliding3d, add_sliding_interface):
a structured polar slab (fem.prism_layers.polar_prism_mesh, one z layer, insulation on z_lo / z_hi so A = A_z z: a
2D field) inside an ideal-iron cylinder (the bare outer faces: n x H = 0), the rotor the elements inside the sliding
radius, linear elements (some cases quadratic) with backward Euler (no conductor: every step is the static field of its
rotor position).
- A uniformly magnetised PM rotor (remanence along x, mu_r 1): A_z = (B_r a^2 / 2)(r / R^2 + 1 / r) sin(phi - theta)
  outside the magnet; the stator field at step m is the first step's turned by (m - 1) pitches (the mesh is invariant:
  round-off), the rotor's (rotor axes) is unchanged, the stator field matches the closed form, the energy stays, the
  trapezoid tie work vanishes and the balance closes.
- The half model (180 deg antiperiodic about the axis) reproduces the full model's stator field and energy (the wrap and
  its signs).
- Rotor magnet plus a stator magnet ring [R1, R2] along x: the uniform B_s = B_rs (R2^2 - R1^2) / (2 R^2) in the bore
  turns the rotor by T = -pi a^2 L (B_rr / mu0) B_s sin theta: the Maxwell-stress torque and the tie work against it.
- Quadratic elements on a coarser slab (16 cells): the same rotor and ring after two steps against one solve of the
  un-split mesh (no sliding interface) with the magnetisation turned by the rotor angle: the stator B and the rotor B
  turned to the lab agree to round-off only if every edge and face dof tie is right (across the angular numbering's
  wrap the turn reverses edges and permutes face nodes); torque, tie work and balance as above. Its 180 deg
  antiperiodic half model, the nodes numbered at random (every face permutation, on the cut too), gives the same B,
  energy and torque.
- The quadratic half model's composed ties alone (sector cut + rotor position, no solve): the dofs of an antiperiodic
  linear A, turned into the rotor frame on the rotor, satisfy them at positions before, across and beyond the cut.
- The same rotor and ring with motion 'dynamic' (a pendulum J theta'' = -A sin theta from 45 deg at rest): the field's
  mesh position within half a pitch of the integrated angle, each step's speed change against the closed-form torque
  near the integrated angle, the swing towards 0 and the field balance.
- Machine outputs (machine_outputs.MachineOutputs as a step recorder): the PM rotor at prescribed speed in a 5-layer
  slab with three racetrack coils (path 'computed', cut terminals) 120 deg apart on the stator over one electrical
  period: k_e against the flux linkage of the closed-form field int T . B dV, psi_d against k_e, and with q-axis
  currents (phased from that closed form) torque_dq against (3/2) k_e I and the Maxwell-stress mean torque (less the
  open-circuit mean) against torque_dq.
- End stops and return spring of a dynamic rotor (coarse half model, linear elements). Without a magnet (zero field,
  zero torque): the free oscillation about the spring's centre and one rebound from a stop between two mesh positions
  in closed form, a restored state, the reported scalars. With the magnets: the rotor pulled onto a stop off the mesh
  positions, held there against the spring by the torque of the whole machine.
- External circuit: the coil of the machine case fed by a voltage source of a netlist against the same coil with its
  own voltage drive (both a Schur complement on the step operator, one through the circuit's port columns and cached
  responses, one through the solver's), with a salient rotor, so a port response kept from another position shows; three
  positions, the first one twice. A source corner between two positions: refused, overridden moved to the step end.
- External circuit beside a dynamic rotor: the same pair of coils, the winding resistance of the circuit's half as large
  and the other half a resistor of the netlist, so currents, torques and angles are equal by construction. A constant
  driving load of one pitch of speed gain per step, which the first trial position (at the committed speed) does not
  hold, makes the loop reject a coupled solve in the steps; the run from a restored state ends alike.
- Coupling 'interpolated' alone (no solve): on an irregular, skewed surface at positions off every node the rows C take
  dz and dphi to themselves, the interpolant of z dphi to the same flux through every face and random gradients to
  curl-free values; on the polar surface at a mesh position C is the matching tie; P^T K P of its reduction against
  the sparse triple product.
- Coupling 'interpolated' solved: the PM rotor in the stator ring on a slab whose nodes are shifted at random along
  their rings, quarter pitches per step: torque against the closed form and against the tie work of the balance; at a
  mesh position of the polar slab the field of the matching coupling; off it the antiperiodic half model against the
  full one.
- Coupling 'interpolated' on quadratic elements, no solve: on an irregular surface with randomly numbered nodes the
  rows C take the dofs of dz, dphi, z dz and z dphi to themselves, random P2 gradients to curl-free values, any trace to
  one of the same height moment of its flux, any Whitney trace to the edge integrals of the linear rows; at a mesh
  position C is the matching tie (every face permutation); the antiperiodic half model's reduction keeps the ties of
  the sector cut (their two-term rows too) and P^T K P by sparse products is the pairwise scatter's.
- The same solved once: the PM rotor in the stator ring off the mesh positions, torque against the closed form and
  against the tie work.
- drive_off_side alone (a drive field moved off the rotor: zero there, every face circulation kept; refused when not
  curl-free there) and the refusals (not step-locked, a surface not meshed with the given segments, a conductor at the
  surface).
Scripted CPU cases (specs() empty); registered by definition_transient3d."""
import math

import numpy as np

from ...core.constants import MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import FeatureSpec

_MM = 1e-3
_RADII = tuple(value * _MM for value in (0.0, 5.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 25.0))
_MAGNET, _SLIDING, _OUTER = 10.0 * _MM, 14.0 * _MM, 25.0 * _MM   # rotor magnet, sliding surface, iron cylinder
_RING = (18.0 * _MM, 22.0 * _MM)        # stator magnet ring (case C)
_HEIGHT = 10.0 * _MM
_SEGMENTS = 32                          # angular cells = sliding segments (pitch 11.25 deg)
_STEP = 1e-3                            # s
_SPEED = 60.0 / (_SEGMENTS * _STEP)     # rpm: one segment per step
_REMANENCE, _RING_REMANENCE = 1.0, 0.8  # T
_STEPS = 4
_ROUND_OFF = 1e-8                       # invariance / half vs full: one discrete problem, direct solves
_FIELD_AMPLITUDE = 0.05                 # projection of the stator B on the closed form (linear elements, 32 cells)
_FIELD_RESIDUAL = 0.25                  # relative L2 misfit of the stator B (B constant per element)
_TORQUE_TOLERANCE = 0.1                 # x the torque amplitude: the face stress of constant-B elements
_QUADRATIC_TORQUE_TOLERANCE = 0.15      # _QUADRATIC_RADII: 0.115; twice the radii 0.047, segments too 0.025
_WORK_TOLERANCE = 0.1                   # tie work against the closed-form integral of the torque
_BALANCE_TOLERANCE = 1e-7               # |energy_balance_error| / energy
_STATIC_WORK = 1e-6                     # |mechanical_energy| / energy of the lone rotor (gauge energy share)
# quadratic elements: 16 cells, 45 deg + two segments = 90 deg (a float32 remanence turned exactly)
_QUADRATIC_RADII = tuple(value * _MM for value in (0.0, 10.0, 14.0, 18.0, 22.0, 25.0))
_QUADRATIC_SEGMENTS = 16
_UNSPLIT_TOLERANCE = 1e-7               # re-tied against un-split B: one discrete problem, two direct solves
_TIE_POSITIONS = (1, 5, 7, 8, 13)       # of 2 x 8: wrapped faces from 1 on, 8 = one whole sector (sign -1)
_TIE_TOLERANCE = 1e-12                  # x the largest dof: exactly represented fields, rotated coordinates
_INERTIA = 3e-6                         # kg m^2: the pendulum swings ~3 pitches in _STEPS steps from 45 deg
# end stops and return spring on the 16 segments of the quadratic half model (pitch 22.5 deg), linear elements
_TR_INERTIA, _TR_TURN = 1e-5, 0.7       # kg m^2, rad of the free oscillation per step
_TR_START, _TR_CENTRE = 45.0, 11.25     # deg: start at rest, the spring's equilibrium angle
_TR_STOPS = (-5.625, 60.0)              # deg: the lower one half an amplitude below the centre: hit at 2 pi / 3 rad
_TR_RESTITUTION, _TR_STEPS = 0.6, 8     # one impact, the next one 9.7 steps after the start
_TR_REACHED = (0, 3)                    # mesh positions beside the stops
_TR_TOLERANCE = 1e-2                    # of the amplitude and of the impact loss: 4e-4 x the 5.6 rad turned
_TR_ENERGY = 1e-3                       # of the oscillator's energy: 7.4e-7 per 0.1 rad flight, 4e-5
_TR_LIGHT, _TR_BIAS = 2e-8, -0.03       # kg m^2, N m: the magnet torque (~ -0.1 N m) reaches the stop in one step
_TR_HOLD = 30.0                         # deg: a third of a pitch above mesh position 1
_TR_EXACT = 1e-8                        # constant torque: exact motion
# machine outputs: 24 cells (three coils 8 cells = 120 deg apart, sides 6 cells = 90 deg apart), three segments per step
_MACHINE_SEGMENTS = 24
_MACHINE_RADII = tuple(value * _MM for value in (0.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 25.0))   # no stator ring
_MACHINE_Z = tuple(value * _MM for value in (0.0, 3.0, 6.0, 14.0, 17.0, 20.0))   # air, end arcs, sides, end arcs, air
_MACHINE_STEPS = 8                      # one electrical period (p = 1): one factor per step (a new position)
_MACHINE_SPEED = 60.0 * 3 / (_MACHINE_SEGMENTS * _STEP)   # rpm
_COIL_RING = (16.0 * _MM, 18.0 * _MM)   # winding annulus (element centroids)
_COIL_STARTS = (0, 8, 16)               # first angular cell of each coil (phases a, b, c)
_COIL_SPAN = 6                          # cells from the +z side to the -z side
_TURNS, _CURRENT = 100, 10.0            # turns, phase current amplitude [A] of the loaded run
_KE_TOLERANCE = 0.1                     # k_e against the closed-form flux linkage (24 cells, constant-B elements)
_DQ_TOLERANCE = 0.02                    # psi_d against k_e, torque_dq against (3/2) k_e I: one balanced winding
_MACHINE_TORQUE_TOLERANCE = 0.15        # the window-mean Maxwell torque against torque_dq
# external circuit: a third of a turn per step (positions 8, 16, 0, 8 of 24), mu_r along the magnet axis
_CIRCUIT_SPEED = 60.0 * 8 / (_MACHINE_SEGMENTS * _STEP)   # rpm
_CIRCUIT_MU, _CIRCUIT_SIGMA = 4.0, 5.8e7                  # rotor saliency; S/m of the winding (its R_dc)
_CIRCUIT_VOLTAGE, _CIRCUIT_FREQUENCY, _CIRCUIT_PHASE = 5.0, 125.0, 30.0   # V, Hz, deg
_CIRCUIT_TOLERANCE = 1e-6                                 # one linear system closed twice, direct solves
# beside a dynamic rotor: k_e I ~ 0.01 N m turns this inertia by ~0.1 pitches in a step, the load by one
_CIRCUIT_INERTIA, _CIRCUIT_STEPS = 4e-7, 3                # kg m^2; mesh positions 1, 3, 6 without the coil's torque
_CIRCUIT_LOAD = 2.0 * math.pi / _MACHINE_SEGMENTS * _CIRCUIT_INERTIA / _STEP ** 2   # N m

# coupling 'interpolated'
_FREE_SEGMENTS = 4 * _SEGMENTS                            # rotor positions per turn: three of four off the polar mesh
_FREE_SPEED = 60.0 / (_FREE_SEGMENTS * _STEP)             # rpm: one position per step
_NODE_SHIFT = 0.2                                         # x the pitch of the polar cells, at random, either way
_TIE_SEGMENTS, _TIE_CHECKED = 97, (1, 50, 96)             # a prime number of positions: no node meets a node
_TRACE_TOLERANCE = 1e-8                                   # exact integrals; clipping slack 1e-12, dropped weights 1e-10
_WORK_RATE_TOLERANCE = 0.05                               # x amplitude: torque kinks where nodes cross edges
_TIE_HALF_SEGMENTS, _TIE_HALF_CHECKED = 98, (10, 60)      # of 2 x 49: part of the surface wrapped; beyond one sector
_HALF_TORQUE_TOLERANCE = 1e-6                             # one discrete problem; the angle derivative's difference


def _mesh(half=False):
    from ...fem.prism_layers import polar_prism_mesh
    return polar_prism_mesh(_RADII, _SEGMENTS, (0.0, _HEIGHT), cells=_SEGMENTS // 2 if half else None)


def _polar(points):
    return np.hypot(points[:, 0], points[:, 1]), np.arctan2(points[:, 1], points[:, 0])


def _properties(mesh, ring):
    radius, _ = _polar(mesh.centroids())
    magnet = radius < _MAGNET
    count = mesh.n_elements
    properties = {name: np.ones(count, dtype=np.float32) for name in ('mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz')}
    remanence_x = np.where(magnet, _REMANENCE, 0.0)
    if ring:
        remanence_x = np.where((radius > _RING[0]) & (radius < _RING[1]), _RING_REMANENCE, remanence_x)
    properties['remanence_x'] = remanence_x.astype(np.float32)
    return properties


def _assign(domain, properties):
    materials = domain.materials
    materials.add_properties(dict.fromkeys(properties, 0.0))
    for name, values in properties.items():
        materials.assign(name, None, values)


def _diagonal(mesh) -> float:
    window = np.asarray(mesh.window, dtype=np.float64)
    return float(np.linalg.norm(window[3:] - window[:3]))


def _physics(mesh, properties, half=False, segments=_SEGMENTS, speed=_SPEED, initial_angle=0.0, gauge_window=None,
             discretization='linear', sliding=True, **motion):
    """An unfinalised MagneticTransientFEMPhysics3D with the rotor (centroids inside the sliding radius; sliding
    False: none, the plain mesh; motion: further add_sliding_interface keywords).
    gauge_window: a mesh whose window diagonal L sets the gauge mass (alpha ~ gauge / L^2; default this mesh's), so
    the half model's B matches the full one's to round-off."""
    from ...fem.domain3d import TetrahedronDomain
    from .periodic import periodic_condition
    from .solver_transient_fem3d import DEFAULT_GAUGE, MagneticTransientFEMPhysics3D
    domain = TetrahedronDomain(mesh, backend='cpu')
    gauge = DEFAULT_GAUGE * (1.0 if gauge_window is None else (_diagonal(mesh) / _diagonal(gauge_window)) ** 2)
    physics = MagneticTransientFEMPhysics3D(domain, _STEP, discretization=discretization,
                                            time_scheme='backward_euler', gauge_regularization=gauge)
    _assign(domain, properties)
    if half:
        physics.add_periodic_condition(periodic_condition(
            'half', ['y_lo'], {'source_face': 'y_lo', 'periodicity': 'antiperiodic', 'transform': 'rotation',
                               'sector_angle': 180.0, 'axis': 'z', 'centre_x': 0.0, 'centre_y': 0.0, 'centre_z': 0.0},
            mesh.window))
    if sliding:
        rotor = _polar(mesh.centroids())[0] < _SLIDING
        physics.add_sliding_interface('rotor', rotor, 'z', (0.0, 0.0, 0.0), segments, speed, initial_angle,
                                      **motion)
    return physics


def _run(physics, steps=_STEPS):
    """[(element B (n, 3), scalars)] after each step."""
    physics.finalize()
    records = []
    for index in range(steps):
        physics.step(index * _STEP, _STEP)
        flux = np.stack([physics._element_values[f'B_{axis}'] for axis in 'xyz'], axis=1)
        records.append((flux.copy(), physics.scalars()))
    return records


def _turned(vectors, angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.column_stack([cosine * vectors[:, 0] - sine * vectors[:, 1], sine * vectors[:, 0]
                            + cosine * vectors[:, 1], vectors[:, 2]])


def _match(source, target):
    """Index into target of each source point (nearest)."""
    from scipy.spatial import cKDTree
    distance, nearest = cKDTree(target).query(source)
    if distance.max() > 1e-9:
        raise RuntimeError(f'sliding self-test: an element centroid has no image ({distance.max():.3g} m)')
    return nearest


def _pm_field(points, theta):
    """Closed-form B (n, 3) of the rotor magnet at angle theta outside it (ideal iron at the outer radius)."""
    radius, phi = _polar(points)
    scale = 0.5 * _REMANENCE * _MAGNET ** 2
    radial = scale * (1.0 / _OUTER ** 2 + 1.0 / radius ** 2) * np.cos(phi - theta)
    tangential = scale * (1.0 / radius ** 2 - 1.0 / _OUTER ** 2) * np.sin(phi - theta)
    return np.column_stack([radial * np.cos(phi) - tangential * np.sin(phi),
                            radial * np.sin(phi) + tangential * np.cos(phi), np.zeros(radius.size)])


def _check_rotor(_):
    """Case A (full) and B (half model)."""
    pitch = 2.0 * math.pi / _SEGMENTS
    mesh = _mesh()
    centroids = mesh.centroids()
    radius = _polar(centroids)[0]
    stator, rotor = np.flatnonzero(radius > _SLIDING), np.flatnonzero(radius < _SLIDING)
    records = _run(_physics(mesh, _properties(mesh, ring=False)))
    checks = SubChecks()
    first = records[0][0]
    invariance, frame = 0.0, 0.0
    scale = float(np.abs(first).max())
    for step, (flux, _) in enumerate(records[1:], start=1):
        image = _match(_turned(centroids[stator], step * pitch), centroids)
        invariance = max(invariance, float(np.abs(flux[image] - _turned(first[stator], step * pitch)).max()) / scale)
        frame = max(frame, float(np.abs(flux[rotor] - first[rotor]).max()) / scale)
    checks.add_error('stator_field_turns', invariance, _ROUND_OFF)
    checks.add_error('rotor_frame_field_stays', frame, _ROUND_OFF)
    flux, scalars = records[-1]
    theta = _STEPS * pitch
    exact = _pm_field(centroids[stator], theta)
    weights = mesh.volumes(stator)[:, None]
    amplitude = float(np.sum(weights * flux[stator] * exact) / np.sum(weights * exact * exact))
    residual = math.sqrt(float(np.sum(weights * (flux[stator] - exact) ** 2) / np.sum(weights * exact ** 2)))
    checks.add_error('stator_field_amplitude', abs(amplitude - 1.0), _FIELD_AMPLITUDE, amplitude=amplitude)
    checks.add_error('stator_field_residual', residual, _FIELD_RESIDUAL)
    energy = scalars['energy']
    checks.add_relative('energy_stays', energy, records[0][1]['energy'], _ROUND_OFF)
    checks.add_error('static_tie_work', abs(scalars['mechanical_energy']) / energy, _STATIC_WORK)
    checks.add_error('balance', abs(scalars['energy_balance_error']) / energy, _BALANCE_TOLERANCE)
    checks.add_relative('angle', scalars['rotor_angle'], math.degrees(theta), 1e-12)
    # B: the half model (180 deg antiperiodic) against the full one
    half_mesh = _mesh(half=True)
    half_records = _run(_physics(half_mesh, _properties(half_mesh, ring=False), half=True, gauge_window=mesh))
    half_centroids = half_mesh.centroids()
    half_stator = np.flatnonzero(_polar(half_centroids)[0] > _SLIDING)
    image = _match(half_centroids[half_stator], centroids)
    worst = max(float(np.abs(half_flux[half_stator] - full_flux[image]).max())
                for (half_flux, _), (full_flux, _) in zip(half_records, records)) / scale
    checks.add_error('half_model_field', worst, _ROUND_OFF)
    checks.add_relative('half_model_energy', half_records[-1][1]['energy'], energy, _ROUND_OFF)
    checks.add_error('half_model_balance', abs(half_records[-1][1]['energy_balance_error']) / energy,
                     _BALANCE_TOLERANCE)
    return checks.result(energy=energy, elements=[mesh.n_elements, half_mesh.n_elements])


def _check_torque(_):
    """Case C: rotor magnet in the uniform bore field of a stator magnet ring."""
    pitch = 2.0 * math.pi / _SEGMENTS
    start = 4 * pitch   # 45 deg: sin theta large over the run
    mesh = _mesh()
    records = _run(_physics(mesh, _properties(mesh, ring=True), initial_angle=math.degrees(start)), steps=3)
    bore = _RING_REMANENCE * (_RING[1] ** 2 - _RING[0] ** 2) / (2.0 * _OUTER ** 2)
    amplitude = math.pi * _MAGNET ** 2 * _HEIGHT * _REMANENCE / MU0 * bore   # T = -amplitude sin theta
    checks = SubChecks()
    worst = 0.0
    for step, (_, scalars) in enumerate(records, start=1):
        theta = start + step * pitch
        worst = max(worst, abs(scalars['rotor_torque'] + amplitude * math.sin(theta)) / amplitude)
    checks.add_error('maxwell_torque', worst, _TORQUE_TOLERANCE)
    angles = [start + step * pitch for step in (1, len(records))]
    work = records[-1][1]['mechanical_energy'] - records[0][1]['mechanical_energy']
    expected = amplitude * (math.cos(angles[1]) - math.cos(angles[0]))   # int T dtheta
    checks.add_error('tie_work', abs(work - expected) / abs(expected), _WORK_TOLERANCE, work=work, expected=expected)
    energy = records[-1][1]['energy']
    checks.add_error('balance', abs(records[-1][1]['energy_balance_error']) / abs(energy), _BALANCE_TOLERANCE)
    return checks.result(torque_amplitude=amplitude, torques=[scalars['rotor_torque'] for _, scalars in records])


def _check_quadratic(_):
    """Case C on quadratic elements: the turned rotor against the un-split mesh with the turned magnetisation."""
    from ...fem.prism_layers import polar_prism_mesh
    mesh = polar_prism_mesh(_QUADRATIC_RADII, _QUADRATIC_SEGMENTS, (0.0, _HEIGHT))
    properties = _properties(mesh, ring=True)
    pitch = 2.0 * math.pi / _QUADRATIC_SEGMENTS
    records = _run(_physics(mesh, properties, segments=_QUADRATIC_SEGMENTS, initial_angle=45.0,
                            speed=60.0 / (_QUADRATIC_SEGMENTS * _STEP), discretization='quadratic'), steps=2)
    centroids = mesh.centroids()
    radius = _polar(centroids)[0]
    magnet, rotor = radius < _MAGNET, radius < _SLIDING
    turned = dict(properties, remanence_x=np.where(magnet, 0.0, properties['remanence_x']).astype(np.float32),
                  remanence_y=np.where(magnet, _REMANENCE, 0.0).astype(np.float32))   # the rotor at 90 deg
    [(reference, _)] = _run(_physics(mesh, turned, discretization='quadratic', sliding=False), steps=1)
    angles = [0.25 * math.pi + step * pitch for step in (1, 2)]
    flux, scalars = records[-1]
    scale = float(np.abs(reference).max())
    image = _match(_turned(centroids[rotor], angles[1]), centroids)
    checks = SubChecks()
    checks.add_error('stator_field_unsplit', float(np.abs(flux[~rotor] - reference[~rotor]).max()) / scale,
                     _UNSPLIT_TOLERANCE)
    checks.add_error('rotor_field_unsplit', float(np.abs(_turned(flux[rotor], angles[1]) - reference[image]).max())
                     / scale, _UNSPLIT_TOLERANCE)
    # case C's closed form with the magnet's polygon area (the ring's and the outer cylinder's shares cancel in B_s)
    area = 0.5 * _QUADRATIC_SEGMENTS * _MAGNET ** 2 * math.sin(pitch)
    bore = _RING_REMANENCE * (_RING[1] ** 2 - _RING[0] ** 2) / (2.0 * _OUTER ** 2)
    amplitude = area * _HEIGHT * _REMANENCE / MU0 * bore   # T = -amplitude sin theta
    worst = max(abs(values['rotor_torque'] + amplitude * math.sin(theta)) / amplitude
                for (_, values), theta in zip(records, angles))
    checks.add_error('maxwell_torque', worst, _QUADRATIC_TORQUE_TOLERANCE)
    work = scalars['mechanical_energy'] - records[0][1]['mechanical_energy']
    expected = amplitude * (math.cos(angles[1]) - math.cos(angles[0]))   # int T dtheta
    checks.add_error('tie_work', abs(work - expected) / abs(expected), _WORK_TOLERANCE, work=work, expected=expected)
    checks.add_error('balance', abs(scalars['energy_balance_error']) / abs(scalars['energy']), _BALANCE_TOLERANCE)
    half_mesh = _quadratic_half_mesh()
    half_records = _run(_physics(half_mesh, _properties(half_mesh, ring=True), half=True,
                                 segments=_QUADRATIC_SEGMENTS, initial_angle=45.0, gauge_window=mesh,
                                 speed=60.0 / (_QUADRATIC_SEGMENTS * _STEP), discretization='quadratic'), steps=2)
    image = _match(half_mesh.centroids(), centroids)
    half_flux, half_scalars = half_records[-1]
    checks.add_error('half_model_field', float(np.abs(half_flux - flux[image]).max()) / scale, _UNSPLIT_TOLERANCE)
    for name in ('energy', 'rotor_torque'):
        checks.add_relative(f'half_model_{name}', half_scalars[name], scalars[name], _UNSPLIT_TOLERANCE)
    checks.add_error('half_model_tie_work', abs(half_scalars['mechanical_energy'] - scalars['mechanical_energy'])
                     / abs(scalars['energy']), _UNSPLIT_TOLERANCE)
    checks.add_error('half_model_balance', abs(half_scalars['energy_balance_error']) / abs(scalars['energy']),
                     _BALANCE_TOLERANCE)
    return checks.result(torque_amplitude=amplitude, torques=[values['rotor_torque'] for _, values in records],
                         elements=[int(mesh.n_elements), int(half_mesh.n_elements)])


def _quadratic_half_mesh():
    from ...fem.prism_layers import polar_prism_mesh
    from ...fem.selftests_periodic_constraints import renumbered_mesh
    return renumbered_mesh(polar_prism_mesh(_QUADRATIC_RADII, _QUADRATIC_SEGMENTS, (0.0, _HEIGHT),
                                            cells=_QUADRATIC_SEGMENTS // 2), 5)


def _check_sector_ties(_):
    """The composed ties of the quadratic half model at _TIE_POSITIONS against interpolated fields (no solve)."""
    from ...fem.dofs3d import nedelec_dofs_3d
    from ...fem.periodic_constraints import SymmetryMap
    from ...fem.selftests_periodic_constraints import linear_field_dofs, tie_error
    mesh = _quadratic_half_mesh()
    physics = _physics(mesh, _properties(mesh, ring=False), half=True, segments=_QUADRATIC_SEGMENTS,
                       speed=60.0 / (_QUADRATIC_SEGMENTS * _STEP), discretization='quadratic')
    physics._bind_sliding()
    sliding, unsplit = physics._sliding, nedelec_dofs_3d(mesh, 2)
    rotor_dofs = np.unique(physics.dofs.element_dofs[sliding.rotor])
    # A(-x, -y, z) = -R_180 A(x): A_x, A_y even (constant + z), A_z odd (x, y)
    constant = np.array([0.3, -1.1, 0.0])
    matrix = np.array([[0.0, 0.0, 0.8], [0.0, 0.0, -0.5], [1.2, 0.7, 0.0]]) / _OUTER

    def split_values(turn):   # A in axes turned by `turn`: R^T A(R x)
        values = linear_field_dofs(unsplit, turn.T @ constant, turn.T @ matrix @ turn)
        return np.concatenate([values, values[sliding.origins]])

    checks = SubChecks()
    stator = split_values(np.eye(3))
    checks.add('period', sliding.period == _QUADRATIC_SEGMENTS, sliding.period)
    for position in _TIE_POSITIONS:
        values = stator.copy()
        turn = SymmetryMap('rotation', angle=position * sliding.pitch, centre=(0.0, 0.0, 0.0), axis=2).matrix()
        values[rotor_dofs] = split_values(turn)[rotor_dofs]
        constraints = physics._slide_base.attached(*sliding.pairs(position, 'sliding self-test'))
        error, second = tie_error(constraints, values)
        checks.add_error(f'ties_at_{position}', error, _TIE_TOLERANCE, second_terms=second)
    return checks.result(dofs=int(physics.dofs.n_dofs))


def _irregular(mesh, columns):
    """The z-extruded polar mesh with its nodes shifted at random along their rings (columns random numbers, repeated
    over the nodes: one layer's count shifts whole columns, the node count skews the surface), the centre and the outer
    ring kept."""
    from ...fem.mesh3d import build_tetrahedron_mesh
    radius, phi = _polar(mesh.points)
    pitch = 2.0 * math.pi / np.unique(np.round(phi[np.abs(radius - _SLIDING) < 1e-9], 9)).size
    shift = np.resize(np.random.default_rng(11).uniform(-1.0, 1.0, columns), mesh.n_points) * _NODE_SHIFT * pitch
    phi = phi + np.where(radius > 0.99 * _OUTER, 0.0, shift)
    points = np.column_stack([radius * np.cos(phi), radius * np.sin(phi), mesh.points[:, 2]])
    return build_tetrahedron_mesh(points, mesh.tets, window=mesh.window)


def _check_interpolated_ties(_):
    """The rows C of coupling 'interpolated' and its reduction, no solve."""
    import scipy.sparse
    from ...fem.prism_layers import polar_prism_mesh
    regular = polar_prism_mesh(_QUADRATIC_RADII, _QUADRATIC_SEGMENTS, (0.0, 0.4 * _HEIGHT, _HEIGHT))

    def bound(mesh, segments, coupling='interpolated'):
        physics = _physics(mesh, _properties(mesh, ring=False), segments=segments,
                           speed=60.0 / (segments * _STEP), coupling=coupling)
        physics._bind_sliding()
        return physics

    mesh = _irregular(regular, regular.n_points)
    physics = bound(mesh, _TIE_SEGMENTS)
    sliding, checks = physics._sliding, SubChecks()
    trace = sliding._trace
    angles, heights = trace._edge_angles, trace._edge_heights
    turn, rise = angles[:, 1] - angles[:, 0], heights[:, 1] - heights[:, 0]
    swept = 0.5 * (heights[:, 0] + heights[:, 1]) * turn   # line integrals of z dphi
    edge_nodes = np.searchsorted(sliding._nodes, sliding._edge_nodes)
    potential = np.random.default_rng(5).standard_normal(sliding._nodes.size)
    gradient = potential[edge_nodes[:, 1]] - potential[edge_nodes[:, 0]]

    def circulation(values):
        first, across, second = values[trace._face_edges].T
        return first + second - across

    worst = {'dz': 0.0, 'dphi': 0.0, 'face_flux': 0.0, 'gradient': 0.0}
    for position in _TIE_CHECKED:
        matrix = trace.interpolation(position * sliding.pitch)
        errors = {'dz': np.abs(matrix @ rise - rise).max() / np.abs(rise).max(),
                  'dphi': np.abs(matrix @ turn - turn).max() / np.abs(turn).max(),
                  'face_flux': np.abs(circulation(matrix @ swept) - circulation(swept)).max() / np.abs(swept).max(),
                  'gradient': np.abs(circulation(matrix @ gradient)).max() / np.abs(gradient).max()}
        worst = {name: max(value, float(errors[name])) for name, value in worst.items()}
    for name, error in worst.items():
        checks.add_error(name, error, _TRACE_TOLERANCE)
    checks.add_bound('entries_per_row', matrix.nnz / sliding.edges.size, 2.0, at_least=True)   # (a real interpolation)
    # the reduction's own scatter against the sparse product, on a random symmetric matrix
    free, reduction = sliding.tie_reduction(_TIE_CHECKED[1], physics._slide_base, np.zeros(0, dtype=np.int64))
    random = scipy.sparse.random(free.size, free.size, density=4.0 / free.size, random_state=3, format='csr')
    random = (random + random.T).tocsr()
    prolongation = reduction.prolongation
    product = prolongation.T @ random @ prolongation
    checks.add_error('reduced_matrix', abs(reduction.reduce(random) - product).max() / abs(product).max(), 1e-12)
    reduced = np.random.default_rng(6).standard_normal(reduction.n_reduced)
    checks.add_error('prolong', float(np.abs(reduction.prolong(reduced) - prolongation @ reduced).max()), 1e-12)
    # at a mesh position of the polar surface: the matching tie
    matching = bound(regular, _QUADRATIC_SEGMENTS, 'matching')._sliding
    _, sources, signs, _ = matching.pairs(5, 'sliding self-test')
    count = matching.edges.size
    tie = scipy.sparse.csr_matrix((signs, (np.arange(count), np.searchsorted(matching.edges, sources))),
                                  shape=(count, count))
    free_tie = bound(regular, _QUADRATIC_SEGMENTS)._sliding._trace.interpolation(5 * matching.pitch)
    checks.add_error('matching_tie', float(abs(free_tie - tie).max()), _TRACE_TOLERANCE)
    dented = _dented(regular)
    checks.add_raises('refuses_no_cylinder', lambda: bound(dented, _TIE_SEGMENTS))
    return checks.result(edges=int(sliding.edges.size), entries=int(matrix.nnz))


def _dented(mesh):
    """The mesh with one node of the sliding surface 2 % of the radius inside it."""
    from ...fem.mesh3d import build_tetrahedron_mesh
    points = mesh.points.copy()
    node = int(np.flatnonzero(np.abs(_polar(points)[0] - _SLIDING) < 1e-9)[0])
    points[node, :2] *= 0.98
    return build_tetrahedron_mesh(points, mesh.tets, window=mesh.window)


def _check_interpolated(_):
    """Case C with coupling 'interpolated'."""
    mesh = _mesh()
    checks = SubChecks()
    start = 0.25 * math.pi
    bore = _RING_REMANENCE * (_RING[1] ** 2 - _RING[0] ** 2) / (2.0 * _OUTER ** 2)
    amplitude = math.pi * _MAGNET ** 2 * _HEIGHT * _REMANENCE / MU0 * bore   # T = -amplitude sin theta
    pitch = 2.0 * math.pi / _FREE_SEGMENTS
    free = {'segments': _FREE_SEGMENTS, 'speed': _FREE_SPEED, 'initial_angle': 45.0, 'coupling': 'interpolated'}
    irregular = _irregular(mesh, mesh.n_points // 2)
    physics = _physics(irregular, _properties(irregular, ring=True), **free)
    records = _run(physics, steps=3)
    torques = [scalars['rotor_torque'] for _, scalars in records]
    work = [scalars['mechanical_energy'] for _, scalars in records]
    checks.add_error('torque', max(abs(torque + amplitude * math.sin(start + step * pitch)) / amplitude
                                   for step, torque in enumerate(torques, start=1)), _TORQUE_TOLERANCE)
    checks.add_error('torque_is_work_rate', max(
        abs((work[step] - work[step - 1]) / pitch - 0.5 * (torques[step] + torques[step - 1])) / amplitude
        for step in (1, 2)), _WORK_RATE_TOLERANCE)
    last = records[-1][1]
    checks.add_error('balance', abs(last['energy_balance_error']) / abs(last['energy']), _BALANCE_TOLERANCE)
    stress = physics._sliding.torque_at(physics.values)   # (recorded only: the noise of the surface layers)
    # a mesh position of the polar slab: the matching coupling's field
    properties = _properties(mesh, ring=True)
    [(matching, _)] = _run(_physics(mesh, properties, initial_angle=45.0), steps=1)
    [(tied, _)] = _run(_physics(mesh, properties, initial_angle=45.0, coupling='interpolated'), steps=1)
    scale = float(np.abs(matching).max())
    checks.add_error('matching_field', float(np.abs(tied - matching).max()) / scale, _UNSPLIT_TOLERANCE)
    # off the mesh positions: the half model against the full one
    [(full_flux, full)] = _run(_physics(mesh, properties, **free), steps=1)
    half_mesh = _mesh(half=True)
    [(half_flux, half)] = _run(_physics(half_mesh, _properties(half_mesh, ring=True), half=True, gauge_window=mesh,
                                        **free), steps=1)
    image = _match(half_mesh.centroids(), mesh.centroids())
    checks.add_error('half_model_field', float(np.abs(half_flux - full_flux[image]).max()) / scale, _UNSPLIT_TOLERANCE)
    checks.add_relative('half_model_energy', half['energy'], full['energy'], _UNSPLIT_TOLERANCE)
    checks.add_relative('half_model_torque', half['rotor_torque'], full['rotor_torque'], _HALF_TORQUE_TOLERANCE)
    return checks.result(torque_amplitude=amplitude, torques=torques, stress_torque=stress)


def _bound_quadratic(mesh, segments, coupling='interpolated', half=False):
    physics = _physics(mesh, _properties(mesh, ring=False), half=half, segments=segments,
                       speed=60.0 / (segments * _STEP), discretization='quadratic', coupling=coupling)
    physics._bind_sliding()
    return physics


def _check_quadratic_interpolated_ties(_):
    """The degree-2 rows C of coupling 'interpolated' and their reduction, no solve."""
    import scipy.sparse
    from ...fem.cylinder_trace import _QUADRATIC_TRACES, CylinderTrace, InterpolatedReduction, interpolated_reduction
    from ...fem.dofs3d import nedelec_dofs_3d, nedelec_gradient_matrix
    from ...fem.prism_layers import polar_prism_mesh
    from ...fem.selftests_periodic_constraints import renumbered_mesh, tie_error
    numbered = renumbered_mesh(polar_prism_mesh(_QUADRATIC_RADII, _QUADRATIC_SEGMENTS,
                                                (0.0, 0.4 * _HEIGHT, _HEIGHT)), 5)
    mesh = _irregular(numbered, numbered.n_points)
    sliding, checks = _bound_quadratic(mesh, _TIE_SEGMENTS)._sliding, SubChecks()
    trace, random = sliding._trace, np.random.default_rng(5)
    heights = trace._edge_heights
    corner_heights = trace._corners[:, :, 1] * trace._scale[1]
    turn, rise = np.diff(trace._edge_angles, axis=1)[:, 0], np.diff(heights, axis=1)[:, 0]

    def linear_dofs(steps, edge_weights, corner_weights):
        """Dofs of sum_k l_k E_k, E_k = the node weight x a form of the edge integrals `steps`: l_k W_ij gets E_k's
        integral along (i, j), l_2 W_01 = -F_0 - F_1."""
        first, across, second = steps[trace._face_edges].T
        a, b, c = corner_weights.T
        return np.concatenate([(edge_weights * steps[:, None]).ravel(),
                               np.column_stack([a * second - c * first, -b * across - c * first]).ravel()])

    fields = {'dz': (rise, np.ones_like(heights), np.ones_like(corner_heights)),
              'dphi': (turn, np.ones_like(heights), np.ones_like(corner_heights)),
              'z_dz': (rise, heights, corner_heights), 'z_dphi': (turn, heights, corner_heights)}
    fields = {name: linear_dofs(*parts) for name, parts in fields.items()}
    unsplit = nedelec_gradient_matrix(nedelec_dofs_3d(mesh, 2))
    gradient = (unsplit @ random.standard_normal(unsplit.shape[1]))[sliding.origins]
    whitney = random.standard_normal(sliding.edges.size)
    prolongated = linear_dofs(whitney, np.ones_like(heights), np.ones_like(corner_heights))
    arbitrary = random.standard_normal(sliding.origins.size)
    # curl of l_c W_ab = dl_c ^ W_ab + 2 l_c dl_a ^ dl_b at the three corners, in units of dl_1 ^ dl_2
    wedge, one = np.array([[0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]]), np.eye(3)
    curls = np.stack([one[a] * wedge[c, b] - one[b] * wedge[c, a] + 2.0 * one[c] * wedge[a, b]
                      for c, a, b in _QUADRATIC_TRACES])   # (8, 3)
    moments = np.sign(trace._twice_faces)[:, None] * corner_heights @ ((np.ones((3, 3)) + one) / 24.0)

    def height_moment(values):   # int z curl over the cylinder
        return float((moments * (values[trace._face_dofs] @ curls)).sum())

    worst = dict.fromkeys((*fields, 'gradient', 'height_moment', 'edge_integrals'), 0.0)
    for position in _TIE_CHECKED:
        angle = position * sliding.pitch
        matrix = trace.interpolation(angle)
        errors = {name: np.abs(matrix @ values - values).max() / np.abs(values).max()
                  for name, values in fields.items()}
        errors['gradient'] = np.abs((matrix @ gradient)[trace._face_dofs] @ curls).max() / np.abs(gradient).max()
        errors['height_moment'] = abs(height_moment(matrix @ arbitrary) - height_moment(arbitrary)) / float(
            np.abs(moments).sum())
        integrals = (matrix @ prolongated)[:2 * whitney.size].reshape(-1, 2).mean(axis=1)
        errors['edge_integrals'] = np.abs(integrals - CylinderTrace.interpolation(trace, angle) @ whitney).max()
        worst = {name: max(value, float(errors[name])) for name, value in worst.items()}
    for name, error in worst.items():
        checks.add_error(name, error, _TRACE_TOLERANCE)
    # at a mesh position of the polar surface: the matching tie
    matching = _bound_quadratic(numbered, _QUADRATIC_SEGMENTS, 'matching')._sliding
    copies, sources, signs, (rows, others, further) = matching.pairs(5, 'sliding self-test')
    columns = np.searchsorted(matching.origins, np.concatenate([sources, others]))
    tie = scipy.sparse.csr_matrix((np.concatenate([signs, further]), (np.concatenate([copies, rows]) - copies[0],
                                                                     columns)), shape=(copies.size, copies.size))
    free_tie = _bound_quadratic(numbered, _QUADRATIC_SEGMENTS)._sliding._trace.interpolation(5 * matching.pitch)
    checks.add_error('matching_tie', float(abs(free_tie - tie).max()), _TRACE_TOLERANCE, two_term_rows=int(rows.size))
    # the antiperiodic half model: sector cut and rotor position together
    physics = _bound_quadratic(_quadratic_half_mesh(), _TIE_HALF_SEGMENTS, half=True)
    half, none_held = physics._sliding, np.zeros(0, dtype=np.int64)
    [(destination, source, relative)] = physics._periodic_pairs
    on_surface = np.isin(destination, half.edges) & np.isin(source, half.edges)
    destination, source = (np.searchsorted(half.edges, edges[on_surface]) for edges in (destination, source))
    relative = relative[on_surface]
    cut_error, copy_error = 0.0, 0.0
    for position in _TIE_HALF_CHECKED:
        free, reduction = half.tie_reduction(position, physics._slide_base, none_held)
        values = np.zeros(physics.dofs.n_dofs)
        values[free] = reduction.prolong(random.standard_normal(reduction.n_reduced))
        error, second = tie_error(physics._slide_base, values)
        cut_error = max(cut_error, error)
        on_edges = values[half.copies[:2 * half.edges.size]].reshape(-1, 2)
        images = np.where(relative[:, None] < 0.0, on_edges[source], on_edges[source][:, ::-1])   # (sign -1)
        copy_error = max(copy_error, float(np.abs(on_edges[destination] - relative[:, None] * images).max()))
    checks.add_error('cut_ties', cut_error, _TIE_TOLERANCE, second_terms=second)
    checks.add_error('cut_copies', copy_error, _TRACE_TOLERANCE, edges=int(source.size))
    symmetric = scipy.sparse.random(free.size, free.size, density=4.0 / free.size, random_state=3, format='csr')
    symmetric = (symmetric + symmetric.T).tocsr()
    _, scatter = interpolated_reduction(physics._slide_base, none_held, half.copies, half.origins,
                                        half._trace.interpolation(_TIE_HALF_CHECKED[-1] * half.pitch),
                                        'sliding self-test', InterpolatedReduction)
    expected = scatter.reduce(symmetric)
    checks.add_error('reduced_matrix', float(abs(reduction.reduce(symmetric) - expected).max() / abs(expected).max()),
                     1e-12)
    return checks.result(edges=int(sliding.edges.size), faces=int(sliding.faces.size), entries=int(matrix.nnz))


def _check_quadratic_interpolated(_):
    """Case C on quadratic elements with coupling 'interpolated', two quarter-cell steps from 45 deg."""
    from ...fem.prism_layers import polar_prism_mesh
    regular = polar_prism_mesh(_QUADRATIC_RADII, _QUADRATIC_SEGMENTS, (0.0, _HEIGHT))
    mesh = _irregular(regular, regular.n_points // 2)
    segments = 4 * _QUADRATIC_SEGMENTS
    pitch = 2.0 * math.pi / segments
    records = _run(_physics(mesh, _properties(mesh, ring=True), segments=segments, initial_angle=45.0,
                            speed=60.0 / (segments * _STEP), discretization='quadratic', coupling='interpolated'),
                   steps=2)
    magnet = np.flatnonzero(_polar(mesh.centroids())[0] < _MAGNET)
    bore = _RING_REMANENCE * (_RING[1] ** 2 - _RING[0] ** 2) / (2.0 * _OUTER ** 2)
    amplitude = float(mesh.volumes(magnet).sum()) * _REMANENCE / MU0 * bore   # T = -amplitude sin theta
    torques = [scalars['rotor_torque'] for _, scalars in records]
    checks = SubChecks()
    checks.add_error('torque', max(abs(torque + amplitude * math.sin(0.25 * math.pi + step * pitch)) / amplitude
                                   for step, torque in enumerate(torques, start=1)), _TORQUE_TOLERANCE)
    last = records[-1][1]
    work = last['mechanical_energy'] - records[0][1]['mechanical_energy']
    checks.add_error('torque_is_work_rate', abs(work / pitch - 0.5 * sum(torques)) / amplitude, _WORK_RATE_TOLERANCE)
    checks.add_error('balance', abs(last['energy_balance_error']) / abs(last['energy']), _BALANCE_TOLERANCE)
    return checks.result(torque_amplitude=amplitude, torques=torques, elements=int(mesh.n_elements))


def _check_drive_and_refusals(_):
    """drive_off_side on the polar mesh and the refusals of add_sliding_interface / the build."""
    from ...core.model_check import reported_elsewhere
    from .sliding3d import drive_off_side
    mesh = _mesh()
    rotor = _polar(mesh.centroids())[0] < _SLIDING
    edges = mesh.edges.astype(np.int64)
    random = np.random.default_rng(7)
    potential = random.standard_normal(mesh.n_points)
    rotor_nodes = np.zeros(mesh.n_points, dtype=bool)
    rotor_nodes[mesh.tets[rotor]] = True
    values = potential[edges[:, 1]] - potential[edges[:, 0]]   # curl-free everywhere
    off_rotor = ~(rotor_nodes[edges[:, 0]] | rotor_nodes[edges[:, 1]])
    values[off_rotor] += random.standard_normal(int(off_rotor.sum()))   # a current outside the rotor
    radius = _polar(mesh.points)[0]
    natural = np.abs(radius - _OUTER) < 1e-9   # the bare iron cylinder (z faces: insulation)
    moved = drive_off_side(mesh, values, rotor, natural, 'sliding self-test')
    n_points = np.int64(mesh.n_points)
    keys = edges[:, 0] * n_points + edges[:, 1]
    faces = np.sort(mesh.faces.astype(np.int64), axis=1)

    def circulation(edge_values):
        def edge(a, b):
            return edge_values[np.searchsorted(keys, faces[:, a] * n_points + faces[:, b])]
        return edge(0, 1) + edge(1, 2) - edge(0, 2)

    rotor_edges = np.unique(mesh.element_edges[rotor])
    checks = SubChecks()
    checks.add('zero_on_rotor', not np.any(moved[rotor_edges]), float(np.abs(moved[rotor_edges]).max()))
    checks.add_error('circulations_kept', float(np.abs(circulation(moved) - circulation(values)).max()), 1e-10)
    checks.add_error('natural_nodes_untouched', float(np.abs(moved - values)[
        natural[edges[:, 0]] & natural[edges[:, 1]]].max(initial=0.0)), 1e-12)
    looped = values.copy()
    looped[rotor_edges[0]] += 1.0   # a circulation inside the rotor: not curl-free
    checks.add_raises('refuses_rotor_current', lambda: drive_off_side(mesh, looped, rotor, natural, 'self-test'))
    properties = _properties(mesh, ring=False)
    checks.add_raises('refuses_not_step_locked', lambda: _physics(mesh, properties, speed=0.5 * _SPEED))
    sliding = _physics(mesh, properties)._sliding
    sliding.speed = 0.6 * _SPEED   # 0, 0.6, 1.2, 1.8, 2.4 segments: overridden, the nearest position
    positions = [sliding.locked(index * _STEP, 'self-test', reported_elsewhere()) for index in range(5)]
    checks.add('overridden_nearest_position', positions == [0, 1, 1, 2, 2], float(positions[-1]))
    checks.add_raises('refuses_other_segments',
                      lambda: _physics(mesh, properties, segments=12, speed=60.0 / (12 * _STEP)).finalize())
    radius = _polar(mesh.centroids())[0]
    conducting = dict(properties, sigma_dc_xx=np.where((radius > 14.0 * _MM) & (radius < 16.0 * _MM), 1e6,
                                                         0.0).astype(np.float32))
    checks.add_raises('refuses_conductor_at_surface', lambda: _physics(mesh, conducting).finalize())
    return checks.result(edges=int(mesh.n_edges))


def _check_dynamic(_):
    """Case D: the rotor magnet in the bore field of the stator ring, motion 'dynamic' from 45 deg at rest."""
    from .solver_transient_fem3d import MagneticTransientFEMPhysics3D
    from ...fem.domain3d import TetrahedronDomain
    pitch = 2.0 * math.pi / _SEGMENTS
    start = 4 * pitch
    mesh = _mesh()
    domain = TetrahedronDomain(mesh, backend='cpu')
    physics = MagneticTransientFEMPhysics3D(domain, _STEP, discretization='linear', time_scheme='backward_euler')
    _assign(domain, _properties(mesh, ring=True))
    physics.add_sliding_interface('rotor', _polar(mesh.centroids())[0] < _SLIDING, 'z', (0.0, 0.0, 0.0), _SEGMENTS,
                                  0.0, math.degrees(start), motion='dynamic', inertia=_INERTIA)
    physics.finalize()
    sliding = physics._sliding
    bore = _RING_REMANENCE * (_RING[1] ** 2 - _RING[0] ** 2) / (2.0 * _OUTER ** 2)
    amplitude = math.pi * _MAGNET ** 2 * _HEIGHT * _REMANENCE / MU0 * bore   # T = -amplitude sin theta
    kick = amplitude * _STEP / _INERTIA   # speed change per step of the full torque amplitude [rad/s]
    checks = SubChecks()
    offset, speed_error = 0.0, 0.0
    omega = 0.0
    for index in range(_STEPS):
        physics.step(index * _STEP, _STEP)
        offset = max(offset, abs(sliding.field_angle - sliding.theta) / pitch)
        # the motion's torque is the field's at a position within half a pitch of the integrated angle (or interpolated
        # between two neighbours there): the closed form at the integrated angle, within the Maxwell tolerance + pitch
        # / 2
        expected = omega - kick * math.sin(sliding.theta)
        speed_error = max(speed_error, abs(sliding.omega - expected) / kick)
        omega = sliding.omega
    scalars = physics.scalars()
    checks.add_bound('field_within_half_pitch', offset, 0.5 + 1e-9)
    checks.add_error('speed_steps', speed_error, _TORQUE_TOLERANCE + 0.5 * pitch)
    checks.add('swings_back', sliding.omega < 0.0 and sliding.theta < start, math.degrees(sliding.theta))
    checks.add_relative('angle_scalar', scalars['rotor_angle'], math.degrees(sliding.theta), 1e-12)
    energy = abs(scalars['energy'])
    checks.add_error('balance', abs(scalars['energy_balance_error']) / energy, _BALANCE_TOLERANCE)
    checks.add_bound('motion_iterations', physics.work_counters().get('motion_iterations', 0), _STEPS, at_least=True)
    return checks.result(angles=list(sliding.angles), speeds=list(sliding.speeds), torque_amplitude=amplitude)


def _spring_angle(phase) -> float:
    """Closed form [rad] of the travel run: released at _TR_START about _TR_CENTRE, amplitude A, to the lower stop at
    -A / 2 (phase 2 pi / 3, speed -A w sqrt(3) / 2), rebound with e x that speed; before the second impact."""
    centre, amplitude = math.radians(_TR_CENTRE), math.radians(_TR_START - _TR_CENTRE)
    impact = 2.0 * math.pi / 3.0
    if phase <= impact:
        return centre + amplitude * math.cos(phase)
    phase -= impact
    return centre + amplitude * (-0.5 * math.cos(phase) + _TR_RESTITUTION * math.sqrt(0.75) * math.sin(phase))


def _check_travel(_):
    """End stops and return spring: the motion alone (zero field), then held on a stop by the magnets' torque."""
    from .definition_band_travel import travel_issues
    from .definition_sliding3d import sliding_scalar_suffixes
    mesh = _quadratic_half_mesh()
    rate = _TR_TURN / _STEP   # rad/s
    stiffness = _TR_INERTIA * rate ** 2
    travel = {'lower_stop': _TR_STOPS[0], 'upper_stop': _TR_STOPS[1], 'restitution': _TR_RESTITUTION,
              'spring_stiffness': stiffness, 'spring_preload': -stiffness * math.radians(_TR_CENTRE)}
    setup = {'half': True, 'segments': _QUADRATIC_SEGMENTS, 'speed': 0.0, 'initial_angle': _TR_START}
    empty = _properties(mesh, ring=False)
    empty['remanence_x'] = np.zeros_like(empty['remanence_x'])
    physics = _physics(mesh, empty, motion='dynamic', inertia=_TR_INERTIA, travel=travel, **setup)
    physics.finalize()
    sliding = physics._sliding
    checks = SubChecks()
    checks.add('reachable_positions', sliding.reachable() == _TR_REACHED, list(sliding.reachable()))
    offset, saved = 0.0, None
    for index in range(_TR_STEPS):
        if index == 2:   # before the step of the impact
            saved = physics.solution_state()
        physics.step(index * _STEP, _STEP)
        offset = max(offset, abs(sliding.field_angle - sliding.theta) / sliding.pitch)
    amplitude = math.radians(_TR_START - _TR_CENTRE)
    exact = [_spring_angle(_TR_TURN * (index + 1)) for index in range(_TR_STEPS)]
    checks.add_error('oscillation', float(np.abs(np.radians(sliding.angles) - exact).max()) / amplitude,
                     _TR_TOLERANCE, angles=list(sliding.angles))
    checks.add_bound('field_within_half_pitch', offset, 0.5 + 1e-9)
    checks.add('one_solve_per_step', physics.work_counters().get('motion_iterations') == _TR_STEPS,
               physics.work_counters().get('motion_iterations'))
    energy = 0.5 * stiffness * amplitude ** 2
    scalars = physics.scalars()
    checks.add('impacts', scalars['rotor_impacts'] == 1.0, scalars['rotor_impacts'])
    checks.add_relative('impact_loss', scalars['rotor_impact_loss'], 0.75 * (1.0 - _TR_RESTITUTION ** 2) * energy,
                        _TR_TOLERANCE)
    checks.add_error('motion_balance', abs(scalars['rotor_motion_dissipation']) / energy, _TR_ENERGY)
    end = sliding.state()
    physics.restore_solution(saved)
    for index in range(2, _TR_STEPS):
        physics.step(index * _STEP, _STEP)
    checks.add('restored', sliding.state() == end and len(sliding.contacts) == _TR_STEPS, len(sliding.contacts))
    params = {'motion': 'dynamic', 'initial_angle': _TR_START, **travel}
    feature = FeatureSpec('rotor', 'sliding_interface', [], params)
    checks.add('scalar_names', all(f'rotor_{name}' in scalars for name in sliding_scalar_suffixes(feature)))
    checks.add('validation_sound', not travel_issues((), feature, params, False))
    checks.add('validation_start_outside', [issue.level for issue in travel_issues(
        (), feature, {**params, 'initial_angle': 67.5}, False)] == ['error'])

    physics = _physics(mesh, _properties(mesh, ring=True), motion='dynamic', inertia=_TR_LIGHT,
                       travel={'lower_stop': _TR_HOLD, 'spring_preload': _TR_BIAS}, **setup)
    physics.finalize()
    sliding, trials, records = physics._sliding, [], []
    for index in range(3):
        physics.step(index * _STEP, _STEP)
        trials.append(physics.work_counters()['motion_iterations'])
        records.append(physics.scalars())
    turned = math.radians(_TR_HOLD - _TR_START)
    checks.add_error('held_angle', max(abs(values['rotor_angle'] - _TR_HOLD) for values in records), 1e-12)
    checks.add('held_field_position', sliding.whole == 1, sliding.whole)
    checks.add('one_solve_per_held_step', trials[2] - trials[0] == 2, trials)
    checks.add_error('contact_torque', max(abs(values['rotor_contact_torque'] + values['rotor_torque'] - _TR_BIAS)
                                           for values in records) / abs(_TR_BIAS), _TR_EXACT,
                     contact=records[-1]['rotor_contact_torque'], torque=records[-1]['rotor_torque'])
    checks.add('contact_pushes_up', records[-1]['rotor_contact_torque'] > 0.0)
    checks.add_relative('held_impact_loss', records[-1]['rotor_impact_loss'],
                        (records[0]['rotor_torque'] - _TR_BIAS) * turned, _TR_EXACT)
    checks.add_error('held_field_balance', abs(records[-1]['energy_balance_error']) / abs(records[-1]['energy']),
                     _BALANCE_TOLERANCE)
    for name, wrong in (('prescribed', {'travel': travel}),
                        ('start_outside', {'motion': 'dynamic', 'inertia': _TR_INERTIA,
                                           'travel': {'lower_stop': _TR_START + 1.0}})):
        checks.add_raises(f'refused_{name}', lambda wrong=wrong: _physics(mesh, empty, **setup, **wrong))
    return checks.result(elements=int(mesh.n_elements), trials=trials)


def _machine_mesh():
    from ...fem.prism_layers import polar_prism_mesh
    return polar_prism_mesh(_MACHINE_RADII, _MACHINE_SEGMENTS, _MACHINE_Z)


def _winding(mesh, first):
    """Racetrack winding from angular cell `first`: the end arcs (cells first .. first + span) in layers 1 and 3, the
    sides (cells first, first + span) in layer 2."""
    centroids = mesh.centroids()
    radius, angle = _polar(centroids)
    cell = (np.floor(np.mod(angle, 2.0 * math.pi) / (2.0 * math.pi / _MACHINE_SEGMENTS)).astype(np.int64)
            - first) % _MACHINE_SEGMENTS
    layer = np.searchsorted(np.asarray(_MACHINE_Z), centroids[:, 2]) - 1
    ring = (radius > _COIL_RING[0]) & (radius < _COIL_RING[1])
    arcs = ((layer == 1) | (layer == 3)) & (cell <= _COIL_SPAN)
    sides = (layer == 2) & ((cell == 0) | (cell == _COIL_SPAN))
    return ring & (arcs | sides)


def _cut(first):
    """CoilPath cutting the winding where its first side leaves layer 1 (the current crosses there towards +z): the
    side further along the axis on which the two sides differ most."""
    from .coils_general3d import CoilPath
    pitch = 2.0 * math.pi / _MACHINE_SEGMENTS
    plus, minus = (first + 0.5) * pitch, (first + _COIL_SPAN + 0.5) * pitch
    difference = (math.cos(plus) - math.cos(minus), math.sin(plus) - math.sin(minus))
    axis = 0 if abs(difference[0]) >= abs(difference[1]) else 1
    return CoilPath(terminal='cut', cut_axis='z', cut_position=_MACHINE_Z[2],
                    cut_side=('+' if difference[axis] > 0.0 else '-') + 'xy'[axis])


def _machine_run(phases=None):
    """(physics, coils, MachineOutputs.evaluate) after one electrical period; phases: (k) current phases [deg] of
    the loaded run (amplitude _CURRENT), None: open circuit."""
    from .machine_outputs import MachineOutputs
    mesh = _machine_mesh()
    physics = _physics(mesh, _properties(mesh, ring=False), segments=_MACHINE_SEGMENTS, speed=_MACHINE_SPEED)
    frequency = 1.0 / (_MACHINE_STEPS * _STEP)
    coils = [physics.add_coil(f'coil_{index}', _winding(mesh, first), 'z', _TURNS,
                              0.0 if phases is None else _CURRENT, 'sine', frequency,
                              0.0 if phases is None else phases[index], path=_cut(first))
             for index, first in enumerate(_COIL_STARTS)]
    machine = physics.add_step_recorder(MachineOutputs('machine', 'a: coil_0; b: coil_1; c: coil_2', 1))
    physics.finalize()
    for index in range(_MACHINE_STEPS):
        physics.step(index * _STEP, _STEP)
    return physics, coils, machine.evaluate(physics)


def _closed_form_linkage(mesh, coil):
    """(lambda at theta 0, at 90 deg) [Wb] of the coil in the closed-form rotor field: int T . B dV (the solver's
    load . A) over the stator elements its T (moved off the rotor at the build) reaches; lambda(theta) = cos theta
    lambda_0 + sin theta lambda_90."""
    from ...fem.assembly3d import rule_values_3d
    from ...fem.dofs3d import nedelec_dofs_3d
    from ...fem.quadrature3d import tetrahedron_rule
    from .lorentz3d import rule_positions
    touched = np.zeros(mesh.n_edges, dtype=bool)
    touched[np.flatnonzero(coil.per_ampere)] = True
    stator = _polar(mesh.centroids())[0] > _SLIDING
    elements = np.flatnonzero(stator & touched[mesh.element_edges].any(axis=1))
    field, _, weights = rule_values_3d(nedelec_dofs_3d(mesh, 1), coil.per_ampere, elements, 2)
    points = rule_positions(mesh, elements, tetrahedron_rule(2).points)
    return tuple(float(np.einsum('mqc,mqc,mq->', field, _pm_field(points.reshape(-1, 3), theta).reshape(points.shape),
                                 weights)) for theta in (0.0, 0.5 * math.pi))


def _check_machine(_):
    """Case E: machine outputs of the PM rotor with three stator coils."""
    physics, coils, opened = _machine_run()
    first, quarter = _closed_form_linkage(physics.domain.mesh, coils[0])
    expected = math.hypot(first, quarter)
    values = opened['values']
    checks = SubChecks()
    checks.add_relative('k_e_closed_form', values['k_e'], expected, _KE_TOLERANCE)
    checks.add_relative('psi_d_open_circuit', values['psi_d'], values['k_e'], _DQ_TOLERANCE)
    # q-axis currents: i_k = I d lambda_k / d theta / Lambda, lambda_a = cos theta lambda_0 + sin theta lambda_90 and
    # phase k the phase a coil turned by 2 pi k / 3: i_k = I sin(omega t + beta - alpha_k), T = (3/2) Lambda I
    beta = math.atan2(quarter, -first)
    phases = [math.degrees(beta - 2.0 * math.pi * index / 3.0) for index in range(3)]
    _, _, loaded = _machine_run(phases)
    loaded_values = loaded['values']
    torque_dq = loaded_values['torque_dq']
    checks.add_relative('torque_dq', torque_dq, 1.5 * values['k_e'] * _CURRENT, _DQ_TOLERANCE)
    maxwell = loaded_values['torque_mean'] - values['torque_mean']   # less the open-circuit (cogging) mean
    checks.add_relative('maxwell_torque_vs_dq', maxwell, torque_dq, _MACHINE_TORQUE_TOLERANCE)
    return checks.result(k_e=values['k_e'], closed_form=expected, torque_dq=torque_dq, maxwell=maxwell,
                         warnings=opened['warnings'] + loaded['warnings'])


def _circuit_properties(mesh, sigma=_CIRCUIT_SIGMA):
    """The PM rotor, salient (mu_r along its magnetisation), and the winding's conductivity [S/m]."""
    properties = _properties(mesh, ring=False)
    properties['mu_dc_xx'] = np.where(_polar(mesh.centroids())[0] < _MAGNET, _CIRCUIT_MU, 1.0).astype(np.float32)
    winding = np.where(_winding(mesh, _COIL_STARTS[0]), sigma, 0.0).astype(np.float32)
    properties.update({f'sigma_dc_{axis}': winding for axis in ('xx', 'yy', 'zz')})
    return properties


def _circuit_physics(mesh, properties, drive, resistance=None, **motion):
    """The rotor and one coil on the sine voltage, its own ('voltage') or a netlist's ('circuit', through a resistor
    [Ohm] when given), unfinalised."""
    from ...core.circuit import FieldCircuit
    physics = _physics(mesh, properties, segments=_MACHINE_SEGMENTS, **motion)
    physics.add_coil('coil', _winding(mesh, _COIL_STARTS[0]), 'z', _TURNS, _CIRCUIT_VOLTAGE, 'sine',
                     _CIRCUIT_FREQUENCY, _CIRCUIT_PHASE, drive=drive, path=_cut(_COIL_STARTS[0]))
    if drive == 'circuit':
        device = 'X1 a 0 coil' if resistance is None else f'R1 a b {float(resistance)!r}\nX1 b 0 coil'
        physics.circuit = FieldCircuit(f'V1 a 0 SIN(0 {_CIRCUIT_VOLTAGE:g} {_CIRCUIT_FREQUENCY:g} 0 0 '
                                       f'{_CIRCUIT_PHASE:g})\n{device}', 'sliding self-test')
    return physics


def _circuit_run(mesh, properties, drive):
    """(physics, coil currents [A], rotor torques [N m]) over _STEPS steps at the prescribed speed."""
    physics = _circuit_physics(mesh, properties, drive, speed=_CIRCUIT_SPEED)
    scalars = [values for _, values in _run(physics)]
    return (physics, np.array([values['coil_current'] for values in scalars]),
            np.array([values['rotor_torque'] for values in scalars]))


def _check_circuit(_):
    """Case F: a coil on a netlist's voltage source against its own voltage drive beside a turning salient rotor."""
    from ...core.circuit import FieldCircuit
    from ...core.model_check import reported_elsewhere
    mesh = _machine_mesh()
    properties = _circuit_properties(mesh)
    _, currents, torques = _circuit_run(mesh, properties, 'voltage')
    physics, circuit_currents, circuit_torques = _circuit_run(mesh, properties, 'circuit')
    checks = SubChecks()
    for name, values, reference in (('current', circuit_currents, currents), ('torque', circuit_torques, torques)):
        checks.add_error(name, float(np.abs(values - reference).max() / np.abs(reference).max()), _CIRCUIT_TOLERANCE,
                         values=values.tolist(), reference=reference.tolist())
    checks.add('one_circuit_step_per_step', len(physics.circuit.history) == _STEPS, len(physics.circuit.history))
    # corners at 0.3 and 1.3 steps (no solve): 2.4 segments into the first step
    physics.circuit = FieldCircuit(f'V1 a 0 PULSE(0 1 {0.3 * _STEP:g} 0 0 {_STEP:g} {4.0 * _STEP:g})\nX1 a 0 coil',
                                   'sliding self-test')
    checks.add_raises('refuses_corner_between_positions', lambda: physics._sub_step_breakpoints(0.0, _STEP))
    physics.domain.model_check = reported_elsewhere()
    moved = physics._sub_step_breakpoints(0.0, _STEP)
    checks.add('overridden_corner_at_step_end', np.array_equal(moved, [_STEP]), moved.tolist())
    return checks.result(currents=circuit_currents.tolist(), torques=circuit_torques.tolist())


def _check_circuit_dynamic(_):
    """Case G: the dynamic rotor beside a coil on a netlist's source and resistor against its own voltage drive."""
    mesh = _machine_mesh()
    motion = {'motion': 'dynamic', 'speed': 0.0, 'inertia': _CIRCUIT_INERTIA,
              'load': lambda time, omega, theta: -_CIRCUIT_LOAD}
    names = ('coil_current', 'rotor_torque', 'rotor_angle')
    reference = _circuit_physics(mesh, _circuit_properties(mesh), 'voltage', **motion)
    expected = np.array([[values[name] for name in names] for _, values in _run(reference, _CIRCUIT_STEPS)])
    # twice the conductivity: half the winding resistance, the other half the netlist's resistor
    physics = _circuit_physics(mesh, _circuit_properties(mesh, 2.0 * _CIRCUIT_SIGMA), 'circuit',
                               0.5 * reference.coils[0].resistance, **motion)
    records, saved = [], None
    physics.finalize()
    for index in range(_CIRCUIT_STEPS):
        if index == 1:
            saved = physics.solution_state()
        physics.step(index * _STEP, _STEP)
        records.append([physics.scalars()[name] for name in names])
    values, scalars = np.array(records), physics.scalars()
    checks = SubChecks()
    for column, name in enumerate(names):
        largest = float(np.abs(expected[:, column]).max())
        checks.add_error(name, float(np.abs(values[:, column] - expected[:, column]).max()) / largest,
                         _CIRCUIT_TOLERANCE, values=values[:, column].tolist(),
                         reference=expected[:, column].tolist())
    trials = [item.work_counters().get('motion_iterations', 0) for item in (physics, reference)]
    checks.add('positions_rejected', trials[0] == trials[1] and trials[0] > _CIRCUIT_STEPS, trials)
    checks.add('one_circuit_step_per_step', len(physics.circuit.history) == _CIRCUIT_STEPS,
               len(physics.circuit.history))
    checks.add_error('balance', abs(scalars['energy_balance_error']) / abs(scalars['energy']), _BALANCE_TOLERANCE)
    physics.restore_solution(saved)
    for index in range(1, _CIRCUIT_STEPS):
        physics.step(index * _STEP, _STEP)
    again = np.array([physics.scalars()[name] for name in names])
    checks.add_error('restored', float((np.abs(again - values[-1]) / np.abs(expected).max(axis=0)).max()),
                     _CIRCUIT_TOLERANCE)
    checks.add('restored_history', len(physics.circuit.history) == _CIRCUIT_STEPS, len(physics.circuit.history))
    physics.adaptive_time_step = True
    checks.add_raises('refuses_adaptive_steps', physics.finalize)
    return checks.result(positions=list(physics._sliding.angles), trials=trials, load=_CIRCUIT_LOAD)


_NOTE = ('Polar slab of polar_prism_mesh (radii ' + ', '.join(f'{value / _MM:g}' for value in _RADII) + f' mm, '
         f'{_SEGMENTS} angular cells, one {_HEIGHT / _MM:g} mm layer, insulation on z, the bare outer cylinder an '
         f'ideal iron boundary), rotor inside {_SLIDING / _MM:g} mm, linear elements, backward Euler, one segment per '
         f'step of {_STEP:g} s. error = number of failed sub-checks, tolerance 0.')

TRANSIENT_3D_SLIDING_CASES = (
    SelfTestCase(
        name='magnetic_transient_3d_sliding_pm_rotor',
        label='Magnetic fields transient 3D: PM rotor turning across a sliding interface (full and half model)',
        description=(
            f'CPU, scripted: a {_MAGNET / _MM:g} mm PM rotor ({_REMANENCE:g} T along x) turning {_STEPS} segments. '
            f'Stator B at step m = the first step\'s turned by m - 1 pitches and the rotor-frame B unchanged '
            f'({_ROUND_OFF:g}), the stator B against the closed form (projection {_FIELD_AMPLITUDE:g}, L2 '
            f'{_FIELD_RESIDUAL:g}), energy constant, the trapezoid tie work ~0 ({_STATIC_WORK:g} of the energy), '
            f'the balance ({_BALANCE_TOLERANCE:g}), the angle; a 180 deg antiperiodic half model gives the same '
            f'stator B and energy ({_ROUND_OFF:g}; its gauge mass scaled to the full window\'s). {_NOTE}'),
        specs=lambda: {}, check=_check_rotor, max_wall_time=120.0),
    SelfTestCase(
        name='magnetic_transient_3d_sliding_torque',
        label='Magnetic fields transient 3D: sliding-interface torque on a PM rotor in a stator magnet field',
        description=(
            f'CPU, scripted: the PM rotor from 45 deg plus a stator ring {_RING[0] / _MM:g}-{_RING[1] / _MM:g} mm '
            f'({_RING_REMANENCE:g} T along x): T = -pi a^2 L (B_r / mu0) B_s sin theta with the bore field B_s = '
            f'B_rs (R2^2 - R1^2) / (2 R^2); the Maxwell-stress torque per step ({_TORQUE_TOLERANCE:g} of its '
            f'amplitude), the tie work of steps 2-3 against int T dtheta ({_WORK_TOLERANCE:g}), the balance. {_NOTE}'),
        specs=lambda: {}, check=_check_torque, max_wall_time=120.0),
    SelfTestCase(
        name='magnetic_transient_3d_sliding_quadratic',
        label='Magnetic fields transient 3D: sliding interface on quadratic elements against the un-split mesh',
        description=(
            f'CPU, scripted: the PM rotor and stator ring of the torque case on quadratic elements ('
            f'{_QUADRATIC_SEGMENTS} angular cells, radii ' + ', '.join(f'{value / _MM:g}' for value in _QUADRATIC_RADII)
            + f' mm, one {_HEIGHT / _MM:g} mm layer) after two segments from 45 deg: the stator B and the rotor B '
            f'turned to the lab equal one solve without a sliding interface, its magnet magnetised at the rotor angle '
            f'({_UNSPLIT_TOLERANCE:g} of max |B|: every edge and face dof tie, also where the turn permutes the '
            f'nodes); the Maxwell-stress torque per step and the tie work of step 2 against the closed form with the '
            f'magnet\'s polygon area ({_QUADRATIC_TORQUE_TOLERANCE:g}, {_WORK_TOLERANCE:g}), the balance '
            f'({_BALANCE_TOLERANCE:g}); a 180 deg antiperiodic half model with randomly numbered nodes gives the same '
            f'B, energy, torque and tie work ({_UNSPLIT_TOLERANCE:g}; its gauge mass scaled to the full window\'s). '
            'Backward Euler, insulation on z, the outer cylinder an ideal iron boundary.'),
        specs=lambda: {}, check=_check_quadratic, max_wall_time=60.0),
    SelfTestCase(
        name='magnetic_transient_3d_sliding_sector_ties',
        label='Magnetic fields transient 3D: composed quadratic ties of a rotor in an antiperiodic sector',
        description=(
            'CPU, scripted, no solve: the 180 deg antiperiodic half slab of the quadratic case, its nodes numbered at '
            'random. The degree-2 dofs of an antiperiodic linear A (in rotor axes on the rotor) equal their values '
            'composed from the tie class roots, sector cut and rotor position together, at the positions '
            + ', '.join(str(value) for value in _TIE_POSITIONS) + f' of {_QUADRATIC_SEGMENTS} (within a sector: part '
            f'of the surface wrapped with -1; beyond one: turned by a whole sector), {_TIE_TOLERANCE:g} of the '
            'largest dof.'),
        specs=lambda: {}, check=_check_sector_ties, max_wall_time=30.0),
    SelfTestCase(
        name='magnetic_transient_3d_sliding_dynamic',
        label='Magnetic fields transient 3D: dynamic sliding rotor swinging in a stator magnet field',
        description=(
            f'CPU, scripted: the PM rotor of the torque case with motion dynamic (inertia {_INERTIA:g} kg m^2) from 45 '
            f'deg at rest, {_STEPS} steps: the field within half a pitch of the integrated angle, each step\'s speed '
            f'change against dt / J x the closed-form torque at the integrated angle ({_TORQUE_TOLERANCE:g} + '
            f'pitch / 2 of the full torque\'s change), the swing back towards 0, the field balance. {_NOTE}'),
        specs=lambda: {}, check=_check_dynamic, max_wall_time=120.0),
    SelfTestCase(
        name='magnetic_transient_3d_sliding_travel',
        label='Magnetic fields transient 3D: end stops and return spring of a sliding rotor',
        description=(
            f'CPU, scripted: the 180 deg antiperiodic half slab of the quadratic case ({_QUADRATIC_SEGMENTS} segments) '
            f'on linear elements. Without magnets a rotor on a return spring, released {_TR_START - _TR_CENTRE:g} deg '
            f'from its equilibrium, {_TR_TURN:g} rad of the oscillation per step: the angle against the closed form '
            f'through one rebound (restitution {_TR_RESTITUTION:g}) from a stop between two mesh positions '
            f'({_TR_TOLERANCE:g} of the amplitude), its loss, the energy balance of the motion ({_TR_ENERGY:g}), one '
            'field solve per step, the same end after a restored state. With the PM rotor and stator ring pulled onto '
            f'a stop at {_TR_HOLD:g} deg in the first step: the stop\'s reaction = spring - whole-machine field '
            f'torque, the impact loss = their work ({_TR_EXACT:g}), one field solve per held step. Refusals.'),
        specs=lambda: {}, check=_check_travel, max_wall_time=60.0),
    SelfTestCase(
        name='magnetic_transient_3d_sliding_machine_outputs',
        label='Magnetic fields transient 3D: machine outputs of a PM rotor with three stator coils',
        description=(
            f'CPU, scripted: the PM rotor at {_MACHINE_SPEED:g} rpm in a {_MACHINE_SEGMENTS}-cell slab of five layers '
            f'(radii ' + ', '.join(f'{value / _MM:g}' for value in _MACHINE_RADII) + ' mm, z edges '
            + ', '.join(f'{value / _MM:g}' for value in _MACHINE_Z) + ' mm) with three '
            f'{_TURNS}-turn racetrack coils (path computed, cut terminals; sides at {_COIL_RING[0] / _MM:g}-'
            f'{_COIL_RING[1] / _MM:g} mm, 90 deg apart) 120 deg apart, one electrical period of {_MACHINE_STEPS} '
            f'steps recorded by MachineOutputs: k_e against the closed-form flux linkage ({_KE_TOLERANCE:g}), psi_d '
            f'against k_e ({_DQ_TOLERANCE:g}); with {_CURRENT:g} A q-axis currents torque_dq against (3/2) k_e I '
            f'({_DQ_TOLERANCE:g}) and the Maxwell-stress mean torque (less the open-circuit mean) against torque_dq '
            f'({_MACHINE_TORQUE_TOLERANCE:g}). Linear elements, backward Euler, insulation on z, the outer cylinder an '
            'ideal iron boundary.'),
        specs=lambda: {}, check=_check_machine, max_wall_time=180.0),
    SelfTestCase(
        name='magnetic_transient_3d_sliding_circuit',
        label='Magnetic fields transient 3D: external circuit beside a turning sliding rotor',
        description=(
            f'CPU, scripted: one coil of the machine-outputs slab beside the PM rotor (mu_r {_CIRCUIT_MU:g} along its '
            f'magnetisation, so the coil impedance depends on the angle) turning 120 deg per step, {_STEPS} steps: fed '
            f'by a {_CIRCUIT_VOLTAGE:g} V sine source of a netlist it carries the current and the rotor the torque of '
            f'the same coil with its own voltage drive ({_CIRCUIT_TOLERANCE:g} of their peaks), one circuit step per '
            'time step; a PULSE corner inside a step is refused, overridden moved to the step end. Linear elements, '
            'backward Euler.'),
        specs=lambda: {}, check=_check_circuit, max_wall_time=180.0),
    SelfTestCase(
        name='magnetic_transient_3d_sliding_circuit_dynamic',
        label='Magnetic fields transient 3D: external circuit beside a rotor turned by its equation of motion',
        description=(
            f'CPU, scripted: the slab, rotor and coil of the circuit case with motion dynamic (inertia '
            f'{_CIRCUIT_INERTIA:g} kg m^2, a constant driving load that adds one segment per step to the speed), '
            f'{_CIRCUIT_STEPS} steps from rest: the coil fed by a {_CIRCUIT_VOLTAGE:g} V sine source through '
            'a resistor of a netlist against its own voltage drive with a winding of the same total resistance: '
            f'currents, torques and rotor angles ({_CIRCUIT_TOLERANCE:g} of their peaks, uncalibrated), the same '
            'number of trial positions, some of them rejected, one circuit step per time step, the field balance '
            f'({_BALANCE_TOLERANCE:g}), the same end after a restored state; adaptive steps refused. Linear '
            'elements, backward Euler.'),
        specs=lambda: {}, check=_check_circuit_dynamic, max_wall_time=180.0),
    SelfTestCase(
        name='magnetic_transient_3d_sliding_interpolated_ties',
        label='Magnetic fields transient 3D: interpolated coupling of a sliding surface without a repeating mesh',
        description=(
            f'CPU, scripted, no solve: a two-layer polar slab of {_QUADRATIC_SEGMENTS} cells with every node shifted '
            f'at random along its ring (up to {_NODE_SHIFT:g} cells), the rotor at positions '
            + ', '.join(str(value) for value in _TIE_CHECKED) + f' of {_TIE_SEGMENTS}: the rotor-side line integrals '
            'of dz and dphi are the fixed side\'s, those of the interpolated z dphi keep the flux through every face, '
            f'those of a random gradient have no circulation ({_TRACE_TOLERANCE:g}); P^T K P and P y of the reduction '
            'against sparse products; on the regular slab at a mesh position the matching tie. Refused: a surface with '
            'a node off the cylinder.'),
        specs=lambda: {}, check=_check_interpolated_ties, max_wall_time=30.0),
    SelfTestCase(
        name='magnetic_transient_3d_sliding_interpolated',
        label='Magnetic fields transient 3D: torque of a PM rotor across a non-matching sliding surface',
        description=(
            f'CPU, scripted: the torque case with coupling interpolated and {_FREE_SEGMENTS} positions per turn, on '
            f'the slab with its node columns shifted at random (up to {_NODE_SHIFT:g} cells), three quarter-cell '
            f'steps: the torque from the tie reaction against the closed form ({_TORQUE_TOLERANCE:g} of its '
            f'amplitude) and against the mechanical work of the energy balance per angle ({_WORK_RATE_TOLERANCE:g}), '
            f'the balance ({_BALANCE_TOLERANCE:g}). On the regular slab one step at a mesh position gives the field of '
            f'the matching coupling ({_UNSPLIT_TOLERANCE:g} of max |B|), one step off it the same field, energy and '
            f'torque for a 180 deg antiperiodic half model and the full one. Tolerances uncalibrated. {_NOTE}'),
        specs=lambda: {}, check=_check_interpolated, max_wall_time=120.0),
    SelfTestCase(
        name='magnetic_transient_3d_sliding_interpolated_quadratic_ties',
        label='Magnetic fields transient 3D: interpolated coupling of a sliding surface on quadratic elements',
        description=(
            'CPU, scripted, no solve: the irregular slab of the linear case, its nodes numbered at random, positions '
            + ', '.join(str(value) for value in _TIE_CHECKED) + f' of {_TIE_SEGMENTS}. The rotor-side degree-2 dofs '
            'of dz, dphi, z dz and z dphi are the fixed side\'s; those of a random P2 gradient are curl-free at every '
            'face corner; an arbitrary trace keeps int z curl over the cylinder; a linear trace has the edge integrals '
            f'of the linear rows ({_TRACE_TOLERANCE:g}). On the regular slab at a mesh position the matching tie. In '
            f'the 180 deg antiperiodic half slab ({_TIE_HALF_SEGMENTS} positions per turn, positions '
            + ', '.join(str(value) for value in _TIE_HALF_CHECKED) + ') the reduction keeps the ties of the cut and '
            'the rotor-side copies on it antiperiodic; its P^T K P against the pairwise scatter. Tolerances '
            'uncalibrated.'),
        specs=lambda: {}, check=_check_quadratic_interpolated_ties, max_wall_time=30.0),
    SelfTestCase(
        name='magnetic_transient_3d_sliding_interpolated_quadratic',
        label='Magnetic fields transient 3D: quadratic elements across a non-matching sliding surface',
        description=(
            f'CPU, scripted: the PM rotor and stator ring on quadratic elements ({_QUADRATIC_SEGMENTS} angular cells, '
            f'node columns shifted at random by up to {_NODE_SHIFT:g} cells) with coupling interpolated, two '
            f'quarter-cell steps from 45 deg: the torque from the tie reaction against the closed form with the '
            f'magnet\'s volume ({_TORQUE_TOLERANCE:g} of its amplitude) and against the mechanical work of the energy '
            f'balance per angle ({_WORK_RATE_TOLERANCE:g}), the balance ({_BALANCE_TOLERANCE:g}). Tolerances '
            'uncalibrated.'),
        specs=lambda: {}, check=_check_quadratic_interpolated, max_wall_time=60.0),
    SelfTestCase(
        name='magnetic_transient_3d_sliding_rules',
        label='Magnetic fields transient 3D: sliding-interface coil drive field and refusals',
        description=(
            'CPU, scripted: drive_off_side moves a drive field T (curl-free on the rotor) off the rotor: zero on '
            'every rotor edge, every face circulation (the current) kept to 1e-10, unchanged on the natural outer '
            'faces; refused with a circulation inside the rotor. Refusals: a rotor not step-locked '
            '(overridden: the nearest mesh position), a surface not '
            f'meshed with the given segments, a conductor touching the surface. {_NOTE}'),
        specs=lambda: {}, check=_check_drive_and_refusals, max_wall_time=60.0),
)
