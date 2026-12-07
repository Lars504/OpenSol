"""Conservative Allen-Cahn phase field of FluidPhysics3D (fluid_flow_3d multiphase), lattice units (dx = dt = 1):

    d phi / dt + div(phi u) = div(M (grad phi - (4 / W) phi (1 - phi) n)),   n = grad phi / |grad phi|,

phi = 1 in the first fluid (the material), 0 in the second; equilibrium profile phi = (1 + tanh(2 xi / W)) / 2. The
surface tension enters the lattice-Boltzmann step as the force density mu grad phi with the chemical potential mu = 4
beta phi (phi - 1)(phi - 1/2) - kappa lap phi, beta = 12 sigma / W, kappa = 3 sigma W / 2 (Fakhari et al.). Gradients
and the Laplacian use the isotropic D3Q19 stencils; walls (solid cells, wall faces) take the wetting value phi_f +
cos(theta) (4 / W) phi_f (1 - phi_f) of their fluid neighbours (theta = the contact angle through phase 1), so the
contact angle acts through grad phi and mu; the phase flux through walls, slip faces and solids is zero (exact mass
conservation in a closed or periodic box; inlet / pressure faces advect the edge cell's phase). Vectorised
array code on numpy / cupy (no fused kernel: ~PHASE_FIELD_LAUNCHES array operations per lattice step, the open
speed-up)."""
from ...core.constants import DTYPE
from .lattice import FACE_PERIODIC, FACE_SLIP, FACE_WALL
from .lattice3d import DIRECTIONS_3D, N_DIRECTIONS_3D, WEIGHTS_3D

MAX_MOBILITY = 1.0 / 6.0       # explicit diffusion limit of the 3D face-flux update (lattice units)
MIN_INTERFACE_WIDTH = 2.0      # cells: thinner tanh profiles are not resolved by the D3Q19 stencils
PHASE_FIELD_LAUNCHES = 200     # array operations per lattice step (time estimate)
PHASE_FIELD_TEMPORARY_FLOATS = 24   # window float32 temporaries alive in one phase-field step (memory estimate)
_LINKS = tuple((tuple(int(value) for value in DIRECTIONS_3D[q]), float(WEIGHTS_3D[q]))
               for q in range(1, N_DIRECTIONS_3D))


def pad_window(xp, values, kinds, wall_mode='edge'):
    """(wx, wy, wz) -> (wx + 2, wy + 2, wz + 2): periodic axes wrap; closed (wall, slip) faces 'edge' (copy) or
    'zero' (0 / False: no phase flux through them); every other face kind copies the edge cell (zero gradient)."""
    padded = values
    for axis in range(3):
        lo, hi = kinds[2 * axis], kinds[2 * axis + 1]
        if lo == FACE_PERIODIC:
            widths = [(0, 0)] * 3
            widths[axis] = (1, 1)
            padded = xp.pad(padded, widths, mode='wrap')
            continue
        for side, kind in ((0, lo), (1, hi)):
            widths = [(0, 0)] * 3
            widths[axis] = (1, 0) if side == 0 else (0, 1)
            if kind in (FACE_WALL, FACE_SLIP) and wall_mode == 'zero':
                padded = xp.pad(padded, widths, mode='constant', constant_values=0)
            else:
                padded = xp.pad(padded, widths, mode='edge')
    return padded


def _shifted(padded, offset, shape):
    """View of the padded array at the window cells shifted by the link offset (cx, cy, cz)."""
    return padded[tuple(slice(1 + c, 1 + c + n) for c, n in zip(offset, shape))]


def wetting_value(phi, wetting):
    """phi + cos(theta) (4 / W) phi (1 - phi) (wetting = cos(theta) 4 / W), phi clipped to [0, 1] in the term."""
    clipped = phi.clip(0.0, 1.0)
    return phi + DTYPE(wetting) * clipped * (DTYPE(1.0) - clipped)


def padded_phase(xp, phase, fluid, fluid_padded, kinds, wetting):
    """Padded phase with the wetting values on wall-face ghosts and interior solid cells (the D3Q19-weighted mean of
    the wetting values of their fluid neighbours; 0 without one)."""
    shape = phase.shape
    padded = pad_window(xp, phase, kinds, 'edge')
    for axis in range(3):
        for side in (0, 1):
            if kinds[2 * axis + side] != FACE_WALL:
                continue
            index = [slice(None)] * 3
            index[axis] = 0 if side == 0 else padded.shape[axis] - 1
            index = tuple(index)
            padded[index] = wetting_value(padded[index], wetting)
    total = xp.zeros(shape, dtype=DTYPE)
    weight = xp.zeros(shape, dtype=DTYPE)
    for offset, link_weight in _LINKS:
        neighbour_fluid = _shifted(fluid_padded, offset, shape)
        total += DTYPE(link_weight) * xp.where(neighbour_fluid, wetting_value(_shifted(padded, offset, shape), wetting),
                                               DTYPE(0.0))
        weight += DTYPE(link_weight) * neighbour_fluid
    solid_values = xp.where(weight > 0.0, total / xp.where(weight > 0.0, weight, DTYPE(1.0)), DTYPE(0.0))
    interior = (slice(1, -1),) * 3
    padded[interior] = xp.where(fluid, phase, solid_values)
    return padded


def gradient_laplacian(padded, shape):
    """(grad phi (3 arrays), lap phi) of the isotropic D3Q19 stencils: grad = 3 sum w c phi(x + c), lap = 6 sum w
    (phi(x + c) - phi(x))."""
    centre = _shifted(padded, (0, 0, 0), shape)
    gradient = [None, None, None]
    laplacian = None
    for offset, link_weight in _LINKS:
        neighbour = _shifted(padded, offset, shape)
        for axis, c in enumerate(offset):
            if c:
                term = DTYPE(3.0 * link_weight * c) * neighbour
                gradient[axis] = term if gradient[axis] is None else gradient[axis] + term
        term = DTYPE(6.0 * link_weight) * (neighbour - centre)
        laplacian = term if laplacian is None else laplacian + term
    return gradient, laplacian


def surface_tension_force(phase, gradient, laplacian, sigma, width, fluid):
    """Lattice force density mu grad phi (3 arrays, 0 on solids) of the chemical potential."""
    beta = DTYPE(12.0 * sigma / width)
    kappa = DTYPE(1.5 * sigma * width)
    potential = DTYPE(4.0) * beta * phase * (phase - DTYPE(1.0)) * (phase - DTYPE(0.5)) - kappa * laplacian
    potential = potential * fluid
    return [potential * component for component in gradient]


def advance_phase(xp, phase, velocity, gradient, fluid, fluid_padded, kinds, mobility, width):
    """One explicit step of the conservative Allen-Cahn equation in face-flux form (in place on phase): advection by
    the face mean velocity through open faces (no solid side, not a wall face), diffusion and the sharpening flux
    between real cells (and across periodic faces); returns nothing."""
    shape = phase.shape
    norm = xp.sqrt(gradient[0] * gradient[0] + gradient[1] * gradient[1] + gradient[2] * gradient[2])
    norm = xp.where(norm > DTYPE(1e-12), norm, DTYPE(1.0))
    sharpen = phase.clip(0.0, 1.0) * (DTYPE(1.0) - phase.clip(0.0, 1.0)) * DTYPE(4.0 / width) / norm
    phase_padded = pad_window(xp, phase, kinds, 'edge')
    mobility = DTYPE(mobility)
    half = DTYPE(0.5)
    updates = []
    for axis in range(3):
        transverse = [slice(1, -1)] * 3
        count = shape[axis]

        def faces(values, left, transverse=transverse, axis=axis, count=count):
            index = list(transverse)
            index[axis] = slice(0, count + 1) if left else slice(1, count + 2)
            return values[tuple(index)]
        velocity_padded = pad_window(xp, velocity[axis], kinds, 'edge')
        psi_padded = pad_window(xp, sharpen * gradient[axis], kinds, 'edge')
        open_l, open_r = faces(fluid_padded, True), faces(fluid_padded, False)
        passes = open_l & open_r
        phi_l, phi_r = faces(phase_padded, True), faces(phase_padded, False)
        flux = half * (phi_l + phi_r) * half * (faces(velocity_padded, True) + faces(velocity_padded, False))
        inner = passes
        if kinds[2 * axis] != FACE_PERIODIC:   # boundary faces: advection only
            inner = inner.copy()
            edge = [slice(None)] * 3
            edge[axis] = 0
            inner[tuple(edge)] = False
            edge[axis] = count
            inner[tuple(edge)] = False
        flux = flux * passes + inner * (mobility * (half * (faces(psi_padded, True) + faces(psi_padded, False))
                                                    - (phi_r - phi_l)))
        index_hi, index_lo = [slice(None)] * 3, [slice(None)] * 3
        index_hi[axis], index_lo[axis] = slice(1, None), slice(None, -1)
        updates.append(flux[tuple(index_hi)] - flux[tuple(index_lo)])
    for update in updates:
        phase -= update
    phase *= fluid
