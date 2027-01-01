"""An optimisation loop of your own on a density design (api.DesignLoop): second harmonic out of a metasurface per pump
intensity, so that the film is not damaged by the strongest hot spot. The model is the example
shg_metasurface_optimization on a coarse mesh; its second-harmonic flux is the objective of channel sh, and the script
adds a smooth maximum of |E|^2 in the film to channel p, as a function of the field with its derivative. The ascent is a
few plain steps on purpose: put any optimiser in its place. Ends with a finite-difference check of the combined
gradient. Runs in seconds."""
import os
import sys

import numpy as np

FOLDER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(FOLDER)))   # not needed after pip install -e .

from open_sol import api

STEPS, STEP_SIZE = 6, 0.1      # of the ascent; largest change of a density per step
NORM = 8                       # the p-norm of |E|^2 that stands for its maximum

spec = api.load(os.path.join(FOLDER, 'shg_metasurface_optimization.json'))
spec.meshes[0].dx = 25e-9
film = next(entry.params for entry in spec.geometry if entry.name == 'film')

with api.DesignLoop(spec, backend='cpu') as loop:
    x, y = loop.positions()
    in_film = (x >= film['x0']) & (x <= film['x1'])

    def hot_spot(field):
        """Smooth maximum M = mean(I^n)^(1/n) of I = |E_z|^2 over the film, and dM / dE_z (dM = Re sum(slope dE_z))."""
        ez = field['ez'][in_film]
        intensity = np.abs(ez) ** 2
        value = np.mean(intensity ** NORM) ** (1.0 / NORM)
        slope = np.zeros(field['ez'].shape, dtype=complex)
        slope[in_film] = (intensity / value) ** (NORM - 1) / intensity.size * 2.0 * ez.conj()
        return value, {'ez': slope}

    loop.add_objective('p', hot_spot, unit='V^2/m^2')

    def merit(densities, with_gradient=False):
        """ln(P_sh / M^2), the conversion at a fixed hot spot (P_sh grows as the square of the pump intensity)."""
        loop.set_densities(densities)
        loop.solve()
        parts = loop.objectives()
        value = np.log(parts['sh']) - 2.0 * np.log(parts['p'])
        if not with_gradient:
            return value
        return value, loop.gradient('sh') / parts['sh'] - 2.0 * loop.gradient('p') / parts['p']

    densities = loop.densities
    for step in range(STEPS):
        value, gradient = merit(densities, with_gradient=True)
        print(f'step {step}: P_sh / M^2 = {np.exp(value):.4g} (W/m) / (V/m)^4')
        densities = np.clip(densities + STEP_SIZE * gradient / np.abs(gradient).max(), 0.0, 1.0)

    # finite-difference check along one random direction, at a design away from the bounds
    rng = np.random.default_rng(0)
    design, direction = 0.1 + 0.8 * densities, rng.standard_normal(densities.size)
    _, gradient = merit(design, with_gradient=True)
    step = 2e-4
    difference = (merit(design + step * direction) - merit(design - step * direction)) / (2.0 * step)
    print(f'directional derivative: adjoint {gradient @ direction:.8g}, finite difference {difference:.8g}')
    if abs(difference / (gradient @ direction) - 1.0) > 1e-3:
        sys.exit('the adjoint gradient and the finite difference disagree')
