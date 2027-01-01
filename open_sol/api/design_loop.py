"""DesignLoop: the density designs of a 2D frequency-domain model driven from a script (own optimiser, own objective,
own combination of channels) through the calls the optimization study is made of. No study settings act here."""
import math
import warnings

import numpy as np

from ..core import gpu_memory
from ..core.backend import to_host
from ..core.constants import C0
from ..model.builder import build
from ..model.schema import solver_backend
from .common import _apply_backend, _as_spec, apply_parameters


class DesignLoop:
    """A built model with an em_fdfd_ez, em_fdfd_hz or em_fdfd_nonlinear physics and its design features, for custom
    optimisation loops:

        with api.DesignLoop('model.json') as loop:
            x = loop.densities                  # every design variable in one float64 vector, 0 to 1
            loop.set_densities(x)
            loop.solve()                        # every channel; solve(retune_range=...) at the resonance
            loop.objectives()                   # {channel: J}
            loop.gradient('sh')                 # dJ_sh / d densities at the last solve (None: of the sum)

    spec: a ModelSpec, a dict or the path of a model file; parameters and backend as for run(); physics: the name of the
    physics with the design when the model has more than one. channels: names of the frequency channels (a linear
    physics has one, named like the physics). J of a channel is the weighted sum of its adjoint_objective and
    intensity_objective features and of those add_objective() gave it. The study of the model and its settings (robust,
    minimum lengths, limits) and material_cost play no part, and the projection stays at the values of the design
    features. Runs on the calling thread; close() (or `with`) frees the memory."""

    def __init__(self, spec, parameters=None, backend=None, physics=None, log=None):
        model_spec = _as_spec(spec)
        _apply_backend(model_spec, backend)
        apply_parameters(model_spec, parameters)
        if solver_backend(model_spec) == 'gpu':
            gpu_memory.set_budget()
        self._session = build(model_spec, log=_warn if log is None else log)
        try:
            solvers = {name: solver for name, solver in self._session.physics.items()
                       if (physics is None or name == physics) and getattr(solver, 'design_regions', None)}
            if len(solvers) != 1:
                raise ValueError('DesignLoop needs one physics with a design feature' + (
                    f" named '{physics}'" if physics is not None else '') + f'; found {len(solvers)}'
                    + (f" ({', '.join(solvers)}): name it with physics=" if solvers else ''))
            (self.physics, self._solver), = solvers.items()
            if not hasattr(self._solver, 'solve_at_resonance'):
                raise ValueError(f"DesignLoop: physics '{self.physics}' must be em_fdfd_ez, em_fdfd_hz or "
                                 'em_fdfd_nonlinear')
            self._nonlinear = hasattr(self._solver, 'channel_physics')
            self._channels = (dict(zip((channel.name for channel in self._solver.channels),
                                       self._solver.channel_physics)) if self._nonlinear
                              else {self.physics: self._solver})
            self._regions = list(self._solver.design_regions)
            sizes = [region.n_variables for region in self._regions]
            stops = np.cumsum(sizes)
            self._parts = [slice(int(stop - size), int(stop)) for size, stop in zip(sizes, stops)]
            self._nominal = self._input_omega()   # solves at other wavelengths move it
            self._peak, self._solved = None, False
            self._depletion_told = False
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        """Free the model (idempotent)."""
        self._session.close()

    # --- what there is ---

    @property
    def channels(self) -> tuple:
        """Names of the frequency channels."""
        return tuple(self._channels)

    @property
    def wavelength(self) -> float:
        """Vacuum wavelength [m] of the input (the laser) at the last solve, before one that of the model."""
        return 2.0 * math.pi * C0 / self._input_omega()

    def channel_wavelength(self, channel) -> float:
        """Vacuum wavelength [m] of a channel at the last solve."""
        return 2.0 * math.pi * C0 / self._channel(channel).omega

    def positions(self, channel=None) -> tuple:
        """(x, y) [m] of the cell centres of the physical window (1D arrays), the cells of field() and of an own
        objective."""
        return tuple(np.array(centres[part]) for centres, part in zip(self._solver.domain.cell_centers(),
                                                                      self._solver.domain.physical_window()))

    def cell_areas(self):
        """Areas [m^2] of the cells of field(), for integrals (nx, ny)."""
        return np.outer(*(widths[part] for widths, part in zip(self._solver.domain.cell_widths(),
                                                               self._solver.domain.physical_window())))

    # --- design ---

    @property
    def densities(self):
        """Copy of the design variables of every design feature, one after the other (float64, 0 to 1)."""
        return np.concatenate([np.asarray(region.density, dtype=np.float64) for region in self._regions])

    def set_densities(self, densities):
        """Write a design into the materials; the next solve() uses it."""
        densities = np.asarray(densities, dtype=np.float64)
        if densities.shape != (self._parts[-1].stop,):
            raise ValueError(f'densities must have shape ({self._parts[-1].stop},), got {densities.shape}')
        if not (np.isfinite(densities).all() and densities.min() >= 0.0 and densities.max() <= 1.0):
            raise ValueError('densities must be finite and within 0 and 1')
        for region, part in zip(self._regions, self._parts):
            region.set_density(densities[part])
        self._solver.materials_changed(tuple(sorted({name for region in self._regions for name in region.array_names})))
        self._solved = False

    def material_shares(self) -> list:
        """Per design feature the filtered and projected density of every design cell: the share of the density 1
        material the solver sees."""
        return [np.array(region.physical_density()) for region in self._regions]

    # --- solve, objectives, gradients ---

    def solve(self, wavelength=None, retune_range=0.0) -> float:
        """Solve every channel for the present design; returns the vacuum wavelength [m] of the input. wavelength: of
        the input (default: that of the model; generated channels follow it). retune_range > 0: at the peak of the sum
        of all objectives within -+ retune_range [m] of the wavelength of the model, as the optimization study with
        retune 'resonance': the highest peak for the first design, later the same one (a RuntimeWarning when J has to
        jump to another peak, or when there is none and an end of the range is used). gradient() is then that of the
        peak value; the one of a single channel leaves out how the peak moves, so own combinations of channels belong
        to solves at a fixed wavelength."""
        if retune_range:
            if wavelength is not None:
                raise ValueError('give wavelength or retune_range, not both')
            self._peak = self._solver.solve_at_resonance(self._solver.retune_window(retune_range, self._nominal),
                                                         self._peak)
            problem = self._peak.warning() or (self._peak.choice() if self._peak.jumped_from is not None else '')
            if problem:
                warnings.warn(f'DesignLoop.solve: {problem}', RuntimeWarning, stacklevel=2)
        else:
            omega = self._nominal
            if wavelength is not None:
                if not (math.isfinite(wavelength) and wavelength > 0.0):
                    raise ValueError(f'wavelength must be > 0 m, got {wavelength!r}')
                omega = 2.0 * math.pi * C0 / float(wavelength)
            if not self._nonlinear:
                self._solver.solve_harmonic(omega)
            else:
                if omega != self._input_omega():
                    self._solver.set_input_omega(omega)
                self._solver.solve_design()
        if self._nonlinear and not self._depletion_told and (problem := self._solver.depletion_warning()):
            self._depletion_told = True
            warnings.warn(f'DesignLoop.solve: {problem} (not said again in this loop)', RuntimeWarning, stacklevel=2)
        self._solved = True
        return self.wavelength

    def objectives(self) -> dict:
        """{channel: J, the weighted sum of its objectives} at the last solve (channels without one: 0)."""
        self._check_solved()
        return {name: sum(monitor.weight * float(monitor.adjoint_terms(solver, solver.system)[0])
                          for monitor in solver.objective_monitors()) for name, solver in self._channels.items()}

    def gradient(self, channel=None):
        """dJ / d densities (float64 vector) of the objectives of one channel, None: of the sum over all channels. One
        transposed solve per channel the objective depends on (an objective on a generated channel reaches back to the
        input); a combination f(J_a, J_b) has the gradient sum_k df/dJ_k gradient(k)."""
        self._check_solved()
        if channel is None:
            sensitivity = self._solver.eps_sensitivity()
        else:
            self._channel(channel)
            sensitivity = (self._solver.eps_sensitivity(channels=(channel,)) if self._nonlinear
                           else self._solver.eps_sensitivity())
        if sensitivity.omega is None or not sensitivity.cell_gradients:
            raise ValueError(f"{'the model' if channel is None else repr(channel)} has no objective: add an "
                             'adjoint_objective or intensity_objective feature, or call add_objective')
        return np.concatenate([np.asarray(region.density_gradient(region.gather_gradient(sensitivity.cell_gradients)))
                               for region in self._regions])

    def field(self, channel=None) -> dict:
        """{name: complex phasor (nx, ny) over positions()} of a channel at the last solve: ez, hx, hy or hz, ex, ey
        (the in-plane fields hx, ex on the upper y face of each cell, hy, ey on its upper x face); E in V/m, H in A/m,
        exp(+j omega t). None: the only channel."""
        self._check_solved()
        solver = self._channel(channel)
        names = ('ez', 'hx', 'hy') if solver.polarization == 'ez' else ('hz', 'ex', 'ey')
        window = solver.domain.physical_window()
        return {name: np.array(to_host(array[window]))
                for name, array in zip(names, (solver.solution, *solver.face_fields()))}

    def add_objective(self, channel, function, unit='', label='own objective'):
        """Add an own term to J of a channel: function(field) -> (J, {name: dJ/dfield}), field as field() gives it, the
        derivative a complex array of the same shape with dJ = Re sum(derivative * dfield): 2 conj(ez) for |ez|^2. Field
        names left out of the dict do not change J. It acts from the next solve() on and is called once per solve (each
        trial wavelength of retune_range included)."""
        self._channel(channel).add_field_objective(function, unit, label)
        self._solved = False

    # --- helpers ---

    def _input_omega(self):
        if not self._nonlinear:
            return self._solver.omega
        return next(channel.omega for channel in self._solver.channels
                    if channel.frequency_name == self._solver.input_names[0])

    def _channel(self, channel):
        if channel is None and len(self._channels) == 1:
            return self._solver if not self._nonlinear else next(iter(self._channels.values()))
        if channel not in self._channels:
            raise KeyError(f"no channel {channel!r}; channels: {', '.join(self._channels)}")
        return self._channels[channel]

    def _check_solved(self):
        if not self._solved:
            raise RuntimeError('DesignLoop: call solve() first (the design or the objectives changed since the last '
                               'solve)')


def _warn(level, message):
    if level != 'info':
        warnings.warn(message, RuntimeWarning, stacklevel=3)
