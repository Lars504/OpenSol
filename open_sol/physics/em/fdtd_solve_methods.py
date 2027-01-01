"""Solve methods of the FDTD physics (em_fdtd_ez / _hz, em_fdtd_3d; core.solve_method): the time loop of a
time_dependent study and the pulse of a frequency_domain (harmonic FDTD) study, built by their memory estimators over
the item labels they book. Pure Python (GUI-thread safe)."""
import math

from ...core.constants import C0, FACE_LABELS, FACE_LABELS_3D
from ...core.solve_method import HeldObject, MethodStep, SolveMethod
from ...core.time_estimate import explicit_step_label
from ...model.definition_resonance import FEATURE_NAME as RESONANCE_FEATURE
from ...model.schema import FREQUENCY_DOMAIN_STUDY, PORT_SWEEP_STUDY
from .port_sweep import drives_pulse

# recipe labels of the explicit Yee engines (core.time_estimate.explicit_step_estimate) and the run-time items it
# names by them, which a method step prices its work by
YEE_2D_RECIPE, YEE_3D_RECIPE = 'Yee', 'Yee 3D'
YEE_2D_STEP_ITEM, YEE_3D_STEP_ITEM = explicit_step_label(YEE_2D_RECIPE), explicit_step_label(YEE_3D_RECIPE)
# features correcting E after its update in their cells (fdtd_nonlinear / fdtd_gain; 2D only)
_MEDIA_TEXTS = {'nonlinear_medium': 'nonlinear', 'gain_medium': 'gain'}

# ---- teaching fields (TeX subset: core.solve_method module docstring) ------------------------------------------------
# What the engines discretise (fdtd_ez_2d_kernels, fdtd_hz_2d_kernels, em3d kernels3d): eps dE/dt = curl H - sigma E - J
# and mu dH/dt = -curl E - sigma_m H with E at the whole steps and H at the half steps; the semi-implicit loss factors
# c_a / c_b (d_a / d_b) of e_coefficients / h_coefficients; dt of core.grid.courant_time_step (vacuum speed c_0). A
# change of an update, a coefficient or the step rule changes these texts.
_MAXWELL = {
    'ez': (r'\varepsilon_{0} \varepsilon_{r} \frac{\partial E_{z}}{\partial t} &= \frac{\partial H_{y}}{\partial x} '
           r'- \frac{\partial H_{x}}{\partial y} - \sigma E_{z} - J_{z} \\'
           r' \mu_{0} \mu_{r} \frac{\partial H_{x}}{\partial t} &= -\frac{\partial E_{z}}{\partial y} '
           r'- \sigma_{m} H_{x} \\ \mu_{0} \mu_{r} \frac{\partial H_{y}}{\partial t} &= '
           r'\frac{\partial E_{z}}{\partial x} - \sigma_{m} H_{y}'),
    'hz': (r'\varepsilon_{0} \varepsilon_{xx} \frac{\partial E_{x}}{\partial t} &= \frac{\partial H_{z}}{\partial y} '
           r'- \sigma E_{x} - J_{x} \\'
           r' \varepsilon_{0} \varepsilon_{yy} \frac{\partial E_{y}}{\partial t} &= -\frac{\partial H_{z}}{\partial x} '
           r'- \sigma E_{y} - J_{y} \\'
           r' \mu_{0} \mu_{r} \frac{\partial H_{z}}{\partial t} &= \frac{\partial E_{x}}{\partial y} '
           r'- \frac{\partial E_{y}}{\partial x} - \sigma_{m} H_{z}'),
    '3d': (r'\varepsilon_{0} \varepsilon_{r} \frac{\partial \mathbf{E}}{\partial t} &= \nabla \times \mathbf{H} '
           r'- \sigma \mathbf{E} - \mathbf{J} \\'
           r' \mu_{0} \mu_{r} \frac{\partial \mathbf{H}}{\partial t} &= -\nabla \times \mathbf{E} '
           r'- \sigma_{m} \mathbf{H}'),
}
_FIELD_SYMBOLS = {
    'ez': ((r'E_{z}', 'electric field along z, out of the drawing plane [V/m]'),
           (r'H_{x}, H_{y}', 'magnetic field in the drawing plane [A/m]')),
    'hz': ((r'H_{z}', 'magnetic field along z, out of the drawing plane [A/m]'),
           (r'E_{x}, E_{y}', 'electric field in the drawing plane [V/m]'),
           (r'\varepsilon_{xx}, \varepsilon_{yy}', 'relative permittivity felt by E_x and by E_y (equal in an '
                                                  'isotropic material)')),
    '3d': ((r'\mathbf{E}, \mathbf{H}', 'electric [V/m] and magnetic [A/m] field'),),
}
_MATERIAL_SYMBOLS = (
    (r'\varepsilon_{0}, \mu_{0}', 'permittivity and permeability of vacuum'),
    (r'\varepsilon_{r}, \mu_{r}', 'relative permittivity and permeability of the material in each cell'),
    (r'\sigma, \sigma_{m}', 'electric and magnetic conductivity: the losses'),
    (r'J', 'currents of the sources and of the dispersive materials [A/m^2]'))
# the discrete updates of the fields step (cell indices i, j; a difference spans one cell)
_UPDATES = {
    'ez': (r'H_{x}^{n+1/2} &= d_{a} H_{x}^{n-1/2} - d_{b} \frac{E_{z,i,j+1}^{n} - E_{z,i,j}^{n}}{\Delta y} \\'
           r' H_{y}^{n+1/2} &= d_{a} H_{y}^{n-1/2} + d_{b} \frac{E_{z,i+1,j}^{n} - E_{z,i,j}^{n}}{\Delta x} \\'
           r' E_{z}^{n+1} &= c_{a} E_{z}^{n} + c_{b} \left( \frac{H_{y,i+1/2}^{n+1/2} - H_{y,i-1/2}^{n+1/2}}{\Delta x} '
           r'- \frac{H_{x,j+1/2}^{n+1/2} - H_{x,j-1/2}^{n+1/2}}{\Delta y} \right)'),
    'hz': (r'H_{z}^{n+1/2} &= d_{a} H_{z}^{n-1/2} + d_{b} \left( \frac{E_{x,j+1/2}^{n} - E_{x,j-1/2}^{n}}{\Delta y} '
           r'- \frac{E_{y,i+1/2}^{n} - E_{y,i-1/2}^{n}}{\Delta x} \right) \\'
           r' E_{x}^{n+1} &= c_{a} E_{x}^{n} + c_{b} \frac{H_{z,i,j+1}^{n+1/2} - H_{z,i,j}^{n+1/2}}{\Delta y} \\'
           r' E_{y}^{n+1} &= c_{a} E_{y}^{n} - c_{b} \frac{H_{z,i+1,j}^{n+1/2} - H_{z,i,j}^{n+1/2}}{\Delta x}'),
    '3d': (r'\mathbf{H}^{n+1/2} &= d_{a} \mathbf{H}^{n-1/2} - d_{b} \, \nabla_{h} \times \mathbf{E}^{n} \\'
           r' \mathbf{E}^{n+1} &= c_{a} \mathbf{E}^{n} + c_{b} \, \nabla_{h} \times \mathbf{H}^{n+1/2}'),
}
# E_z (ez) sits at the cell centre and takes its cell's eps_r / sigma_e; E_x / E_y (hz, 3d) sit on the face between
# two cells and take the width-weighted mean of both (yee_grid.face_shares: fdtd_hz_2d_kernels e_face_coefficients,
# kernels3d _face_coefficients), which subpixel smoothing replaces on the interface faces
_CELL_COEFFICIENTS = (r'c_{a} &= \frac{1 - k}{1 + k}, \quad c_{b} = \frac{\Delta t}{\varepsilon_{0} \varepsilon_{r} '
                      r'(1 + k)}, \quad k = \frac{\sigma \Delta t}{2 \varepsilon_{0} \varepsilon_{r}}')
_FACE_COEFFICIENTS = (r'c_{a} &= \frac{1 - k}{1 + k}, \quad c_{b} = \frac{\Delta t}{\varepsilon_{0} \varepsilon_{f} '
                      r'(1 + k)}, \quad k = \frac{\sigma_{f} \Delta t}{2 \varepsilon_{0} \varepsilon_{f}} \\'
                      r' \varepsilon_{f} &= \frac{w_{1} \varepsilon_{1} + w_{2} \varepsilon_{2}}{w_{1} + w_{2}}, '
                      r'\quad \sigma_{f} = \frac{w_{1} \sigma_{1} + w_{2} \sigma_{2}}{w_{1} + w_{2}}')
_COEFFICIENTS = {'ez': _CELL_COEFFICIENTS, 'hz': _FACE_COEFFICIENTS, '3d': _FACE_COEFFICIENTS}
_FACE_MEAN_SYMBOL = (r'w_{1}, w_{2}', 'widths of the two cells the face separates, which weigh their values 1 and 2 '
                                      '(subpixel smoothing, when on, replaces this mean on the faces of a material '
                                      'boundary)')
_COEFFICIENT_SYMBOLS = {
    'ez': (),
    'hz': ((r'\varepsilon_{f}, \sigma_{f}', 'permittivity (epsilon_xx for E_x, epsilon_yy for E_y) and conductivity '
                                           'on the face where the E component sits'), _FACE_MEAN_SYMBOL),
    '3d': ((r'\varepsilon_{f}, \sigma_{f}', 'permittivity of that E component and conductivity on the face where it '
                                           'sits'), _FACE_MEAN_SYMBOL)}
_STEP_RULE = {2: (r'\Delta t &= \frac{S}{c_{0} \sqrt{1 / \Delta x_{\mathrm{min}}^{2} + 1 / '
                  r'\Delta y_{\mathrm{min}}^{2}}}'),
              3: r'\Delta t &= \frac{S}{c_{0} \sqrt{1 / \Delta x_{\mathrm{min}}^{2} + 1 / \Delta y_{\mathrm{min}}^{2} '
                 r'+ 1 / \Delta z_{\mathrm{min}}^{2}}}'}
_UPDATE_SYMBOLS = {
    2: ((r'n', 'time step number: E is known at the whole steps n, H half a step later (n + 1/2)'),
        (r'i, j', 'cell number along x and y; i + 1/2 is the face between cells i and i + 1'),
        (r'\Delta x, \Delta y', 'cell widths')),
    3: ((r'n', 'time step number: E is known at the whole steps n, H half a step later (n + 1/2)'),
        (r'\nabla_{h} \times', 'the curl written as differences of neighbouring values across one cell, e.g. (H_z '
                               'above - H_z below) / dy - (H_y in front - H_y behind) / dz for E_x'))}
_COMMON_UPDATE_SYMBOLS = (
    (r'c_{a}, c_{b}', 'update factors of each cell from its permittivity and conductivity (1 and dt / epsilon '
                      'without loss)'),
    (r'd_{a}, d_{b}', 'the same for H, from the permeability and the magnetic conductivity'),
    (r'\Delta t, S', 'time step and the time step factor setting (at most 1)'),
    (r'c_{0}', 'speed of light in vacuum'),
    (r'\Delta x_{\mathrm{min}}', 'smallest cell width along each axis'))
# core/sources.py inject (soft: +=) after update_e at t_half; harmonic.py header: every source adds +c J s(t)
_SOURCE_EQUATION = r'E^{n+1} &\leftarrow E^{n+1} + c_{b} \, J \, s(t^{n+1/2})'
_SOURCE_SYMBOLS = (
    (r'J', "the source's current density in the cell (spread over a few cells for a line, mode or off-grid source); "
           'a magnetic source adds to H the same way after the H update'),
    (r's(t)', 'its time signal: a short pulse or a steady wave'),
    (r'c_{b}', 'the update factor of the cell (dt / epsilon without loss), so the value acts as a current'))
_POLES_EQUATION = (r'\frac{\partial J}{\partial t} + \gamma J &= \varepsilon_{0} \omega_{p}^{2} E '
                   r'\qquad \text{(Drude)} \\'
                   r' \frac{\partial^{2} P}{\partial t^{2}} + \gamma \frac{\partial P}{\partial t} + \omega_{0}^{2} P '
                   r'&= \varepsilon_{0} \Delta\varepsilon \, \omega_{0}^{2} E \qquad \text{(Lorentz)} \\'
                   r' E^{n+1} &\leftarrow E^{n+1} - c_{b} \left( J^{n+1/2} + \frac{P^{n+1} - P^{n}}{\Delta t} \right)')
_POLES_SYMBOLS = (
    (r'J', 'current of the free electrons of a metal (Drude) [A/m^2]'),
    (r'P', 'polarisation of a resonant material (Lorentz) [C/m^2]'),
    (r'\omega_{p}', 'plasma frequency of the metal [rad/s]'),
    (r'\omega_{0}, \Delta\varepsilon', 'resonance frequency and strength of the Lorentz term'),
    (r'\gamma', 'damping rate [1/s]: sets the loss'),
    (r'c_{b}', 'the E update factor of the cell (fields step)'))
# solvers/fdtd_nonlinear (its notes above _correction_kernel): the implicit E correction of a nonlinear_medium cell
_NONLINEAR_EQUATION = (r'\varepsilon_{0} \varepsilon_{r} \frac{E^{n+1} - E^{n}}{\Delta t} + \frac{P(E^{n+1}) - '
                       r'P(E^{n})}{\Delta t} + g \bar{E} &= \nabla_{h} \times H^{n+1/2} \quad \text{(+ the linear '
                       r'terms)} \\ P(E) &= \varepsilon_{0} \left( \chi^{(2)} E + \chi^{(3)} E^{2} + '
                       r'\delta\varepsilon_{\mathrm{FC}} N \right) E, \qquad \chi^{(3)} = \frac{4}{3} \varepsilon_{0} '
                       r'c_{0} n_{2} n_{0}^{2}, \qquad \chi^{(2)} = 2 d_{\mathrm{eff}} \\ g &= c_{\mathrm{TPA}} '
                       r'\bar{E}^{2} + \sigma_{\mathrm{FC}} N, \qquad \bar{E} = \frac{E^{n+1} + E^{n}}{2} \\'
                       r' N^{n+1/2} &= \frac{N^{n-1/2} + \Delta t \, c_{\mathrm{TPA}} (E^{n})^{4} / (2 h \nu)}{1 + '
                       r'\Delta t / \tau}')
_NONLINEAR_SYMBOLS = (
    (r'P(E)', 'instantaneous nonlinear polarisation: frequency doubling (chi2), the Kerr effect (chi3) and the index '
              'change of the free carriers'),
    (r'n_{2}, n_{0}', 'Kerr index [m^2/W] and the linear index of the cell'),
    (r'c_{\mathrm{TPA}}', 'two-photon absorption: a conductivity growing with E^2, 2/3 beta (c0 eps0 n0)^2 from the '
                          'TPA coefficient beta'),
    (r'N, \tau', 'density of the free carriers two-photon absorption creates, and their lifetime'),
    (r'h \nu', 'photon energy at the pump wavelength: two absorbed photons make one carrier pair'),
    (r'\sigma_{\mathrm{FC}}, \delta\varepsilon_{\mathrm{FC}}', 'absorption and (negative) permittivity change per '
                                                                'carrier'),
    (r'E^{n+1}', 'the unknown: a cubic equation per cell, solved by three Newton steps from the old value'))
# hz: fdtd_nonlinear / fdtd_gain correct each in-plane E component from its own value on its own faces, with the face
# weight w = face_average of the region's cell mask
_HZ_MEDIA_SYMBOL = (r'E', 'with H_z out of the plane, each in-plane component is corrected on its own faces from its '
                          'own value (E_x^2 on the E_x faces, not E_x^2 + E_y^2): exact for a field along one axis, an '
                          'approximation dropping the cross terms when both components are present. A face half '
                          'inside the medium gets half its response')
# em3d nonlinear3d / gain3d: |E|^2 and the populations per cell, all three components together
_3D_MEDIA_SYMBOL = (r'E', 'in 3D all three components together: E^2 stands for E_x^2 + E_y^2 + E_z^2 in the middle of '
                          'a cell (each face adds half its value), and a face takes the response of its two cells by '
                          'their volumes. The levels and carriers belong to the cells. There is no chi2 term in 3D')
_3D_NONLINEAR_SOLVE = (r'E^{n+1}', 'the unknown: solved in two passes over the medium, each a Newton step per face')
# solvers/fdtd_gain (its notes above _polarization_update): four-level two-electron gain medium, the Lorentz pole form
# driven by the population difference, explicit rate equations from the old populations
_GAIN_EQUATION = (r'\frac{\partial^{2} P}{\partial t^{2}} + \gamma \frac{\partial P}{\partial t} + \omega_{a}^{2} P &= '
                  r'\kappa (N_{1} - N_{2}) E, \qquad \kappa = \frac{6 \pi \varepsilon_{0} c_{0}^{3}}{\omega_{a}^{2} '
                  r'\tau_{21}} \\ \frac{\partial N_{3}}{\partial t} &= W_{p} N_{0} - \frac{N_{3}}{\tau_{32}}, \qquad '
                  r'\frac{\partial N_{2}}{\partial t} = \frac{N_{3}}{\tau_{32}} - \frac{N_{2}}{\tau_{21}} + '
                  r'\frac{E}{h \nu_{a}} \frac{\partial P}{\partial t} \\ \frac{\partial N_{1}}{\partial t} &= '
                  r'\frac{N_{2}}{\tau_{21}} - \frac{N_{1}}{\tau_{10}} - \frac{E}{h \nu_{a}} \frac{\partial P}{\partial '
                  r't}, \qquad \frac{\partial N_{0}}{\partial t} = \frac{N_{1}}{\tau_{10}} - W_{p} N_{0} \\'
                  r' E^{n+1} &\leftarrow E^{n+1} - c_{b} \frac{P^{n+1} - P^{n}}{\Delta t}')
_GAIN_SYMBOLS = (
    (r'P', 'polarisation of the gain atoms [C/m^2], a resonance at the lasing transition'),
    (r'\omega_{a}, \gamma', 'angular frequency of the transition (from its wavelength) and its linewidth'),
    (r'N_{0} \ldots N_{3}', 'densities of the electrons in the four levels: the pump lifts 0 to 3, 3 drops fast to '
                            '2, light is amplified between 2 and 1, 1 drops fast to 0'),
    (r'N_{1} - N_{2}', 'population difference: positive absorbs like an ordinary material, negative (inversion) '
                       'amplifies'),
    (r'\tau_{32}, \tau_{21}, \tau_{10}', 'lifetimes of the transitions (tau_21 radiative: it sets the coupling '
                                         'kappa)'),
    (r'W_{p}', 'pump rate [1/s]'),
    (r'h \nu_{a}', 'photon energy of the transition: the work on P moves electrons between levels 1 and 2'),
    (r'c_{b}', 'the E update factor (fields step)'))
# CPML (boundaries.cpml_axis_profiles, _cpml_recursion): d = relative depth into the layer
CPML_EQUATION = (r'\frac{\partial F}{\partial x} &\to \frac{1}{\kappa} \frac{\partial F}{\partial x} + \psi, '
                 r'\qquad \psi^{n+1} = b \psi^{n} + a \frac{\partial F}{\partial x} \\'
                 r' \sigma &= \sigma_{\mathrm{max}} d^{m}, \quad \kappa = 1 + (\kappa_{\mathrm{max}} - 1) d^{m}, \quad '
                 r'\alpha = \alpha_{\mathrm{max}} (1 - d), \quad \sigma_{\mathrm{max}} = s \frac{m + 1}{150 \pi '
                 r'\Delta} \\'
                 r' b &= e^{-(\sigma / \kappa + \alpha) \Delta t / \varepsilon_{0}}, \quad '
                 r'a = \frac{\sigma (b - 1)}{\kappa (\sigma + \kappa \alpha)}')
CPML_SYMBOLS = (
    (r'F', 'any field component whose derivative across the layer is taken'),
    (r'\psi', 'memory of the layer: the part of the derivative the layer absorbs, kept per cell'),
    (r'd', 'depth into the layer: 0 at its inner edge, 1 at the outer edge'),
    (r'm', 'grading order: how steeply the absorption rises with depth'),
    (r'\sigma, \kappa, \alpha', 'absorption, stretch and low-frequency shift of the layer at that depth'),
    (r'\kappa_{\mathrm{max}}, \alpha_{\mathrm{max}}, s', 'the largest stretch, the shift at the inner edge (it '
                                                          'fades to 0 at the outer one) and the absorption scale '
                                                          '(settings)'),
    (r'\Delta', 'cell width in the layer'))
DFT_EQUATION = (r'\tilde{F}(\omega_{k}) &= \sum_{n} F^{n} \, e^{-j \omega_{k} t_{n}} \, m \Delta t '
                r'\qquad \text{(every } m \text{-th step)}')
DFT_SYMBOLS = (
    (r'\tilde{F}(\omega_{k})', 'complex field at the angular frequency omega_k: its amplitude and phase'),
    (r'F^{n}', 'the field value in a cell at step n, time t_n'),
    (r'e^{-j \omega_{k} t_{n}}', 'a phase that turns once per period of omega_k'),
    (r'm \Delta t', 'time between two added samples: m steps, few enough to miss no frequency the sources send'))
RESONANCE_EQUATION = (r's(t_{n}) &\approx \sum_{k} \mathrm{Re} \left( c_{k} \, e^{(j \omega_{k} - \gamma_{k}) t_{n}} '
                      r'\right), \qquad Q_{k} = \frac{\omega_{k}}{2 \gamma_{k}}')
RESONANCE_SYMBOLS = (
    (r's(t_{n})', 'the recorded probe signal'),
    (r'c_{k}', 'complex amplitude of resonance k'),
    (r'\omega_{k}, \gamma_{k}', 'its angular frequency [rad/s] and its decay rate [1/s]'),
    (r'Q_{k}', 'quality factor: 2 pi times the number of periods it rings before its energy falls by e'))
_NORMALISE_EQUATION = r'E(\omega_{k}) &= \frac{\tilde{E}(\omega_{k})}{\tilde{S}(\omega_{k})}'
_NORMALISE_SYMBOLS = (
    (r'\tilde{E}(\omega_{k})', 'the summed field of a cell at the study wavelength k (running Fourier transform)'),
    (r'\tilde{S}(\omega_{k})', 'the same sum over the source pulse itself: how strongly the pulse contains omega_k'),
    (r'E(\omega_{k})', 'the field a steady source of unit amplitude at that wavelength would give'))
# absorbed power (EM loss protocol, q_accum [J/m^3] over the window / its time): ohmic sigma (E^{n+1})^2 dt, not
# time-centred (fdtd_ez_2d_kernels q_accum_ohmic; em3d ohmic_loss_3d splits each face between its two cells); 2D poles
# in dissipation form at their update (fdtd_ez_2d_kernels _add_pole_dissipation_host: xbar = mean of the old and new
# J / dp), nonlinear media loss_scale g Ebar^2 (fdtd_nonlinear), gain media nothing (fdtd_gain books no loss); em3d
# poles the time-centred work J^{n+1/2} (E^n + E^{n+1}) / 2 (kernels3d pole_work_half); hz: all on the faces, each
# split between the two cells it separates
_ABSORBED_SUM = r'\bar{p} &= \frac{1}{T} \sum_{n} \left( \sigma \left( E^{n+1} \right)^{2}'
_ABSORBED_COMMON_SYMBOLS = (
    (r'\bar{p}', 'mean absorbed power per volume of a cell since the last read [W/m^3]'),
    (r'T, \Delta t', 'time since the last read, and the time step'),
    (r'\sigma', 'electric conductivity of the cell'),
    (r'E^{n+1}', 'the electric field after step n (not centred in time: a steady wave at omega counts about tan^2('
                 'omega dt / 2) too much, ~1 % at omega dt = 0.2)'))
_ABSORBED_POLES_2D = (r' + \frac{\gamma \bar{J}^{2}}{\varepsilon_{0} \omega_{p}^{2}} + \frac{\gamma \dot{P}^{2}}'
                      r'{\varepsilon_{0} \Delta\varepsilon \, \omega_{0}^{2}}')
_ABSORBED_POLES_2D_LINE = (r'\bar{J} &= \frac{J^{n+1/2} + J^{n-1/2}}{2}, \qquad \dot{P} = \frac{P^{n+1} - P^{n-1}}'
                           r'{2 \Delta t}')
_ABSORBED_POLES_2D_SYMBOLS = (
    (r'\bar{J}, \dot{P}', 'current of the Drude metal and rate of change of the Lorentz polarisation, both centred on '
                          'step n: only the part of their work the damping turns into heat is counted, not the energy '
                          'the material stores and gives back'),
    (r'\gamma, \omega_{p}', 'damping rate and plasma frequency of the Drude term'),
    (r'\omega_{0}, \Delta\varepsilon', 'resonance frequency and strength of the Lorentz term'),
    (r'J^{n+1/2}, P^{n+1}', 'the Drude current and the Lorentz polarisation of the steps'),
    (r'\varepsilon_{0}', 'permittivity of vacuum'))
_ABSORBED_NONLINEAR = r' + g \bar{E}^{2}'
_ABSORBED_NONLINEAR_LINE = (r'g &= c_{\mathrm{TPA}} \bar{E}^{2} + \sigma_{\mathrm{FC}} N, \qquad \bar{E} = '
                            r'\frac{E^{n} + E^{n+1}}{2}')
_ABSORBED_NONLINEAR_SYMBOLS = (
    (r'g', 'conductivity of two-photon and free-carrier absorption of a nonlinear medium (its own step)'),
    (r'c_{\mathrm{TPA}}, \sigma_{\mathrm{FC}}, N', 'two-photon absorption, absorption per carrier and carrier density'),
    (r'\bar{E}, E^{n}', 'the field centred on the step, from the field before it'))
_ABSORBED_POLES_3D = r' + J^{n+1/2} \cdot \frac{E^{n} + E^{n+1}}{2}'
_ABSORBED_POLES_3D_LINE = r'J^{n+1/2} &= \frac{P^{n+1} - P^{n}}{\Delta t} \quad \text{(Lorentz)}'
_ABSORBED_POLES_3D_SYMBOLS = (
    (r'J^{n+1/2}', 'current of the dispersive material (the Drude current, or the change of the Lorentz '
                   'polarisation P per step): its whole work on the field, stored energy included'),
    (r'E^{n}', 'the field before the step'))


def _absorbed_teaching(polarisation, poles, media) -> dict:
    """equation / symbols of the absorbed-power step (_ABSORBED_SUM notes): `polarisation` 'ez' / 'hz' / '3d', poles
    booked, media = the _MEDIA_TEXTS present ('nonlinear', 'gain')."""
    nonlinear = 'nonlinear' in media
    pole_term, pole_line, pole_symbols = (
        (_ABSORBED_POLES_3D, _ABSORBED_POLES_3D_LINE, _ABSORBED_POLES_3D_SYMBOLS) if polarisation == '3d' else
        (_ABSORBED_POLES_2D, _ABSORBED_POLES_2D_LINE, _ABSORBED_POLES_2D_SYMBOLS))
    if nonlinear:   # its symbols explain E^n too
        pole_symbols = tuple(entry for entry in pole_symbols if entry[0] != r'E^{n}')
    terms = (pole_term if poles else '') + (_ABSORBED_NONLINEAR if nonlinear else '')
    lines = [pole_line] * bool(poles) + [_ABSORBED_NONLINEAR_LINE] * nonlinear
    symbols = (pole_symbols if poles else ()) + (_ABSORBED_NONLINEAR_SYMBOLS if nonlinear else ())
    equation = r' \\ '.join([_ABSORBED_SUM + terms + r' \right) \Delta t'] + lines)
    return dict(equation=equation, symbols=_ABSORBED_COMMON_SYMBOLS + symbols)


def _polarisation(context, three_d) -> str:
    """'ez', 'hz' or '3d': which field set the engine steps (the 2D polarisation from the physics type)."""
    if three_d:
        return '3d'
    return 'hz' if str(getattr(context.physics_spec, 'type', '')).endswith('_hz') else 'ez'


def fdtd_solve_method(context, settings_values, mesh, *, study_values, step_item, coefficients_text,
                      traces=((), ()), absorption=('', ''), harmonic='', poles=False, bloch=False) -> SolveMethod:
    """SolveMethod of an FDTD physics in its study (time_dependent: the time loop; frequency_domain: the pulse) over
    the labels its estimator books: study_values = the resolved study settings, step_item = the recipe's step item,
    coefficients_text = what the build computes per cell (completing 'The build ...'), traces = point_trace_items'
    (run, host) labels (host: the times, then one resonance analysis), absorption = (last window run item, transfer
    transient item) while absorption is tracked, harmonic = the accumulators' run item, poles / bloch: dispersive
    poles booked / a Bloch phase stepping a second field set."""
    three_d = getattr(mesh, 'dz_cells', None) is not None   # MeshEstimate: None in 2D
    polarisation = _polarisation(context, three_d)
    shape = (int(mesh.nx), int(mesh.ny)) + ((int(mesh.nz),) if three_d else ())
    cells = int(mesh.n_cells)
    dt = float(mesh.dt) if mesh.dt else 0.0
    pulsed = context.spec.study.type == FREQUENCY_DOMAIN_STUDY
    wavelengths = _study_wavelengths(context) if pulsed else ()
    features = _enabled_features(context)
    sources = _labels([pair for pair in features if drives_pulse(*pair)], lambda feature_type: True)
    recorders = _labels([pair for pair in features if not drives_pulse(*pair)],
                        lambda feature_type: feature_type.category in ('probe', 'monitor'))
    # the spectrum monitors (a resonance finder keeps a time trace instead: the resonances step)
    monitors = _labels(features, lambda feature_type: feature_type.category == 'monitor'
                       and feature_type.name != RESONANCE_FEATURE)
    media = sorted({_MEDIA_TEXTS[feature.type] for feature, _ in features if feature.type in _MEDIA_TEXTS})
    face_labels = FACE_LABELS_3D if three_d else FACE_LABELS
    absorbing = {face: int(cells_) for face, cells_ in mesh.npml_sides.items()
                 if cells_ and settings_values.get(f'bc_{face}') == 'cpml'}
    trace_run, trace_host = (tuple(labels) for labels in traces)

    steps = [_fields_step(pulsed, study_values, step_item, cells, dt, float(mesh.dx_min),
                          float(settings_values.get('courant_factor') or 0.0), bloch, polarisation)]
    if sources:
        steps.append(MethodStep(
            'sources', 'Add the sources',
            f'Every step each source adds a value to the field it drives, right after that field is updated, taken '
            f'at the middle time of that update: {sources}. The field there stays free (a soft source), so waves '
            'pass through the source. The build sets the value from the current asked for.'
            + (' They all send the same short pulse.' if pulsed else '')
            + (' Here the ports take turns: one pulse per port, each from fields set back to zero, until it has died '
               'out.' if context.spec.study.type == PORT_SWEEP_STUDY else ''),
            equation=_SOURCE_EQUATION, symbols=_SOURCE_SYMBOLS))
    if poles or media:
        corrected = ' and '.join(media + ['dispersive'] * bool(poles))
        steps.append(MethodStep(
            'materials',
            'Let the materials respond to the field' + (' (Drude, Lorentz)' if poles else ''),
            f'In the cells of the {corrected} materials the response of the material (a current or a polarisation) '
            'is stepped with the field and corrects the electric field there.'
            + (' Each kind of response is one small equation of its own per cell.' if poles else ''),
            terms=('drude_lorentz',) if poles else (),
            equation=r' \\ '.join(([_POLES_EQUATION] if poles else [])
                                  + ([_NONLINEAR_EQUATION] if 'nonlinear' in media else [])
                                  + ([_GAIN_EQUATION] if 'gain' in media else [])),
            symbols=((_POLES_SYMBOLS if poles else ())
                     + ((*_NONLINEAR_SYMBOLS[:-1], _3D_NONLINEAR_SOLVE if three_d else _NONLINEAR_SYMBOLS[-1])
                        if 'nonlinear' in media else ())
                     + (_GAIN_SYMBOLS if 'gain' in media else ())
                     + ((_HZ_MEDIA_SYMBOL,) if media and polarisation == 'hz' else
                        (_3D_MEDIA_SYMBOL,) if media and three_d else ())),
            diagram=_poles_diagram(context) if poles else ''))
    if absorbing:
        thinnest, thickest = min(absorbing.values()), max(absorbing.values())
        thickness = f'{thinnest}-cell' if thinnest == thickest else f'{thinnest} to {thickest} cell'
        faces = ', '.join(face_labels.get(face, face).lower() for face in absorbing)
        order = int(settings_values.get('pml_order') or 3)
        steps.append(MethodStep(
            'layers', 'Absorb the outgoing waves (perfectly matched layer)',
            f'In the {thickness} layers outside the {faces} the fields are damped as they update, more strongly the '
            'deeper they go, so waves leave the model without reflecting.',
            terms=('pml',), equation=CPML_EQUATION, symbols=CPML_SYMBOLS,
            diagram=f'pml:cells={thickest},order={order}'))
    if pulsed:
        # harmonic_fdtd.HarmonicAccumulator: a window DFTMonitor (the absorbing layers left out, as the estimators book)
        steps.append(_accumulate_step(harmonic, wavelengths, math.prod(mesh.window_axis_cells)))
    if recorders or trace_run or trace_host[:1]:
        steps.append(MethodStep(
            'record', 'Record the probes and monitors',
            f'After each step these take their values: {recorders or "the probes"}. A probe or a resonance finder '
            'keeps the field over time'
            + (', a monitor adds it to its spectra at its wavelengths.' if monitors else '.'),
            terms=('dft',) if recorders else (),
            creates=trace_run + trace_host[:1],
            equation=DFT_EQUATION if monitors else '', symbols=DFT_SYMBOLS if monitors else ()))
    window, transfer = absorption
    if window or transfer:
        steps.append(MethodStep(
            'absorbed', 'Sum the absorbed energy',
            'Every step adds the energy the field leaves in the lossy cells. A coupling or result reads it as the mean '
            'absorbed power since its last read.'
            + (' With H_z out of the plane the electric losses sit on the faces between cells, each shared by its two '
               'cells.' if polarisation == 'hz' else '')
            + (' The energy a gain medium exchanges with the field is not counted.' if 'gain' in media else ''),
            creates=tuple(label for label in (window,) if label)
            + tuple(HeldObject(label, until='absorbed') for label in (transfer,) if label),
            **_absorbed_teaching(polarisation, poles, media)))
    if pulsed:
        steps.append(MethodStep(
            'normalise', 'Divide by the spectrum of the pulse',
            f'When the pulse has died out, each of the {len(wavelengths) or "study"} wavelength maps is divided by the '
            "pulse's own spectrum there: the field of a steady source at that wavelength, as a frequency-domain solve "
            'gives it. Each wavelength becomes one snapshot without another run.',
            equation=_NORMALISE_EQUATION, symbols=_NORMALISE_SYMBOLS))
    if trace_host[1:]:
        steps.append(MethodStep(
            'resonances', 'Find the resonances in the probe signals (harmonic inversion)',
            'After the run each resonance monitor fits its recorded signal by a few decaying oscillations: their '
            'frequencies and Q factors.',
            terms=('harmonic_inversion',),
            creates=tuple(HeldObject(label, until='resonances') for label in trace_host[1:]),
            equation=RESONANCE_EQUATION, symbols=RESONANCE_SYMBOLS))
    size = ' x '.join(str(count) for count in shape)
    set_up = (f'The fields sit on the {size} = {cells:,} cells, absorbing layers included. The build '
              f'{coefficients_text}, checks that the time step is stable in every cell and calibrates the sources: '
              'nothing is solved, the study only steps.')
    return SolveMethod(tuple(steps), set_up=set_up, equation=_MAXWELL[polarisation],
                       symbols=_FIELD_SYMBOLS[polarisation] + _MATERIAL_SYMBOLS,
                       diagram=f'yee_cell:pol={polarisation}')


def _fields_step(pulsed, study_values, step_item, cells, dt, dx_min, courant_factor, bloch, polarisation) -> MethodStep:
    """The Yee update step: how many steps of what size and why that size; the pulse's stop rule in a frequency_domain
    study."""
    # core/grid.courant_time_step: dt = S / (c0 sqrt(1/dx^2 + 1/dy^2 (+ 1/dz^2))), c0 dt = S dx / sqrt(2) on squares
    times = f', times {courant_factor:.3g}' if 0.0 < courant_factor < 1.0 else ''
    square = '1/√3 of a cube' if polarisation == '3d' else '1/√2 of a square cell'
    limit = (f'the longest stable step{times}: light moves {C0 * dt / dx_min:.2f} of the smallest cell '
             f'({_length_text(dx_min)}) per step, since the stable limit is {square} per step' if dt and dx_min else
             f'the longest stable step on the smallest cells ({_length_text(dx_min)}){times}: light moves at most '
             f'{square} per step')
    update = ('Each step updates the magnetic field from the electric field around it, then the electric field from '
              f'the magnetic field, in all {cells:,} cells: each new value needs only its neighbours.')
    if bloch:
        update += ' With the Bloch phase a second, imaginary copy of the fields is updated too.'
    terms = ('yee', 'courant') + (('bloch',) if bloch else ())
    dimension = 3 if polarisation == '3d' else 2
    teaching = dict(equation=(rf'{_UPDATES[polarisation]} \\ {_COEFFICIENTS[polarisation]} \\ '
                              rf'{_STEP_RULE[dimension]}'),
                    symbols=_UPDATE_SYMBOLS[dimension] + _COMMON_UPDATE_SYMBOLS + _COEFFICIENT_SYMBOLS[polarisation],
                    diagram='leapfrog' + (f':dt={dt:.4g}' if dt else ''))
    if pulsed:
        max_duration = _number(study_values.get('max_duration'))
        shutoff = _number(study_values.get('auto_shutoff'))
        stop = (f' It stops when the field energy has fallen to {shutoff:.0e} of its peak after the sources end'
                if shutoff else ' It stops when the field has died out')
        if max_duration and dt:
            stop += (f', at the latest after {_time_text(max_duration)} '
                     f'({math.ceil(max_duration / dt - 1e-9):,} steps)')
        return MethodStep(
            'fields', 'Send one short pulse through the model (Yee leap-frog)',
            f'The fields advance in steps of {_time_text(dt)}, {limit}.{stop}. {update}',
            terms=terms, work=(step_item,), **teaching)
    duration = _number(study_values.get('duration'))
    count = (f'The {_time_text(duration)} are covered in {int(round(duration / dt)):,} steps of {_time_text(dt)}'
             if duration and dt else f'Steps of {_time_text(dt)}' if dt else 'Steps')
    return MethodStep('fields', 'Advance the fields by one time step (Yee leap-frog)', f'{count}: {limit}. {update}',
                      terms=terms, work=(step_item,), **teaching)


def _accumulate_step(harmonic, wavelengths, cells) -> MethodStep:
    """The harmonic accumulators' step of a frequency_domain study (harmonic_fdtd.HarmonicAccumulator) over the
    `cells` of the physical window."""
    count = len(wavelengths)
    band = (f', {_length_text(min(wavelengths))} to {_length_text(max(wavelengths))}' if count > 1
            else f' at {_length_text(wavelengths[0])}' if count else '')
    return MethodStep(
        'accumulate', 'Collect the field at each wavelength (running Fourier transform)',
        f'Every few steps the field of each of the {int(cells):,} cells of the window (the absorbing layers left out) '
        f"is added into one complex map per study wavelength ({count or 'every'} wavelength"
        f"{'s' if count != 1 else ''}{band}).",
        terms=('dft',), creates=(harmonic,) if harmonic else (), equation=DFT_EQUATION, symbols=DFT_SYMBOLS,
        diagram=f'dft_phasor:count={count}' if count else 'dft_phasor')


def _poles_diagram(context) -> str:
    """dispersion_poles spec with the kinds of pole the model's material regions carry (MemoryContext
    material_regions, as the estimators count the pole buffers)."""
    regions = tuple(getattr(context, 'material_regions', ()) or ())
    drude = int(any(region.poles_on('drude', 'xyz') for region in regions))
    lorentz = int(any(region.poles_on('lorentz', 'xyz') for region in regions))
    return f'dispersion_poles:drude={drude},lorentz={lorentz}' if drude or lorentz else 'dispersion_poles'


def _study_wavelengths(context) -> tuple:
    """Solved wavelengths [m] of the frequency_domain study (() when they do not resolve: validate reports)."""
    from .definition_common import _study_wavelengths as solved_wavelengths
    try:
        return tuple(solved_wavelengths(context.spec, context.parameters, context.registry))
    except (KeyError, ValueError, TypeError):
        return ()


def _enabled_features(context) -> list:
    """[(FeatureSpec, FeatureType)] of the physics' enabled features its type knows (validate reports the others)."""
    try:
        known = {feature_type.name: feature_type
                 for feature_type in context.registry.physics_type(context.physics_spec.type).features}
    except KeyError:
        return []
    return [(feature, known[feature.type]) for feature in context.physics_spec.features
            if feature.enabled and feature.type in known]


def _labels(features, wanted) -> str:
    """The GUI labels of the features whose type passes `wanted`, lower case, each once with its count."""
    counts = {}
    for _, feature_type in features:
        if wanted(feature_type):
            label = (feature_type.label or feature_type.name).lower()
            counts[label] = counts.get(label, 0) + 1
    return ', '.join(f'{count} x {label}' if count > 1 else label for label, count in counts.items())


def _number(value) -> float:
    """A resolved study value as a float (0 when missing or not numeric)."""
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else 0.0


def _time_text(seconds) -> str:
    """A duration in ps / fs / as (3 significant digits)."""
    for scale, unit in ((1e-9, 'ns'), (1e-12, 'ps'), (1e-15, 'fs')):
        if seconds >= scale:
            return f'{seconds / scale:.3g} {unit}'
    return f'{seconds / 1e-18:.3g} as'


def _length_text(metres) -> str:
    """A length in mm / um / nm (3 significant digits)."""
    for scale, unit in ((1e-3, 'mm'), (1e-6, 'um'), (1e-9, 'nm')):
        if metres >= scale:
            return f'{metres / scale:.3g} {unit}'
    return f'{metres / 1e-12:.3g} pm'
