# open_sol

GPU (cupy) and CPU 1D / 2D / 3D multiphysics: FDTD and FDFD electromagnetics (E_z and H_z polarisations, body of
revolution, conical incidence, 3D FDTD, nonlinear frequency domain), 3D frequency-domain electromagnetics by finite
elements (tetrahedra) or finite differences (Yee grid, resonances), eigenmode expansion,
waveguide cross-section modes, heat conduction (planar, axisymmetric, polar / spherical, 3D), electric currents /
electrostatics, magnetostatics (2D, 3D) and AC magnetic fields, semiconductor drift-diffusion, solid mechanics (2D,
3D), elastic waves and laminar flow, and their couplings (Joule heating, thermo-optic, Pockels, strain-optic,
photoacoustic, induction heating, convection, ...), plus spontaneous Brillouin scattering spectra of a focused
beam (FDFD optics driving a solid's thermal vibrations, planar or axisymmetric confocal). Studies: stationary, time
dependent, frequency domain, frequency response, mode analysis, eigenfrequency, optimization, parameter sweeps and
mesh refinement. Meshes: graded tensor grids, and FEM on triangles / tetrahedra for the physics that declare them.
Quantum noise: the `quantum_noise` study treats the fluctuations of the solved optical and mechanical modes as
Gaussian quantum noise (linearised, no non-Gaussian states): laser cooling, readout at the standard quantum limit,
feedback cooling, squeezed light and loss budgets; its numerics are the host numpy package `open_sol.quantum`, which
scripts can also call on hand-entered numbers (`examples/multiphysics/quantum_lumped_modes.py`).
Thin films: `open_sol.thin_film` is a transfer-matrix solver of planar multilayer stacks (coatings, Bragg mirrors,
thick substrates as incoherent layers) for scripts: reflection, transmission and absorption per layer at any angle and
polarisation, field profiles, ellipsometric psi / Delta and group delay, with library-material indices.
Quantum wells: `open_sol.quantum_well` computes the subbands and the TE / TM gain, spontaneous emission and
linewidth-enhancement factor of strained InGaAsP / InGaAs / InP and InGaAs / AlGaAs wells from a layer stack, for
scripts; the drift-diffusion feature `quantum_well` uses it in model files and the GUI (energy levels, gain spectrum,
LEDs, amplifiers and lasers; `examples/semiconductor/quantum_well_laser.json`).
Lasers: `open_sol.laser` turns such a gain map (or plain numbers) into a laser diode for scripts: light-current curve,
modulation bandwidth, noise and linewidth, transients with chirp from rate equations, and a travelling-wave model of
Fabry-Perot and distributed-feedback lasers and optical amplifiers.
Short pulses in fibres and waveguides: `open_sol.circuit.NonlinearGuide` (scripts, CPU) propagates pulses with
dispersion of any order or from a table, Kerr effect, delayed Raman response, self-steepening, two-photon absorption
with its carriers, and shot noise, up to supercontinuum; `propagate_second_harmonic` couples pump and second-harmonic
pulses with walk-off and poling.
Optical links: `open_sol.photonic_link` runs a bit pattern through a transmitter, fibre and receiver in the time domain,
for scripts: a laser waveform or continuous-wave source, phase, Mach-Zehnder and microring modulators with voltage laws
from a simulation, any S-parameter block, a photodetector with its noise, then eye diagram and bit error rate (two or
four levels; estimated and counted). Travelling-wave electrodes: impedance, index and loss of the microwave line from the
solved cross-section, junction loading, electro-optic response and bandwidth, and the same response in the eye.
`phase_section_verilog_a`, `electrode_section_verilog_a`, `ring_modulator_verilog_a`, `photodiode_verilog_a` and
`coupler_verilog_a` write the parts as Verilog-A modules for a circuit simulator.
Photonic circuits: a JSON file of lasers, modulators, guides, couplers, rings, reflectors, S-parameter files and
receivers with their connections, run by `api.run_circuit` or `python -m open_sol circuit FILE` as a spectrum (S matrix
over wavelength) or as a data link (waveforms, eye diagrams, bit errors) with light in both directions and every reflection
between the parts. One mode and one polarisation per port. Light that comes back to a laser is reported or, on request,
acts on it by rate equations with feedback (shift, power, instability).
`api.run_circuit_variation` (`circuit FILE --variation`) runs random chips and corners: process parameters
vary alike on a chip, correlated over distance and from part to part; it reports spread, yield, sensitivities and
spectra between percentiles. Parts follow the chip temperature and heaters, with heat between them from given thermal
resistances or through the substrate; `api.tune_circuit_heaters` finds the heater powers for wanted phases and
resonances.
Layout cells: `api.simulate_cell` takes a gdsfactory, kfactory or KLayout cell from memory with a process stack, puts a
mode port at every layout port of a 3D FDTD model and returns the complete S matrix, referred to the layout ports.
Electrical circuits: an `external_circuit` feature couples a SPICE-like netlist (R L C K V I E F G H, diodes,
switches, MOSFETs, BJTs, JFETs with `.model` cards, ideal transmission lines, `.param`, `.subckt`, `IC=`, DC / AC /
SIN / PWL / PULSE / PWM sources) to the coils and terminals of the magnetic and electric-current physics: AC phasors,
the DC operating point, or transient steps (backward Euler / BDF2, optionally adaptive) that land on every
waveform corner and switching event, with `circuit_probe` features recording node voltages and element currents as
time series for derived values; the netlist help of the feature gives the grammar. Matrix features (inductance /
impedance, capacitance / conductance / admittance) export the field device as a SPICE `.subckt`, and
`open_sol.core.circuit_transient` (operating point, AC sweep, adaptive BE / BDF2 / TR-BDF2 transient) runs netlists
without a field from scripts. Models are JSON files (ModelSpec) that a GUI, a headless API and a CLI all read; scripts
can also drive the solvers directly.

## Install

Step-by-step conda setup (separate environment, optional cupy / GPU): `INSTALL.md`. In short:

- Python 3.12 (3.11 works, PARDISO is harder to install there: `INSTALL.md` step 1). For the GPU backend an NVIDIA
  GPU with a CUDA toolkit / driver and cupy, whose wheel is CUDA-specific: `pip install cupy-cuda12x` (CUDA 12) or `cupy-cuda11x`. Without cupy open_sol and the GUI still
  start: Solvers 'Run on' Automatic then picks the processor (CPU backend), and the physics types without a CPU
  backend are greyed out / refused by validation.
- From the repository root: `pip install -e .` (extras: `cuda12` / `cuda11` = cupy, `gui` = PySide6 +
  pyqtgraph for the Qt GUI only (the browser GUI needs neither), `cudss` = nvmath-python for the cuDSS sparse direct solver on the GPU, which some 3D FEM examples and
  self-tests need, `mumps` = python-mumps and `pardiso` = pydiso for the multicore MUMPS / Intel MKL PARDISO sparse
  direct solvers on the processor). numpy, scipy and matplotlib are always installed. Install editable (`-e`): the
  GUIs' Examples menu reads `examples/` beside the package.
- MUMPS and PARDISO are optional host back ends of the direct and eigen solvers (`sparse_direct` back_end /
  `arpack_shift_invert` factorization `mumps`, `pardiso`, each also `_mixed`), chosen per solver node on both backends;
  Automatic takes PARDISO, or MUMPS where PARDISO is not installed, on the CPU backend for 3D models from 5 000 unknowns
  and for large 2D ones. python-mumps (BSD wrapper of the CeCILL-C MUMPS
  library) is best installed from conda-forge; pydiso (MIT wrapper of Intel oneMKL, Intel Simplified Software License)
  runs on x86-64 only. Neither is bundled or required (`INSTALL.md` step 7b).
- Without installing, run everything from the repository root (`python -m open_sol ...`); the example scripts put
  the root on `sys.path` themselves.
- scipy is required: the CPU backend, the host direct solvers (Automatic `sparse_direct` = SuperLU for FDFD, NLFD,
  drift-diffusion, magnetic AC), the eigensolvers (modes, eigenfrequencies) and the slab-mode solver of mode ports
  use it.
- Check the install: `python -m open_sol selftest examples_validate` (CPU, about 10 s), or `python -m open_sol selftest`
  for the quick analytic validation cases (GPU, minutes; `--heavy` the slow ones, `--examples` the analytic examples,
  `--all` everything: every case, then the examples, each on its own backend). This checks the program itself, not your
  model: that is `python -m open_sol check MODEL`.

## Quickstarts

GUI in the browser: `python -m open_sol.web [model.json]` starts a local server, prints its URL and opens the
browser (`--no-browser`: the URL only; `--port N`: a fixed port, default a free one; `--host`: the address to listen
on, default 127.0.0.1). It needs no extra package. The server listens on 127.0.0.1 only and refuses requests whose
Host / Origin is not that address or a non-JSON POST (another web page cannot drive it); `--host 0.0.0.0` lets anyone
who reaches the machine open, save and run files as you. On a remote GPU machine keep the default and tunnel:
`python -m open_sol.web --port 8765 --no-browser` there, `ssh -L 8765:127.0.0.1:8765 <host>` locally, then open
http://localhost:8765/. One server process is one window (one model, one GPU worker); File > New window starts
another on a free port (tunnel that port too). The Qt GUI (`python -m open_sol.gui`, needs the `gui` extra) is being
retired; the browser GUI imports its recent files, last folder and plot styles once (Linux; see `INSTALL.md`).

1. Load an example, check, run (headless, the path for agents; the same as `examples/headless_run.py`):

   ```
   python -c "from open_sol import api; api.save(api.load('examples/em/dielectric_scattering.json'), 'cylinder.json')"
   python -m open_sol check cylinder.json          # CPU: issues, mesh, step estimate -> cylinder_out/check.json
   python -m open_sol run cylinder.json --figures  # GPU -> cylinder_out/summary.json, log.txt, results.npz, figures/
   python -m open_sol run cylinder.json --html     # also a web page of the whole run, cylinder_out/cylinder_page.html
   python -m open_sol show cylinder_out            # summary of a results directory
   python -m open_sol show cylinder_out --html --what em.ez   # a web page of any field the run saved
   ```

   The web page is one self-contained file (no server, works offline): the model's description, warnings, the field to
   turn, colour and play (of a sweep for every value), the curves, and the derived values with references and limits.
   `show DIR --html` writes it for a saved run. For an eigenfrequency study of a solid, beam, frame (bridges, towers),
   plate or shell it animates the vibration modes:
   `python -m open_sol run examples/mechanics/truss_bridge_modes.json --html`.

   `python -m open_sol describe` lists every topic in one line; `describe <type>` documents one physics,
   feature or study type (a long one by one line per part; `--full`: all of it), `describe vortex trap light` searches
   for words, `describe examples` lists the example models, the ones to start
   from first, and `describe examples superfluid` searches in them. Exit codes: 0 ok, 1 model / run failure,
   2 usage, 3 too little free memory (a later try can pass).

2. A multiphysics example: a thermo-optic phase shifter (electric currents + heat + FDFD, stationary). A glass strip is
   its own resistive heater, and its temperature shifts the phase of the light that runs through it:

   ```python
   from open_sol import api
   spec = api.load('examples/multiphysics/analytic_thermo_optic_phase_shifter.json')
   with api.run(spec, out_dir='shifter_out') as results:
       print(results.status, results.summary()['derived'])   # dT_max, P_joule, phi_down, ...
       print(results.result('em.down')['series']['fraction_positive'])   # xy result: series by name
   ```

   A run that fails raises an `api.RunError` with `.errors` and `.results`; with `out_dir` its report is written first.
   A sweep with some failed values or a run stopped by `max_wall_time` returns: look at `results.status` and
   `results.warnings`. `raise_on_failure=True` raises for failed sweep values too, `False` returns a failed run with
   `out_dir` as well. `api.run` and `api.check` also take the model as a plain dict in the form of the model file, or
   its path:

   ```python
   import json
   model = json.load(open('cylinder.json'))
   model['study']['settings']['duration'] = 60e-15
   print(api.check(model)['issues'])
   api.run(model, out_dir='cylinder_short').close()
   ```

3. A Simulation script (EM only, no model file):

   ```python
   from open_sol import Simulation
   sim = Simulation(size_x=6e-6, size_y=3e-6, dx=25e-9, npml=15, boundaries='periodic_y')
   sim.add_dielectric_rectangle(2.75e-6, 0, 3.25e-6, 3e-6, eps_r=2.25)
   # axis 'y' = a line along y at x = position (sources and flux monitors alike)
   sim.add_line_source(axis='y', position=1.2e-6, wavelength=600e-9, bandwidth=0.8, waveform='gaussian')
   flux = sim.add_flux_monitor(axis='y', position=4.5e-6, span=(0, 3e-6), wavelengths=[500e-9, 600e-9])
   sim.run(duration=80e-15)
   print(flux.flux())   # a.u., > 0 toward +x: divide by an empty-domain run for transmission
   ```



## Which API when

| Need | Use |
|---|---|
| Build, check and run models without Python state; agents | CLI `python -m open_sol describe / check / run / show / selftest` |
| The same from Python, results as arrays | `open_sol.api`: `load` / `save`, `check`, `run` -> `Results` (parameter sweeps: `examples/multiphysics/tfln_ring_thermo_optic.py`) |
| Design rules of a layout file (width, gap, separation, enclosure, area, corner angle) | `open_sol.api`: `check_layout`; CLI `check-layout` |
| S-parameters of a KLayout / gdsfactory cell | `open_sol.api`: `simulate_cell` (`layout_cell_model`: its model) |
| Photonic circuits: spectrum, or data link with reflections | `open_sol.api`: `run_circuit`, `run_circuit_variation` (Monte Carlo, corners, yield), `tune_circuit_heaters`, `check_circuit`, `photonic_component_catalogue`; CLI `circuit` |
| Fast approximate model of a parameter study: yield, sensitivity, optimum | `open_sol.api`: `Results.surrogate`, `fit_surrogate`, `save_surrogate` / `load_surrogate` |
| Best parameters of a model in few runs (Bayesian optimisation) | `open_sol.api`: `optimize_parameters` |
| The same for a Python function, which may combine several models | `open_sol.api`: `optimize_function`, `SurrogateSearch` |
| Custom loops over a built model (solver steps the studies do not offer) | `open_sol.build(spec)` -> Session (`physics`, `runner.couplings`, `field`, `derived_values`) |
| EM scripts without a model file, direct solver access | `open_sol.Simulation` (quickstart 3) |
| Interactive editing and plots | `python -m open_sol.web` (browser; `python -m open_sol.gui`: the Qt GUI being retired) |

Never run `api.run` and the GUI's worker in one process: both use the GPU on their own thread.

## Links

- The reference (types, settings, result kinds, file formats): `python -m open_sol describe`,
  `describe TOPIC`, or `describe` and words to search for. It is generated from the code and not in the repository: to
  read on GitHub without running anything, see the help texts in `open_sol/physics/*/definition*.py` and the models in
  `examples/`. `python -m open_sol describe --update-reference` writes it as a file, `open_sol/api_reference.md` (over
  4 MB).
- `examples/README.md`: example scripts and GUI model files.
- `structure_conventions.md`: code structure, conventions and gotchas for developers.
