# Installing open_sol

The steps below assume conda (Anaconda, Miniconda or Miniforge) is installed; without conda see
[Without conda: pip](#without-conda-pip). They make a separate environment
called `open_sol`, install the packages, install open_sol from the repository, and check that it works.

Run the commands in an **Anaconda Prompt** (Windows) or a terminal with conda on the PATH (Linux / macOS).

## Which packages

| Level | Packages | What it means |
|---|---|---|
| Essential | numpy, scipy, matplotlib, threadpoolctl (+ PySide6, pyqtgraph for the Qt GUI only; the browser GUI needs neither) | open_sol does not run without them; scipy holds the CPU backend and the host direct solvers (SuperLU, ARPACK), there is no fallback; threadpoolctl lets open_sol set the BLAS threads itself (host SuperLU runs about 3 times slower without it) |
| Preferred | numba and pydiso (CPU, pydiso on Intel / AMD 64-bit only; python-mumps on ARM and macOS instead); cupy and nvmath-python (NVIDIA GPU) | used on their own once installed (Automatic solvers pick them, nothing to set: PARDISO, else MUMPS, on the CPU for 3D models of about 5 000 unknowns or more and large 2D ones: step 7b); without them the same models run, slower or on the CPU only |
| Optional | python-mumps beside pydiso, gmsh, psutil | used only where a solver node or mesh setting selects them (MUMPS, gmsh; on a Linux server gmsh also needs system libraries: 7a); psutil only refines a RAM reading |

Install the essential packages (step 2), then the preferred ones your machine can use (step 3, step 6, pydiso in
step 7b), and an optional one only when a model asks for it (step 7).

## 1. Create the environment

Make an environment with Python 3.12 and activate it.

```bash
conda create -n open_sol -c conda-forge python=3.12
```

```bash
conda activate open_sol
```

Activate it again (`conda activate open_sol`) in every new prompt before you use open_sol.

**Which Python version.** open_sol needs 3.11 or newer. 3.12 is recommended, because the current pydiso (PARDISO, the
fast processor solver of step 7b) exists for it from pip and from conda-forge. Everything else works on 3.11 too, only
the two solver packages of step 7b are harder to get there:

- pydiso: pip has no ready-made package for 3.11 (`pip install pydiso` tries to build an old one and fails), and
  conda-forge has only the older 0.2.0. A short trial of 0.2.0 on Linux solved correctly; open_sol is otherwise tested
  with 0.3.1.
- python-mumps: from conda-forge only, pip needs 3.12 or newer.

An environment you already have with 3.11 keeps working. For the current PARDISO make a new one with 3.12 (another name
after `-n`) and repeat the steps there.

## 2. Essential packages

numpy, scipy, matplotlib and threadpoolctl are required (scipy runs the CPU backend, the host direct solvers for FDFD,
modes, eigenfrequencies, drift-diffusion and magnetic AC, and many self-tests; there is no scipy-less fallback).
threadpoolctl lets open_sol hold the BLAS threads of the SuperLU factorisations at one, which made them about 3 times
faster on a 24-thread machine; nothing needs setting. PySide6 and pyqtgraph run only the Qt GUI (`python -m
open_sol.gui`, being retired); the browser GUI (`python -m open_sol.web`), the CLI and the Python API need neither.

```bash
conda install -c conda-forge numpy scipy matplotlib threadpoolctl
```

For the Qt GUI also `conda install -c conda-forge pyside6 pyqtgraph`.

## 3. Preferred on every machine: numba

numba compiles the CPU-backend kernels (the time steppers' field updates, CPML, losses); open_sol uses it when it
imports, and without it the same kernels run as numpy twins, which give the same results more slowly. Set
`OPEN_SOL_CPU_KERNELS=numpy` to switch it off.

```bash
conda install -c conda-forge numba
```

## 4. Install open_sol

Go to the repository root (the folder holding `pyproject.toml`) and install it in editable mode. Editable (`-e`)
means changes to the code take effect without reinstalling, and the GUI's Examples menu can find `examples/` beside
the package. `--no-deps` stops pip from replacing the conda packages installed above.

```bash
cd path/to/open_sol
```

```bash
pip install -e . --no-deps
```

Installing is optional: you can also run everything from the repository root with `python -m open_sol ...`.

## 5. Check the installation

A CPU check of about 10 seconds: the package imports, and every model in `examples/` loads and validates:

```bash
python -m open_sol selftest examples_validate
```

Start the GUI in the browser (a local server; it prints its URL and opens the browser):

```bash
python -m open_sol.web
```

Options: a model file to open, `--no-browser` (print the URL only), `--port N` (default: a free port), `--host`
(default 127.0.0.1: only this machine reaches it; the server also refuses requests whose Host / Origin header is not
that address and POSTs that are not JSON, so another web page cannot drive it; any other address lets everyone who
reaches the machine open, save and run files as you). On a remote GPU machine keep the default and tunnel the port:

```bash
python -m open_sol.web --port 8765 --no-browser     # on the GPU machine
ssh -L 8765:127.0.0.1:8765 user@gpu-machine          # on your computer, then open http://localhost:8765/
```

Each server process is one window (one model, one GPU worker, its own memory budget); File > New window starts another
server on a free port, which needs its own tunnel. The Qt GUI (`python -m open_sol.gui`, `pip install -e ".[gui]"`)
still works while it is being retired.

Settings: only the recent models list and the light / dark theme are kept between starts; layout, plot styles and
file-dialog folders start from their defaults every time. A start without a model file reopens the last opened model
(an example as an untitled copy); File > New window, like a first start, opens the example
`em/dielectric_scattering`. The browser GUI keeps them (and its list of
open windows) in `local_data/settings/open_sol.json` next to the package (`OPEN_SOL_WEB_SETTINGS` names another file),
the Qt GUI its own list in `local_data/settings/open_sol/open_sol.ini`. `local_data/` (git-ignored) also holds the gmsh
mesh cache and the web pages of shown fields (`pages/`, never cleared on their own); it can be deleted while open_sol
is closed. The machine profiles of the run-time estimate are in `time_profiles/` beside it.

Without cupy the GUI's Solvers 'Run on' Automatic picks the CPU, and physics types that have no CPU backend are
greyed out / refused by validation. Add `--backend cpu` to `check` / `run` to force the CPU on the CLI.

## 6. Preferred with an NVIDIA GPU: cupy and cuDSS

cupy runs open_sol on an NVIDIA GPU. It needs an NVIDIA GPU, a recent NVIDIA driver, and the CUDA libraries
(runtime, NVRTC for the kernels open_sol compiles at run time, cuBLAS / cuSPARSE / cuSOLVER). open_sol is developed
with cupy 13.3. Skip this step on a machine without an NVIDIA GPU.

### 6a. Check the driver

```bash
nvidia-smi
```

The top-right "CUDA Version" is the newest CUDA the driver supports. Pick the cupy CUDA line at or below it:
CUDA 12 for driver 525 or newer (most current setups), CUDA 11 for older drivers. If `nvidia-smi` is not found,
install or update the NVIDIA driver first (nvidia.com/drivers).

### 6b. Install cupy (pick ONE route)

**Route 1 (recommended): conda-forge.** conda installs the CUDA libraries into the environment, so only the driver is
needed, not a separate CUDA Toolkit. Use `cuda-version=11` instead for a CUDA 11 driver.

```bash
conda install -c conda-forge cupy=13.3 cuda-version=12
```

**Route 2: pip wheel with a system CUDA Toolkit.** Install the NVIDIA CUDA Toolkit of the matching major version
first (developer.nvidia.com/cuda-downloads) and make sure `CUDA_PATH` (Windows) or `CUDA_HOME` / `LD_LIBRARY_PATH`
(Linux) point at it. Then install the matching wheel (`cupy-cuda11x` for CUDA 11):

```bash
pip install cupy-cuda12x==13.3.0
```

Do not mix the routes: having both a conda `cupy` and a pip `cupy-cudaXXx` in one environment breaks the import.

### 6c. Check the GPU backend

cupy sees the GPU (prints the number of devices, 1 or more):

```bash
python -c "import cupy; print(cupy.cuda.runtime.getDeviceCount())"
```

open_sol sees the GPU (prints True):

```bash
python -c "from open_sol.core.backend import gpu_available; print(gpu_available())"
```

The quick analytic self-tests on the GPU (a few minutes; they check the program, not a model of yours: that is
`python -m open_sol check MODEL`):

```bash
python -m open_sol selftest
```

If cupy fails to import, open_sol still starts on the CPU backend; the import error is shown in the message when a GPU
run is refused. Common causes: a driver older than the cupy CUDA line, both install routes in one environment, or
(route 2) the toolkit not on the path.

### 6d. cuDSS (nvmath-python)

NVIDIA's cuDSS sparse direct solver factorises on the GPU (solver back ends / factorizations `cudss` and
`cudss_mixed`: heat, electric, magnetic and solid models, the FEM eigensolvers). It comes with nvmath-python. With it
installed, Automatic direct solvers on the GPU pick cuDSS where the role allows it; without it they fall back to
SuperLU on the host, explicit cuDSS settings are validation errors and their self-tests pass as skipped. Some examples
need it (e.g. the 3D eigenfrequency examples `em/fdfd_mie_sphere_resonance_3d`, `nanobeam_cavity_eighth_3d`,
`fem_mie_sphere_resonance_3d`). Pick the CUDA line of your driver (`[cu13]` for CUDA 13):

```bash
pip install "nvmath-python[cu12]"
```

Check it (prints True):

```bash
python -c "from open_sol.solvers.cudss_factor import cudss_available; print(cudss_available())"
```

## 7. Optional packages

Apart from PARDISO and MUMPS (Automatic picks one of them for larger CPU models: 7b), none of these is chosen on its
own: install one when a model or solver node asks for it.

### 7a. gmsh and psutil

- `gmsh`: the external mesher for triangle / tetrahedron meshes, used when a mesh selects it (open_sol calls the
  `gmsh` executable; set `OPEN_SOL_GMSH` to its path if it is not on the PATH). The built-in mesher needs nothing
  extra. gmsh tetrahedron meshes are kept on disk across runs (a re-run with the same geometry and sizes skips gmsh;
  at most 2 GB, the least recently used files go first) in `local_data/mesh_cache` next to the package; set
  `OPEN_SOL_MESH_CACHE` to another folder, or to an empty value to turn the cache off. Self-tests never use it.
- `psutil`: the available RAM for the memory estimates and host factor checks. Without it open_sol asks Windows /
  Linux directly, so it matters only on other systems.

```bash
conda install -c conda-forge gmsh psutil
```

**On Linux gmsh also needs system libraries** for OpenGL and X11. A desktop has them, a plain server, container or cloud
machine does not: gmsh then does not start, and the first one missing shows as `OSError: libGLU.so.1: cannot open shared
object file`. On Debian and Ubuntu this brings all of them:

```bash
sudo apt-get install libglu1-mesa libgl1 libxcursor1 libxinerama1 libxft2 libgomp1
```

On ARM Linux pip has no gmsh package: use the conda-forge line above or `sudo apt-get install gmsh`.

Check it: `gmsh --version` prints a version number.

### 7b. Multicore direct solvers on the CPU (MUMPS, PARDISO)

Two host sparse direct solvers use several processor cores: MUMPS and Intel MKL PARDISO. A solver node selects them
(`sparse_direct` back_end / `arpack_shift_invert` factorization `mumps` or `pardiso`, and their `_mixed`
single-precision variants) where the physics offers them, on both the CPU and the GPU backend (the factor stays in
host memory). Automatic picks PARDISO by itself on the CPU backend, or MUMPS where PARDISO is not
installed, in two cases:

- a linear solve: in 3D from 5 000 unknowns, in 2D from 100 000;
- an eigenmode search: in 3D from 5 000 unknowns (10 000 with a Bloch phase, whose matrix is not symmetric), in 2D with
  a symmetric matrix from 15 000 (PARDISO) or 100 000 (MUMPS). 2D searches without a symmetric matrix, such as waveguide
  modes on rectangular meshes, stay on SuperLU.

Smaller models stay on SuperLU, which is as fast for them, and a refusal of either library switches to SuperLU with a
warning. So install pydiso on Windows and Linux with an Intel or AMD processor, and python-mumps where pydiso has no
build (ARM processors such as Apple silicon, macOS). With both installed Automatic takes PARDISO. MUMPS needs about as
much memory as PARDISO, half to three quarters of SuperLU's in 3D. Measured on one thread, both are as fast as SuperLU
in 3D at 5 000 unknowns, 1.5 to 5 times faster at 20 000 and 2 to 7 times from 40 000 on. In 2D they are about even (a
scalar field such as temperature up to 2 times slower for one factorisation, somewhat faster when it factorises again).
Without the package a node that names it is a validation error and its self-tests pass as skipped.

**MUMPS (python-mumps).** python-mumps is a BSD-licensed wrapper of MUMPS (CeCILL-C licence, LGPL-like; neither is
bundled with open_sol). conda-forge ships both prebuilt:

```bash
conda install -c conda-forge python-mumps
```

pip builds the wrapper against a MUMPS of your own (Python 3.12 or newer) and finds that through pkg-config files, which
the Debian / Ubuntu package does not have: `MUMPS dependency not found: dmumps_seq`. Four small files help (tried on
Ubuntu 24.04):

```bash
sudo apt-get install libmumps-seq-dev pkg-config gcc
mkdir -p mumps_pc
for x in s d c z; do
  printf 'Name: %smumps_seq\nDescription: MUMPS\nVersion: 5\nLibs: -l%smumps_seq\n' $x $x > mumps_pc/${x}mumps_seq.pc
done
PKG_CONFIG_PATH="$PWD/mumps_pc" pip install python-mumps
```

The folder `mumps_pc` can be deleted afterwards.

Check it (prints True):

```bash
python -c "from open_sol.solvers.host_direct import host_direct_available; print(host_direct_available('mumps'))"
```

MUMPS runs OpenMP / BLAS threads: set `OMP_NUM_THREADS` to limit them.

*Slow MUMPS on Ubuntu / Debian.* The system's MUMPS uses whichever BLAS the system provides, and that is the slow
reference BLAS until another one is installed: factorisations then take 3 to 6 times longer and more cores do not help.
The remedy needs no rebuild:

```bash
sudo apt-get install libopenblas0-pthread
```

open_sol notices the reference BLAS: `python -m open_sol profile` and `describe` say so, a run warns once, and Automatic
stays on SuperLU for 3D models below 100 000 unknowns. The conda-forge packages come with a fast BLAS.

*Orderings.* open_sol has MUMPS order the equations by METIS, or by its own PORD where it was built without METIS (the
log says so; in 3D it can take up to a third more memory). Left to itself MUMPS may choose the threaded SCOTCH, whose
order, and with it the last digits of the results, differs from run to run.

**Intel MKL PARDISO (pydiso).** pydiso is an MIT-licensed wrapper of the PARDISO solver in Intel oneMKL (Intel
Simplified Software License). It runs on x86-64 processors only (Intel or AMD; not on ARM such as Apple silicon).
Pick ONE route:

```bash
pip install pydiso
```

```bash
conda install -c conda-forge pydiso
```

The pip wheels (Linux, Windows) pull MKL in, a large download. On Python 3.11 only the conda route works (step 1).
Check it (prints True):

```bash
python -c "from open_sol.solvers.host_direct import host_direct_available; print(host_direct_available('pardiso'))"
```

PARDISO runs on at most 8 MKL threads (as fast as 16 on an idle 24-thread machine, and up to 4 times faster on a busy
one); set `MKL_NUM_THREADS` (or `MKL_DOMAIN_NUM_THREADS`) to choose another count yourself.

**OpenBLAS beside PARDISO.** numpy and scipy from pip or conda-forge often use OpenBLAS, which keeps a thread pool
of its own beside MKL's. The two get in each other's way: a PARDISO solve right after a threaded numpy call runs 4 to
25 times slower (measured on 4 cores; eigenfrequency studies suffer most). open_sol holds the OpenBLAS threads back
while PARDISO works (through threadpoolctl, installed in step 2). To cover the numpy calls of a physics between two
PARDISO solves as well, set the environment
variable `OPENBLAS_NUM_THREADS=1` before starting Python (dense numpy linear algebra then runs on one core). A numpy
built on MKL (`conda install -c conda-forge "libblas=*=*mkl"`) shares MKL's threads and needs neither.

## Without conda: pip

Use Python 3.12 or newer (on 3.11 leave out `pydiso`: step 1). In the repository root, on Linux / macOS:

```bash
python3 -m venv env
source env/bin/activate
pip install numpy scipy matplotlib threadpoolctl
pip install -e . --no-deps
pip install numba
pip install pydiso
python -m open_sol selftest examples_validate
```

Keep each optional package on a line of its own: when pip has no package of one for your machine, it installs nothing of
that line.

On Windows (Command Prompt) the first two lines are `py -m venv env` and `env\Scripts\activate`; the rest is the same.
Activate the environment again in every new prompt.

- `pydiso` fails on ARM processors (Apple silicon, ARM Linux or Windows) and on macOS: its wheels are for Linux and
  Windows on Intel / AMD 64-bit only. Go on without it: open_sol then uses SuperLU.
- NVIDIA GPU: `pip install cupy-cuda12x`, then `pip install "nvmath-python[cu12]"` (step 6: route 2 needs the CUDA
  Toolkit).
- `pip install gmsh`, only for models that select it (not on ARM Linux or Windows: 7a). If open_sol does not find it,
  set `OPEN_SOL_GMSH` to the path of the gmsh program (from gmsh.info, for example). Linux: its system libraries
  are listed in 7a.
- `pip install psutil`, and for the Qt GUI `pip install PySide6 pyqtgraph`, as in the steps above. MUMPS needs a
  few more lines, or conda (step 7b).

To remove everything delete the folder `env`.

## Updating and removing

After `git pull` nothing needs reinstalling (editable install) unless `pyproject.toml` changed; then repeat step 4.

Remove the environment completely:

```bash
conda env remove -n open_sol
```

## Next steps

`README.md` has the quickstarts (load, check, run; the Python API; Simulation scripts). `python -m open_sol
describe examples` lists the example models, the ones to start from first.
