"""Import contracts of the package (the layering and lazy-import rules, as data) and their AST check, run as the api
built-in selftest import_contracts. Standard library only; no package module is imported."""
import ast
import hashlib
import os
import pickle
import sys
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]   # the open_sol folder
ROOT_PACKAGE = __name__.split('.')[0]
INIT = '__init__'   # module names of packages end in it ('physics.em.__init__'); the root package is '__init__'
SCOPES = ('module', 'registration', 'any')
REGISTER_FUNCTION = 'register'   # definition modules' register(registry), run by get_registry
# Module names below the package (relative, dotted, packages as '<package>.__init__'); fnmatch patterns ('*' crosses
# dots). External targets are absolute module names ('scipy.sparse'); an external pattern also covers its submodules.
PHYSICS_RUNTIME_LAYERS = ('gui.*', 'app_state.*', 'web.*', 'api', 'api.*', 'io.*', 'viz.*', 'simulation',
                          'mesh_study.*', 'model.meshing',
                          'model.builder', 'model.build_masks', 'model.study', 'model.study_*', 'model.session',
                          'model.field_access*',
                          'model.validate', 'model.estimates', 'model.worker', 'model.templates', 'model.describe*')
SELFTEST_MODULES = ('*.selftests*',)   # selftests, selftests_x, selftests3d (not selftest_helpers / _cache)
# (definition, selftests module) pairs imported in get_registry because the module holds templates (labels,
# descriptions, factories); every other selftests module loads only on registry.selftests()
TEMPLATE_SOURCES = (
    ('coupling.definitions_magnetic', 'physics.magnetic.selftests_coupled'),
    ('coupling.definitions_piezo', 'coupling.selftests_piezo'),
    ('coupling.definitions_pockels', 'coupling.selftests_pockels'),
    ('physics.acoustics.definition', 'physics.acoustics.selftests'),
    ('physics.em.definition', 'physics.em.selftests'),
    ('physics.em.definition', 'physics.em.selftests_effective_index'),
    ('physics.em.definition', 'physics.em.selftests_eigenfrequency'),
    ('physics.em.definition', 'physics.em.selftests_fdfd'),
    ('physics.em.definition', 'physics.em.selftests_harmonic_fdtd'),
    ('physics.em.definition', 'physics.em.selftests_hz'),
    ('physics.em.definition', 'physics.em.selftests_mode_ports'),
    ('physics.em.definition', 'physics.em.selftests_optimization'),
    ('physics.em.definition', 'physics.em.selftests_quantum'),
    ('physics.em.definition_bloch', 'physics.em.selftests_bloch'),
    ('physics.em.definition_bor', 'physics.em.selftests_bor'),
    ('physics.em.definition_modes', 'physics.em.selftests_carriers'),
    ('physics.em.definition_modes', 'physics.em.selftests_em_modes'),
    ('physics.em.definition_nonlinear', 'physics.em.selftests_nonlinear'),
    ('physics.em.definition_phase_change', 'physics.em.selftests_phase_change'),
    ('physics.em.definition_resonance', 'physics.em.selftests_resonance'),
    ('physics.em.definition_sphere', 'physics.em.selftests_levitated'),
    ('physics.em3d.definition', 'physics.em3d.selftests'),
    ('physics.em3d.definition', 'physics.em3d.selftests_bloch3d'),
    ('physics.em3d.definition', 'physics.em3d.selftests_fdfd3d'),
    ('physics.eme.definition', 'physics.eme.selftests'),
    ('physics.eme.definition', 'physics.eme.selftests3d'),
    ('physics.fluid.definition', 'physics.fluid.selftests'),
    ('physics.heat.definition', 'physics.heat.selftests'),
    ('physics.heat.definition', 'physics.heat.selftests_3d'),
    ('physics.heat.definition', 'physics.heat.selftests_thermal_noise'),
    ('physics.magnetic.definition3d', 'physics.magnetic.selftests_3d'),
    ('physics.magnetic.definition_ac', 'physics.magnetic.selftests_ac'),
    ('physics.magnetic.definition_magnetostatics', 'physics.magnetic.selftests'),
    ('physics.magnetic.definition_magnetostatics', 'physics.magnetic.selftests_fem'),
    ('physics.mechanics.definition', 'physics.mechanics.selftests'),
    ('physics.mechanics.definition', 'physics.mechanics.selftests_thermoelastic'),
    ('physics.mechanics.definition', 'physics.mechanics.selftests_bloch2d'),
    ('physics.mechanics.definition3d', 'physics.mechanics.selftests_3d'),
    ('physics.mechanics.definition3d', 'physics.mechanics.selftests_bloch3d'),
    ('physics.mechanics.definition_optomechanics', 'physics.mechanics.selftests_optomechanics'),
    ('physics.membrane.definition', 'physics.membrane.selftests'),
    ('physics.acoustics.definition_harmonic', 'physics.acoustics.selftests_harmonic'),
    ('physics.nlfd.definition', 'physics.nlfd.selftests'),
    ('physics.nlfd.definition', 'physics.nlfd.selftests_adjoint'),
    ('physics.nlfd.definition', 'physics.nlfd.selftests_sheets'),
    ('physics.pde.definition', 'physics.pde.selftests'),
    ('physics.pde.definition_forms', 'physics.pde.selftests_forms'),
    ('physics.potential.definition', 'physics.potential.selftests'),
    ('physics.semiconductor.definition', 'physics.semiconductor.selftests'),
    ('physics.superfluid.definition', 'physics.superfluid.selftests'),
    ('physics.superfluid.definition', 'physics.superfluid.selftests_surface'),
)


def tree(*names):
    """Patterns of each module or package name and every module below it."""
    return tuple(pattern for name in names for pattern in (name, f'{name}.*'))


@dataclass(frozen=True)
class Contract:
    """One import rule: modules matching `importers` (minus `skip`) import no internal `never` target and, with `only`
    set, no internal target outside it, nor an `external_never` module; `allowed` lists the exceptions."""
    name: str
    rule: str                   # the rule as a failure message reads it
    importers: tuple
    # 'module': imports that run at import time (outside function bodies); 'registration': those plus the ones inside
    # register() (both run in get_registry); 'any': all
    scope: str = 'any'
    only: tuple | None = None   # internal target patterns allowed (None = no whitelist)
    never: tuple = ()           # internal target patterns refused
    never_private: tuple = ()   # internal target patterns of which no name with a leading underscore is imported
    external_never: tuple = ()  # external module patterns refused
    skip: tuple = ()            # importer patterns exempt
    # (importer pattern, target pattern[, 'function']): exceptions, with 'function' only for imports inside functions
    allowed: tuple = ()

    def __post_init__(self):
        if self.scope not in SCOPES:
            raise ValueError(f"contract '{self.name}': scope must be one of {', '.join(SCOPES)}, got {self.scope!r}")
        for exception in self.allowed:
            if len(exception) not in (2, 3) or (len(exception) == 3 and exception[2] != 'function'):
                raise ValueError(f"contract '{self.name}': allowed entries are (importer, target[, 'function']), "
                                 f'got {exception!r}')


@dataclass(frozen=True)
class ImportEdge:
    """One import statement's target as seen from its module."""
    importer: str
    target: str
    internal: bool
    function: str   # name of the outermost function (or lambda) the import sits in; '' at module level
    line: int
    private: tuple = ()   # imported names with a leading underscore

    @property
    def in_function(self):
        return bool(self.function)


CONTRACTS = (
    Contract('cupy_module_level', 'cupy / cupyx are imported at module level only by core.backend (others: from '
             'core.backend import cp / cupyx_sparse / cupyx_ndimage), so the package imports without cupy',
             importers=('*',), scope='module', external_never=('cupy', 'cupyx'), skip=('core.backend',)),
    Contract('scipy_inside_functions', 'scipy is imported inside functions only', importers=('*',), scope='module',
             external_never=('scipy',)),
    Contract('direct_wrappers_lazy', 'python-mumps (mumps), pydiso and threadpoolctl are imported only inside '
             'functions of solvers.host_direct (optional packages; physics never reaches them)', importers=('*',),
             external_never=('mumps', 'pydiso', 'threadpoolctl'), skip=('solvers.host_direct',)),
    Contract('direct_wrappers_inside_functions', 'solvers.host_direct imports python-mumps (mumps), pydiso and '
             'threadpoolctl inside functions only, so open_sol imports without them',
             importers=('solvers.host_direct',), scope='module',
             external_never=('mumps', 'pydiso', 'threadpoolctl')),
    Contract('qt_only_in_gui', 'only gui imports PySide6 / pyqtgraph (api, CLI, describe, io and viz stay headless)',
             importers=('*',), external_never=('PySide6', 'pyqtgraph'), skip=tree('gui')),
    Contract('core_imports_core', 'core imports nothing outside core but its listed exceptions',
             importers=tree('core'), only=tree('core'),
             allowed=(('core.fv_diffusion', 'solvers.pcg'), ('core.fv_diffusion', 'solvers.sparse_direct', 'function'),
                      ('core.fv_diffusion', 'solvers.diffusion_direct', 'function'),
                      ('core.memory_estimate', 'solvers.pcg', 'function'),
                      ('core.memory_estimate', 'solvers.multigrid', 'function'),
                      ('core.memory_estimate', 'solvers.host_direct', 'function'),
                      ('core.mirror', 'model.geometry', 'function'),
                      ('core.time_profile', 'solvers.sparse_direct', 'function'),
                      ('core.time_profile', 'solvers.pcg', 'function'),
                      ('core.time_profile', 'solvers.host_direct', 'function'))),
    Contract('core_time_estimate_pure', 'core.time_estimate imports no package module', importers=('core.time_estimate',),
             only=()),
    Contract('solver_runtimes', 'solvers runtimes import nothing but solvers and core (never physics or model)',
             importers=tree('solvers'), only=tree('solvers', 'core'),
             skip=('solvers.definition', *SELFTEST_MODULES)),
    Contract('solver_runtimes_lazy_core', 'solvers runtimes import core inside functions only (numpy at module level)',
             importers=tree('solvers'), scope='module', never=tree('core'),
             allowed=(('solvers.host_direct', 'core.memory_shortage'),
                      ('solvers.cudss_factor', 'core.memory_shortage')),
             skip=('solvers.definition', *SELFTEST_MODULES)),
    Contract('solver_roles_pure', 'solvers.roles and solvers/__init__ import no package module but roles, so '
             'model.schema imports (and re-exports) them at module level',
             importers=('solvers.roles', 'solvers.__init__'), only=('solvers.roles',)),
    Contract('nvmath_inside_functions', 'nvmath-python (optional, cuDSS) is imported inside functions only, so open_sol '
             'imports without it', importers=('*',), scope='module', external_never=('nvmath',)),
    Contract('layout_programs_inside_functions', 'klayout, kfactory and gdsfactory (optional, layout cells) are '
             'imported inside functions only, so open_sol imports without them', importers=('*',), scope='module',
             external_never=('klayout', 'kfactory', 'gdsfactory')),
    Contract('fem_below_model', 'fem never imports model, physics, coupling or the front ends', importers=tree('fem'),
             never=tree('model', 'physics', 'coupling', 'gui', 'app_state', 'web', 'io', 'viz', 'mesh_study', 'api')
             + ('simulation',),
             skip=SELFTEST_MODULES),
    Contract('fem_init_no_core', 'fem/__init__ never imports core', importers=('fem.__init__',), never=tree('core')),
    Contract('fem_squeeze_film_light', 'fem.squeeze_film imports only fem.mesh at module level (fem.harmonic inside '
             'functions): model.definition_helpers imports its constants', importers=('fem.squeeze_film',),
             scope='module', only=('fem.mesh',)),
    Contract('model_base', 'model expressions / schema / spec / geometry / curve_chords import only core, each other '
             'and solvers.roles at module level', scope='module',
             importers=('model.expressions', 'model.schema', 'model.spec', 'model.geometry', 'model.curve_chords',
                        'model.switches'),
             only=tree('core') + ('model.expressions', 'model.schema', 'model.spec', 'model.geometry',
                                  'model.curve_chords', 'model.switches', 'solvers.roles')),
    Contract('model_analytic', 'model.analytic imports only model.expressions at module level (GUI-thread safe)',
             importers=('model.analytic',), scope='module', only=('model.expressions',)),
    Contract('model_result_views', 'model.result_views (the result-view data both GUIs share) imports only '
             'model.analytic, model.expressions and core.solver_base (ResultNotSolved; standard library only) at module '
             'level (GUI-thread safe, no session)', importers=('model.result_views',), scope='module',
             only=('model.analytic', 'model.expressions', 'core.solver_base')),
    Contract('model_surrogates_light', 'model.surrogate* (regressions of finished runs) import only each other, '
             'model.sampling, the run-free model.parameter_study and core.model_check: runs go through '
             'api.optimize_parameters', importers=('model.surrogate', 'model.surrogate_*'),
             only=('model.surrogate', 'model.surrogate_*', 'model.sampling', 'model.parameter_study',
                   'core.model_check')),
    Contract('builder_session_no_study', 'model.study imports the builder: builder / session (and the field_access '
             'modules, model.estimates) never import model.study',
             importers=('model.builder', 'model.session', 'model.field_access*', 'model.estimates'),
             never=('model.study', 'model.study_*')),
    Contract('field_access_below_session', 'model.field_access* never import model.session (Session imports them; '
             'they reach it through FieldAccess.view)', importers=('model.field_access*', 'model.field_data'),
             never=('model.session', 'model.builder')),
    Contract('build_masks_below_builder', 'model.build_masks never imports model.builder or session (BuildContext '
             'imports it; it reaches the context through MeshMasks.ctx)', importers=('model.build_masks',),
             never=('model.builder', 'model.session', 'model.study', 'model.study_*')),
    Contract('solver_hooks_pure', 'model.solver_hooks (the study hook Protocols; builder and studies import it) imports '
             'no package module', importers=('model.solver_hooks',), only=()),
    Contract('physics_below_runtime', 'physics modules never import the model runtime (meshing, builder, study, '
             'session, validate, worker) or the front ends; shared study rules go to core or model.definition_helpers',
             importers=tree('physics'), never=PHYSICS_RUNTIME_LAYERS, skip=SELFTEST_MODULES),
    Contract('coupling_definitions_below_runtime', 'coupling and solver definitions never import the model runtime',
             importers=('coupling.definitions', 'coupling.definitions_*', 'solvers.definition'),
             never=PHYSICS_RUNTIME_LAYERS),
    Contract('definition_helpers_below_runtime', 'model.definition_helpers / definition_resonance / '
             'definition_diffusion_design / definition_quantum / definition_periodic / definition_infinite / '
             'definition_bem_exterior / definition_force / definition_gas_film (imported by physics definitions) and '
             'definition_sensor / definition_switch (the features of every physics type) never '
             'import the model runtime, and open_sol.materials only inside functions',
             importers=('model.definition_helpers', 'model.definition_resonance', 'model.definition_diffusion_design',
                        'model.definition_quantum', 'model.definition_periodic', 'model.definition_infinite',
                        'model.definition_bem_exterior', 'model.definition_force', 'model.definition_gas_film',
                        'model.definition_sensor', 'model.definition_switch'),
             never=PHYSICS_RUNTIME_LAYERS),
    Contract('definition_helpers_lazy_materials', 'model.definition_helpers / definition_resonance / '
             'definition_periodic / definition_infinite / definition_bem_exterior / definition_force import '
             'open_sol.materials inside functions only (materials imports physics.em)', scope='module',
             importers=('model.definition_helpers', 'model.definition_resonance', 'model.definition_quantum',
                        'model.definition_periodic', 'model.definition_infinite', 'model.definition_bem_exterior',
                        'model.definition_force'),
             never=tree('materials')),
    Contract('shared_features_physics_neutral', 'model.definition_periodic / definition_infinite / '
             'definition_bem_exterior / definition_force (the shared periodic_condition, infinite_elements, '
             'bem_exterior and force_calculation features) import no physics package: a type passes its texts, rules '
             'and field readers as hooks; nor do definition_sensor and definition_switch, which read results by name',
             importers=('model.definition_periodic', 'model.definition_infinite', 'model.definition_bem_exterior',
                        'model.definition_force', 'model.definition_sensor', 'model.definition_switch'),
             never=tree('physics')),
    Contract('quantum_pure', 'open_sol.quantum (the Gaussian quantum numerics) imports only itself and core: never '
             'physics, model, api, gui or io', importers=tree('quantum'), only=tree('quantum', 'core'),
             skip=SELFTEST_MODULES),
    Contract('quantum_module_level', 'open_sol.quantum imports only core.constants, core.model_check (standard library '
             'only) and itself at module level (numpy there, scipy inside functions): the package imports light',
             importers=tree('quantum'), scope='module',
             only=('core.constants', 'core.model_check') + tree('quantum')),
    Contract('quantum_importers', 'open_sol.quantum is imported only through model.quantum_seam (the one caller; '
             'selftests modules may compare against it)', importers=('*',), never=tree('quantum'),
             skip=tree('quantum') + ('model.quantum_seam',) + SELFTEST_MODULES),
    Contract('circuit_pure', 'open_sol.circuit (the classical coupled-mode circuit numerics) imports only itself and '
             'core: never physics, model, api, gui or io (its selftests module compares against physics inside its '
             'checks)', importers=tree('circuit'), only=tree('circuit', 'core'), skip=SELFTEST_MODULES),
    Contract('circuit_module_level', 'open_sol.circuit imports only core.constants, core.sparameters (the shared '
             'S-parameter format, numpy only), core.raman (numpy only), core.model_check (standard library only) and '
             'itself at module level (numpy there, scipy inside functions): the package imports light (its selftests '
             'module follows selftests_module_level)', importers=tree('circuit'),
             scope='module',
             only=('core.constants', 'core.sparameters', 'core.raman', 'core.model_check') + tree('circuit'),
             skip=SELFTEST_MODULES),
    Contract('circuit_importers', 'open_sol.circuit is imported by no package module but photonic_circuit and '
             'selftests modules', importers=('*',), never=tree('circuit'),
             skip=tree('circuit', 'photonic_circuit') + SELFTEST_MODULES),
    Contract('rcwa_pure', 'open_sol.rcwa (the Fourier modal method on plain numbers) imports only itself, core and '
             'open_sol.materials (library media): never physics, model, api, gui or io', importers=tree('rcwa'),
             only=tree('rcwa', 'core', 'materials'), skip=SELFTEST_MODULES),
    Contract('rcwa_module_level', 'open_sol.rcwa imports only core.constants, core.model_check (standard library '
             'only) and itself at module level (numpy there; open_sol.materials, which imports physics.em, inside '
             'functions): the package imports light', importers=tree('rcwa'), scope='module',
             only=('core.constants', 'core.model_check') + tree('rcwa'), skip=SELFTEST_MODULES),
    Contract('plane_wave_pure', 'open_sol.plane_wave (bands of photonic crystals on plain numbers) imports only '
             'itself, core, solvers.block_eigen (its eigensolver) and open_sol.materials: never physics, model, '
             'api, gui or io', importers=tree('plane_wave'),
             only=tree('plane_wave', 'core', 'materials') + ('solvers.block_eigen',),
             skip=SELFTEST_MODULES),
    Contract('plane_wave_module_level', 'open_sol.plane_wave imports only core.constants, core.model_check, '
             'core.memory_shortage (standard library only) and itself at module level, plane_wave.operator (kernels: '
             'it imports the backend) only inside functions: the package imports light',
             importers=tree('plane_wave'), scope='module',
             only=('core.constants', 'core.model_check', 'core.memory_shortage', 'plane_wave.__init__',
                   'plane_wave.crystal'),
             skip=('plane_wave.operator',) + SELFTEST_MODULES),
    Contract('quantum_seam_below_runtime', 'model.quantum_seam / definition_quantum (plain records and calls, imported '
             'by physics definitions and the quantum_noise study) never import the model runtime or physics',
             importers=('model.quantum_seam', 'model.definition_quantum'),
             never=PHYSICS_RUNTIME_LAYERS + tree('physics')),
    Contract('physics_quantum_seam_lazy', 'physics modules import model.quantum_seam inside functions only (the seam '
             'imports open_sol.quantum: classical runs and get_registry never load it)', importers=tree('physics'),
             scope='module', never=('model.quantum_seam',)),
    Contract('thin_film_pure', 'open_sol.thin_film (the transfer-matrix solver) imports only itself, core and '
             'materials: never physics, model, api, gui or io', importers=tree('thin_film'),
             only=tree('thin_film', 'core', 'materials'), skip=SELFTEST_MODULES),
    Contract('thin_film_module_level', 'open_sol.thin_film imports only core.constants, core.model_check (standard '
             'library only) and itself at module level (open_sol.materials inside functions: it imports physics.em)',
             importers=tree('thin_film'), scope='module',
             only=('core.constants', 'core.model_check') + tree('thin_film')),
    Contract('thin_film_importers', 'open_sol.thin_film is imported by no package module but selftests modules (an '
             'analytic reference of EM self-tests; a model seam feeding it would become its one caller here)',
             importers=('*',), never=tree('thin_film'), skip=tree('thin_film') + SELFTEST_MODULES),
    Contract('quantum_well_pure', 'open_sol.quantum_well (subbands and gain on plain numbers) imports only itself, '
             'core and materials: never physics, model, api, gui or io', importers=tree('quantum_well'),
             only=tree('quantum_well', 'core', 'materials'), skip=SELFTEST_MODULES),
    Contract('quantum_well_module_level', 'open_sol.quantum_well imports only core.constants, core.model_check '
             '(standard library only) and itself at module level (open_sol.materials inside functions: it imports '
             'physics.em)', importers=tree('quantum_well'), scope='module',
             only=('core.constants', 'core.model_check') + tree('quantum_well'), skip=SELFTEST_MODULES),
    Contract('quantum_well_importers', 'open_sol.quantum_well is imported by one package module, inside functions: '
             'physics.semiconductor.quantum_well_layer (the wells of the drift_diffusion feature quantum_well), and by '
             'selftests modules', importers=('*',), never=tree('quantum_well'),
             skip=tree('quantum_well') + SELFTEST_MODULES,
             allowed=(('physics.semiconductor.quantum_well_layer', 'quantum_well.*', 'function'),)),
    Contract('laser_pure', 'open_sol.laser (laser rate equations and travelling waves on plain numbers) imports only '
             'itself and core: a gain map of open_sol.quantum_well is handed to it as an object (its selftests module '
             'makes one)', importers=tree('laser'), only=tree('laser', 'core'), skip=SELFTEST_MODULES),
    Contract('laser_module_level', 'open_sol.laser imports only core.constants, core.model_check (standard library '
             'only) and itself at module level (core.kernels, which imports the backend, and scipy inside functions)',
             importers=tree('laser'), scope='module', only=('core.constants', 'core.model_check') + tree('laser'),
             skip=SELFTEST_MODULES),
    Contract('laser_importers', 'open_sol.laser is imported by no package module but selftests modules (a model of a '
             'photonic link takes its OpticalWaveform as plain arrays)', importers=('*',), never=tree('laser'),
             skip=tree('laser') + SELFTEST_MODULES),
    Contract('photonic_link_pure', 'open_sol.photonic_link (optical links in the time domain on plain numbers) imports '
             'only itself and core: envelopes of open_sol.laser and transmissions of open_sol.circuit are handed to it '
             'as arrays or functions (its selftests module uses both as references)', importers=tree('photonic_link'),
             only=tree('photonic_link', 'core'), skip=SELFTEST_MODULES),
    Contract('photonic_link_module_level', 'open_sol.photonic_link imports only core.constants, core.model_check, '
             'core.verilog_a_text (standard library only) and itself at module level (core.kernels, which imports the '
             'backend, and scipy inside functions)', importers=tree('photonic_link'), scope='module',
             only=('core.constants', 'core.model_check', 'core.verilog_a_text') + tree('photonic_link'),
             skip=SELFTEST_MODULES),
    Contract('photonic_link_importers', 'open_sol.photonic_link is imported by no package module but photonic_circuit '
             'and selftests modules', importers=('*',), never=tree('photonic_link'),
             skip=tree('photonic_link', 'photonic_circuit') + SELFTEST_MODULES),
    Contract('photonic_circuit_pure', 'open_sol.photonic_circuit (saved circuits, their spectrum and data link) '
             'imports only itself, circuit, photonic_link, light core modules and, of model, the descriptor, '
             'expression and parameter classes and the run-free sampling and report of parameter studies: never '
             'physics, api, gui or io', importers=tree('photonic_circuit'),
             only=('core.constants', 'core.model_check', 'core.picklable_error', 'core.sparameters',
                   'core.circuit_export', 'core.host_memory', 'core.memory_shortage', 'core.kernels',
                   'model.schema', 'model.expressions', 'model.spec', 'model.sampling', 'model.parameter_study')
             + tree('photonic_circuit', 'circuit', 'photonic_link'),
             skip=SELFTEST_MODULES),
    Contract('photonic_circuit_kernels_lazy', 'open_sol.photonic_circuit imports core.kernels (which imports the '
             'backend) only inside functions', importers=tree('photonic_circuit'), scope='module',
             never=('core.kernels',)),
    Contract('photonic_circuit_importers', 'open_sol.photonic_circuit is imported only by api and selftests modules '
             '(front ends call api)', importers=('*',), never=tree('photonic_circuit'),
             skip=tree('photonic_circuit', 'api') + SELFTEST_MODULES),
    Contract('physics_materials_lazy', 'physics imports open_sol.materials only inside functions (materials imports '
             'physics.em)', importers=tree('physics'), scope='module', never=tree('materials')),
    Contract('physics_init_no_definition', 'physics/<name>/__init__ never imports its definition modules',
             importers=('physics.*.__init__',), never=('physics.*.definition', 'physics.*.definition_*')),
    Contract('em_upstream', 'physics.em imports no other physics package (em3d, eme, nlfd, heat, ... import em)',
             importers=tree('physics.em'), never=('physics.*',), allowed=(('physics.em.*', 'physics.em.*'),)),
    Contract('mechanics_not_acoustics', 'physics.acoustics imports physics.mechanics, never the reverse',
             importers=tree('physics.mechanics'), never=tree('physics.acoustics')),
    Contract('magnetic_not_potential', 'physics.magnetic never imports physics.potential (its sigma_dc Params equal '
             'electric_currents field by field instead)', importers=tree('physics.magnetic'),
             never=tree('physics.potential')),
    Contract('magnetic_definitions_public_names', 'physics.magnetic.definition* import no name with a leading '
             'underscore from another module of physics.magnetic: give what is shared a public name',
             importers=('physics.magnetic.definition*',), never_private=('physics.magnetic.*',)),
    Contract('fluid_acoustics_lazy', 'physics.fluid imports physics.acoustics inside functions only',
             importers=tree('physics.fluid'), scope='module', never=tree('physics.acoustics')),
    Contract('viz_below_model', 'viz never imports model (viz.scene_figure duck-types Scene3D) or the front ends',
             importers=tree('viz'), never=tree('model', 'gui', 'app_state', 'web', 'api')),
    Contract('viz_physics_lazy', 'viz imports physics inside functions only', importers=tree('viz'), scope='module',
             never=tree('physics')),
    Contract('app_state_headless', 'app_state (the model document both GUIs share) never imports gui, web or api',
             importers=tree('app_state'), never=tree('gui', 'web', 'api')),
    Contract('gui_on_top', 'gui is imported by nothing outside gui', importers=('*',), never=tree('gui'),
             skip=tree('gui')),
    Contract('api_importers', 'the api package is imported only by the package root, __main__ and mesh_study (gui, '
             'model.selftests_mesh, _progress, _surrogate and _time inside functions)',
             importers=('*',), never=tree('api'),
             skip=('__init__', '__main__') + tree('api', 'mesh_study'),
             allowed=(('gui.*', 'api.*', 'function'), ('web.*', 'api.*', 'function'),
                      ('method_compare.child', 'api.*', 'function'),   # the process of one case
                      ('model.selftests_mesh', 'api.*', 'function'),
                      ('model.selftests_progress', 'api.*', 'function'),
                      ('model.selftests_surrogate', 'api.*', 'function'),
                      ('model.selftests_time', 'api.*', 'function'))),
    Contract('mesh_study_on_demand', "mesh_study is imported only inside __main__'s mesh-study handler",
             importers=('*',), never=tree('mesh_study'), skip=tree('mesh_study'),
             allowed=(('__main__', 'mesh_study.*', 'function'),)),
    Contract('method_compare_on_top', 'method_compare is imported only by __main__, web and its selftests, inside '
             'functions', importers=('*',), never=tree('method_compare'), skip=tree('method_compare'),
             allowed=(('__main__', 'method_compare.*', 'function'), ('web.*', 'method_compare.*', 'function'),
                      ('model.selftests_method_compare', 'method_compare.*', 'function'))),
    Contract('times_report_on_top', 'times_report is imported only by api (records and the run history), '
             'method_compare (its runs in the history) and, inside functions, by app_state, '
             '__main__, the Performance page of the browser and its selftests',
             importers=('*',), never=tree('times_report'), skip=tree('times_report'),
             allowed=(('api.selftest_runner', 'times_report.*'),
                      ('api.run_pipeline', 'times_report.history_store', 'function'),
                      ('method_compare.runner', 'times_report.history_store'),
                      ('method_compare.module_series', 'times_report.*'),
                      ('__main__', 'times_report.*', 'function'),
                      ('web.performance_api', 'times_report.*', 'function'),
                      ('app_state.*', 'times_report.history_store', 'function'),
                      ('model.selftests_times_report', 'times_report.*', 'function'))),
    Contract('selftests_module_level', 'selftests modules import only core.constants / model_check / memory_shortage, '
             'model.spec / schema / selftest_helpers and sibling selftests modules at module level (physics inside '
             'their checks)',
             importers=SELFTEST_MODULES, scope='module',
             only=('core.constants', 'core.model_check', 'core.memory_shortage', 'model.spec', 'model.schema',
                   'model.selftest_helpers', *SELFTEST_MODULES)),
    Contract('selftests_lazy', 'get_registry imports no selftests module: definitions import their cases inside a '
             'selftest loader (registry.register_selftests), never at module level or in register(), except the '
             'TEMPLATE_SOURCES that hold templates', importers=('*',), scope='registration', never=SELFTEST_MODULES,
             skip=SELFTEST_MODULES, allowed=TEMPLATE_SOURCES),
    Contract('selftest_helpers', 'model.selftest_helpers imports only model.spec (solvers.cudss_factor inside '
             'skip_without_cudss, solvers.arpack_shift_invert inside cudss_eigen_comparison, solvers.host_direct '
             'inside the host direct helpers)',
             importers=('model.selftest_helpers',), only=('model.spec',),
             allowed=(('model.selftest_helpers', 'solvers.cudss_factor', 'function'),
                      ('model.selftest_helpers', 'solvers.arpack_shift_invert', 'function'),
                      ('model.selftest_helpers', 'solvers.host_direct', 'function'))),
    Contract('coupling_runtime', 'coupling runtime modules import only coupling, core.constants, core.backend, '
             'core.run_times and core.solver_base (and the listed E13 helpers)', importers=tree('coupling'),
             only=tree('coupling') + ('core.constants', 'core.backend', 'core.run_times', 'core.solver_base'),
             skip=('coupling.definitions', 'coupling.definitions_*', *SELFTEST_MODULES),
             allowed=(('coupling.standard', 'physics.heat.coupling'),
                      ('coupling.slot_sum', 'physics.em.index_reference'),
                      ('coupling.index_terms', 'physics.em.index_reference'))),
    Contract('nlfd_tables_numpy_only', 'nlfd mixing / raman / tensors / sheets import only core.constants, core.raman, '
             'core.nonlinear_crystals (numpy only) and each other at module level (GUI thread)', scope='module',
             importers=('physics.nlfd.mixing', 'physics.nlfd.raman', 'physics.nlfd.tensors', 'physics.nlfd.sheets'),
             only=('core.constants', 'core.raman', 'core.nonlinear_crystals', 'physics.nlfd.mixing',
                   'physics.nlfd.tensors')),
    Contract('crystal_tensors_numpy_only', 'materials.crystal_tensors imports no package module at module level',
             importers=('materials.crystal_tensors',), scope='module', only=()),
)


@lru_cache(maxsize=None)   # few distinct (module, rule patterns) pairs, asked once per import
def _matches(name, patterns):
    return any(fnmatchcase(name, pattern) for pattern in patterns)


def _module_files():
    """{module parts: (path, is_package)} of every .py file of the package."""
    modules = {}
    for path in sorted(PACKAGE_DIR.rglob('*.py')):
        parts = path.relative_to(PACKAGE_DIR).with_suffix('').parts
        if parts[-1] == INIT:
            modules[parts[:-1]] = (path, True)
        else:
            modules[parts] = (path, False)
    return modules


def _module_name(parts, modules):
    """Relative dotted name of module parts ('<package>.__init__' for a package, '__init__' for the root)."""
    entry = modules.get(parts)
    return '.'.join((*parts, INIT)) if entry is None or entry[1] else '.'.join(parts)


def _internal_targets(base, names, modules):
    """Module parts imported by `from <base> import names`: each name that is a module, else base itself once."""
    submodules = [(*base, name) for name in names if (*base, name) in modules]
    return submodules or [base]


_RAW_IMPORTS = {}   # path -> ((mtime_ns, size), raw import records): a re-check parses only edited files
_IMPORTS_STORE = PACKAGE_DIR / '__pycache__' / 'import_records.pickle'   # _RAW_IMPORTS kept between processes


def _store_key():
    """Python version, package folder and sha1 of this file: another parser or record rule invalidates the store."""
    return sys.version, str(PACKAGE_DIR), hashlib.sha1(Path(__file__).read_bytes()).hexdigest()


def _read_store():
    """{path text: ((mtime_ns, size), records)} of _IMPORTS_STORE; {} when missing, damaged or of another _store_key."""
    try:
        with open(_IMPORTS_STORE, 'rb') as store:
            saved = pickle.load(store)
    except (OSError, EOFError, pickle.UnpicklingError, ValueError):   # every file is parsed, the store rewritten
        return {}
    if not isinstance(saved, dict) or saved.get('key') != _store_key() or not isinstance(saved.get('files'), dict):
        return {}
    return saved['files']


def _write_store(files):
    """Replace _IMPORTS_STORE atomically; a concurrent selftest holding it open (Windows) keeps the old one."""
    _IMPORTS_STORE.parent.mkdir(exist_ok=True)
    temporary = f'{_IMPORTS_STORE}.{os.getpid()}.tmp'
    with open(temporary, 'wb') as store:
        pickle.dump({'key': _store_key(), 'files': files}, store, protocol=pickle.HIGHEST_PROTOCOL)
    try:
        os.replace(temporary, _IMPORTS_STORE)
    except PermissionError:   # the next run rewrites it if still stale
        os.remove(temporary)


def _package_edges(modules):
    """ImportEdges of every module, the unchanged files' records taken from _IMPORTS_STORE (rewritten on a change)."""
    stored = _read_store()
    for path, _ in modules.values():
        if path not in _RAW_IMPORTS and str(path) in stored:
            _RAW_IMPORTS[path] = stored[str(path)]   # _raw_imports checks its (mtime, size)
    edges = [edge for parts in modules for edge in module_imports(parts, modules)]
    files = {str(path): _RAW_IMPORTS[path] for path, _ in modules.values()}
    if files != stored:
        _write_store(files)
    return edges


def _raw_imports(path):
    """((names, module or None, level (-1: `import names`), line, outermost function or '') per import statement of
    path; only statements are walked (an import is never inside an expression), kept per (mtime, size)."""
    status = path.stat()
    key = (status.st_mtime_ns, status.st_size)
    cached = _RAW_IMPORTS.get(path)
    if cached is not None and cached[0] == key:
        return cached[1]
    records = []

    def visit(node, function):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                continue
            if isinstance(child, ast.Import):
                records.append((tuple(alias.name for alias in child.names), None, -1, child.lineno, function))
            elif isinstance(child, ast.ImportFrom):
                records.append((tuple(alias.name for alias in child.names), child.module, child.level, child.lineno,
                                function))
            elif not function and isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(child, child.name)
            else:
                visit(child, function)

    visit(ast.parse(path.read_text(encoding='utf-8'), filename=str(path)), '')
    records = tuple(records)
    _RAW_IMPORTS[path] = (key, records)
    return records


def module_imports(parts, modules):
    """ImportEdges of one module (relative imports resolved; `from x import y` names y when y is a module)."""
    path, is_package = modules[parts]
    importer = _module_name(parts, modules)
    package = parts if is_package else parts[:-1]
    edges = []

    def add(target_parts, internal, line, function, private=()):
        target = _module_name(target_parts, modules) if internal else target_parts
        edges.append(ImportEdge(importer, target, internal, function, line, private))

    for names, module, level, line, function in _raw_imports(path):
        if level < 0:   # import a.b, c
            for name in names:
                top, _, rest = name.partition('.')
                if top == ROOT_PACKAGE:
                    add(tuple(rest.split('.')) if rest else (), True, line, function)
                else:
                    add(name, False, line, function)
            continue
        module_parts = tuple(module.split('.')) if module else ()
        if level:
            if level - 1 > len(package):
                continue   # beyond the root: Python raises at import
            base = package[:len(package) - (level - 1)] + module_parts
        elif module_parts[:1] == (ROOT_PACKAGE,):
            base = module_parts[1:]
        else:
            add(module, False, line, function)
            continue
        private = tuple(name for name in names if name.startswith('_') and not name.startswith('__'))
        for target_parts in _internal_targets(base, names, modules):
            add(target_parts, True, line, function, private)
    return edges


def _exception_index(contract, edge):
    """Index of the `allowed` entry covering edge, else None."""
    for index, (importer, target, *where) in enumerate(contract.allowed):
        if (_matches(edge.importer, (importer,)) and _matches(edge.target, (target,))
                and (not where or edge.in_function)):
            return index
    return None


def _breaks(contract, edge):
    """True when edge breaks the contract, ignoring its exceptions."""
    if contract.scope == 'module' and edge.in_function:
        return False
    if contract.scope == 'registration' and edge.function not in ('', REGISTER_FUNCTION):
        return False
    if not edge.internal:
        return any(edge.target == name or edge.target.startswith(f'{name}.') for name in contract.external_never)
    if _matches(edge.target, contract.never) or (edge.private and _matches(edge.target, contract.never_private)):
        return True
    return contract.only is not None and not _matches(edge.target, contract.only)


def check(contracts=CONTRACTS):
    """{'n_modules', 'n_imports', 'violations': {contract: ['importer:line -> target', ...]}, 'stale': [...]}; stale
    = importer patterns matching no module and exceptions no import used (a rule out of date with the code)."""
    modules = _module_files()
    names = [_module_name(parts, modules) for parts in modules]
    edges = _package_edges(modules)
    violations, stale = {}, []
    for contract in contracts:
        used = set()
        importers = {name for name in names
                     if _matches(name, contract.importers) and not _matches(name, contract.skip)}
        for edge in edges:
            if edge.importer not in importers:
                continue
            if not _breaks(contract, edge):
                continue
            index = _exception_index(contract, edge)
            if index is None:
                where = ' (inside a function)' if edge.in_function else ''
                violations.setdefault(contract.name, []).append(
                    f'{edge.importer}:{edge.line} -> {edge.target}{where}')
            else:
                used.add(index)
        if not any(_matches(name, contract.importers) for name in names):
            stale.append(f"{contract.name}: importers {', '.join(contract.importers)} match no module")
        stale.extend(f'{contract.name}: exception {exception!r} is not used by any import'
                     for index, exception in enumerate(contract.allowed) if index not in used)
    return {'n_modules': len(modules), 'n_imports': len(edges), 'violations': violations, 'stale': stale}


def rule_text(name, contracts=CONTRACTS):
    """The rule text of the contract called name."""
    return next(contract.rule for contract in contracts if contract.name == name)
