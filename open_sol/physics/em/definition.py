"""Model definitions of the EM physics types (registry-discovered): FDTD em_fdtd_ez / _hz (definition_fdtd), FDFD
em_fdfd_ez / _hz (definition_fdfd), cross-section em_modes (definition_modes), body-of-revolution em_fdfd_bor
(definition_bor) and em_fdtd_bor (definition_fdtd_bor), conical k_z em_fdfd_conical (definition_conical), spherically
symmetric em_fdfd_sphere (definition_sphere), on shared helpers (definition_common), with their self-tests."""
from .definition_bloch import register as register_bloch
from .definition_bor import EM_FDFD_BOR, register as register_bor
from .definition_common import DISPERSION_POLE_PARAMS
from .definition_conical import EM_FDFD_CONICAL, register as register_conical
from .definition_fdfd import EM_FDFD_EZ, EM_FDFD_HZ
from .definition_fdtd import EM_FDTD_EZ, EM_FDTD_HZ
from .definition_fdtd_bor import EM_FDTD_BOR, register as register_fdtd_bor
from .definition_modes import EM_MODES, register as register_modes
from .definition_nonlinear import register as register_nonlinear
from .definition_phase_change import register as register_phase_change
from .definition_resonance import register as register_resonance
from .definition_sphere import EM_FDFD_SPHERE, register as register_sphere

__all__ = ['DISPERSION_POLE_PARAMS', 'EM_FDFD_BOR', 'EM_FDFD_CONICAL', 'EM_FDFD_EZ', 'EM_FDFD_HZ', 'EM_FDFD_SPHERE',
           'EM_FDTD_BOR', 'EM_FDTD_EZ', 'EM_FDTD_HZ', 'EM_MODES', 'register']


def _selftest_cases():
    """The FDTD / FDFD SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests import SELFTEST_CASES
    from .selftests_adjoint import ADJOINT_SELFTEST_CASES
    from .selftests_adjoint_backend import ADJOINT_BACKEND_SELFTEST_CASES
    from .selftests_anisotropy import ANISOTROPY_SELFTEST_CASES
    from .selftests_backend import FDTD_BACKEND_SELFTEST_CASES
    from .selftests_bend import BEND_SELFTEST_CASES
    from .selftests_conducting_sheet import CONDUCTING_SHEET_SELFTEST_CASES
    from .selftests_conformal_poles import CONFORMAL_POLE_SELFTEST_CASES
    from .selftests_effective_index import EFFECTIVE_INDEX_SELFTEST_CASES
    from .selftests_eigenfrequency import EIGENFREQUENCY_SELFTEST_CASES
    from .selftests_fdfd import FDFD_SELFTEST_CASES
    from .selftests_fdfd_backend import FDFD_BACKEND_SELFTEST_CASES
    from .selftests_fdfd_conformal import FDFD_CONFORMAL_SELFTEST_CASES
    from .selftests_fdfd_fem import FDFD_FEM_SELFTESTS
    from .selftests_focused_beam import FOCUSED_BEAM_SELFTEST_CASES
    from .selftests_gyrotropy import GYROTROPY_FDFD_SELFTEST_CASES
    from .selftests_harmonic_fdtd import HARMONIC_FDTD_SELFTEST_CASES
    from .selftests_hz import HZ_SELFTEST_CASES
    from .selftests_loss_accounting import LOSS_ACCOUNTING_SELFTEST_CASES
    from .selftests_material_fit import MATERIAL_FIT_SELFTEST_CASES
    from .selftests_mode_ports import MODE_PORT_SELFTEST_CASES
    from .selftests_modes import MODE_SELFTEST_CASES
    from .selftests_operators import OPERATOR_SELFTEST_CASES
    from .selftests_optimization import OPTIMIZATION_SELFTEST_CASES
    from .selftests_polar import POLAR_SELFTEST_CASES
    from .selftests_port_sweep import PORT_SWEEP_SELFTEST_CASES
    from .selftests_precision import PRECISION_SELFTEST_CASES
    from .selftests_quantum import QUANTUM_EM_SELFTEST_CASES
    from .selftests_resonance_region import RESONANCE_REGION_SELFTEST_CASES
    from .selftests_symmetry import SYMMETRY_SELFTEST_CASES
    return [case for cases in (
        SELFTEST_CASES, OPERATOR_SELFTEST_CASES, MODE_SELFTEST_CASES, HZ_SELFTEST_CASES, MODE_PORT_SELFTEST_CASES,
        FDFD_SELFTEST_CASES, FDFD_BACKEND_SELFTEST_CASES, EIGENFREQUENCY_SELFTEST_CASES, FDFD_CONFORMAL_SELFTEST_CASES,
        CONFORMAL_POLE_SELFTEST_CASES, HARMONIC_FDTD_SELFTEST_CASES, ADJOINT_SELFTEST_CASES, OPTIMIZATION_SELFTEST_CASES,
        ADJOINT_BACKEND_SELFTEST_CASES, MATERIAL_FIT_SELFTEST_CASES, EFFECTIVE_INDEX_SELFTEST_CASES,
        CONDUCTING_SHEET_SELFTEST_CASES, BEND_SELFTEST_CASES, SYMMETRY_SELFTEST_CASES, ANISOTROPY_SELFTEST_CASES,
        FDTD_BACKEND_SELFTEST_CASES, PRECISION_SELFTEST_CASES, POLAR_SELFTEST_CASES, FDFD_FEM_SELFTESTS,
        RESONANCE_REGION_SELFTEST_CASES, GYROTROPY_FDFD_SELFTEST_CASES, FOCUSED_BEAM_SELFTEST_CASES,
        QUANTUM_EM_SELFTEST_CASES, LOSS_ACCOUNTING_SELFTEST_CASES, PORT_SWEEP_SELFTEST_CASES)
        for case in cases]


def register(registry):
    """Register the FDTD then the FDFD types (FDTD material Params stay first per name) and the FDTD / FDFD selftest
    loader (_selftest_cases), then em_modes (definition_modes.register), em_fdfd_bor (definition_bor.register),
    em_fdtd_bor (definition_fdtd_bor.register), em_fdfd_conical (definition_conical.register) and em_fdfd_sphere
    (definition_sphere.register)."""
    # em_modes last, so the FDTD material Params stay the first per name (Registry.material_property_params)
    registry.register_physics(EM_FDTD_EZ)
    registry.register_physics(EM_FDTD_HZ)
    registry.register_physics(EM_FDFD_EZ)
    registry.register_physics(EM_FDFD_HZ)
    registry.register_selftests(_selftest_cases)
    register_resonance(registry)   # resonance_monitor: its self-tests
    register_bloch(registry)       # Bloch k (A6): its self-tests
    register_nonlinear(registry)   # nonlinear_medium (C5): Kerr / TPA self-tests
    register_phase_change(registry)   # phase_change_medium (C5): its self-tests
    register_modes(registry)
    register_bor(registry)         # em_fdfd_bor (symmetry 2.3): BOR self-tests
    register_fdtd_bor(registry)    # em_fdtd_bor (symmetry 2.3): its self-tests
    register_conical(registry)     # em_fdfd_conical (symmetry 2.9): conical CPU and model-run self-tests
    register_sphere(registry)      # em_fdfd_sphere (1D spherical multipoles): its self-tests
