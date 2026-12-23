"""Params and tensor forms shared by the chi2_medium / chi3_medium features of em_fdfd_nonlinear and em_fdfd_3d
(tetrahedra): the crystal classes with 'material' (library data) and their labels, the component table of a general
chi(3) and the chi(3) in crystal axes of resolved values."""
from ...model.schema import Param
from ..em.library_nonlinear import MATERIAL_CHOICE
from .tensors import CRYSTAL_CLASSES, chi3_cubic, chi3_general, chi3_isotropic

GENERAL = 'general'
CLASS_CHOICES = (*CRYSTAL_CLASSES, MATERIAL_CHOICE)
CLASS_LABELS = (('3m', '3m (lithium niobate)'), ('-43m', '-43m (gallium arsenide)'),
                ('-42m', '-42m (KDP, zinc germanium phosphide)'), ('-6m2', '-6m2 (gallium selenide)'),
                ('6mm', '6mm (aluminium or gallium nitride)'), ('mm2', 'mm2 (KTP, potassium titanyl phosphate)'),
                ('32', '32 (quartz)'), (GENERAL, 'General (every coefficient)'),
                (MATERIAL_CHOICE, 'From the material (class and coefficients)'))
CLASS_FROM_MATERIAL_HELP = (
    "material: class and d_il of the library material under the selection (describe('materials') lists them with "
    'wavelength, source and uncertainty); validation error without such data or with several materials, overridable '
    'refusal when orientation puts c off the optic axis of the entry, warning when no input wavelength is within 10 % '
    'of the data. The whole selection takes them, also where a later material covers part of it.')
STRENGTH_LABELS = (('n2_beta', 'Kerr index and two-photon absorption'), ('chi3', 'Susceptibility chi3 directly'),
                   (MATERIAL_CHOICE, 'From the material (library data)'))
STRENGTH_FROM_MATERIAL_HELP = (
    "material: n2 and tpa_beta of the library material under the selection, with background_index and "
    "reference_wavelength of that data (own values of those two are replaced, warning); describe('materials') lists "
    'them with source and uncertainty; validation error without such data or with several materials, overridable '
    'refusal when an input lies beyond the two-photon edge from the data, warning when no input wavelength is within '
    '10 % of the data. tensor and orientation stay as set here.')
TENSOR_CHOICES = ('isotropic', 'cubic', GENERAL)
TENSOR_LABELS = (('isotropic', 'Isotropic (glass, amorphous)'), ('cubic', 'Cubic crystal (silicon)'),
                 (GENERAL, 'General (table of components)'))
TENSOR_GENERAL_HELP = 'general: the components of chi3_ratios in crystal axes, rotated by orientation.'
ORIENTED = (('tensor', ('cubic', GENERAL)),)   # visible_if of the orientation of a chi3_medium
CHI3_RATIOS = Param(
    'chi3_ratios', 'table', None, label='Components', optional=True, visible_if=(('tensor', (GENERAL,)),),
    columns=(('component', ''), ('Kerr ratio', '1'), ('two-photon ratio', '1')),
    help='tensor general (required): rows [ijkl, kerr_ratio, tpa_ratio], ijkl the four digits of the crystal axes (1 '
         'x, 2 y, 3 z; i = polarisation, jkl = fields; e.g. 1122): chi_ijkl = kerr_ratio Re(chi_xxxx) + j tpa_ratio '
         'Im(chi_xxxx), chi_xxxx from strength (chi3 with chi3_real = 1 and chi3_imag = -1: the ratios are chi3 in '
         'm^2/V^2, the second one its loss). A row also sets the permutations of jkl (intrinsic permutation symmetry); '
         'a different value for one of them is an error; components without a row are 0. Isotropic: 1111, 2222, 3333 = '
         '1 and 1122, 1133, 2211, 2233, 3311, 3322 = 1/3.',
    tip='The non-zero components of the third-order tensor in the axes of the crystal, one per line: four digits that '
        'name the component (1 for x, 2 for y, 3 for z; the first digit is the direction of the response), then its '
        'size relative to the strength given below, for the Kerr effect and for two-photon absorption. Orders of the '
        'last three digits that differ are the same component: give one.\n\nExample:\n1111, 1, 1\n2222, 1, 1\n1122, '
        '0.4, 0.5\n2211, 0.4, 0.5')


def chi3_in_crystal_axes(values, chi_xxxx):
    """(3, 3, 3, 3) chi(3) in crystal axes of resolved chi3_medium values (tensor, anisotropy, chi3_ratios)."""
    if values['tensor'] == 'isotropic':
        return chi3_isotropic(chi_xxxx)
    if values['tensor'] == 'cubic':
        return chi3_cubic(chi_xxxx, values['anisotropy'])
    if not values['chi3_ratios']:
        raise ValueError("tensor 'general' needs the table chi3_ratios: rows [ijkl, kerr_ratio, tpa_ratio], e.g. "
                         '[1111, 1, 1]')
    return chi3_general(values['chi3_ratios'], chi_xxxx)
