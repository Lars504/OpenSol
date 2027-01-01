"""Headless quickstart (no GUI): load a model -> check (CPU) -> run (GPU) -> Results, the path agents use. The CLI
equivalent: python -m open_sol check model.json, then python -m open_sol run model.json --figures --html."""

import os
import sys

import numpy as np

EXAMPLES = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(EXAMPLES))   # not needed after pip install -e .

from open_sol import api

# python -m open_sol describe examples lists every example
spec = api.load(os.path.join(EXAMPLES, 'em', 'dielectric_scattering.json'))
spec.study.settings['duration'] = 100e-15    # edit the spec like any dataclass (api.save writes it to a JSON file)

report = api.check(spec, out_dir='headless_run_out')   # issues, mesh and step estimate -> check.json
if report['n_errors']:
    sys.exit('\n'.join(f"{issue['node']}: {issue['message']}" for issue in report['issues']
                       if issue['level'] == 'error'))
print(f"check: {report['status']}, {report['mesh']['n_cells']:,} cells, ~{report['study']['n_steps']} steps")

# summary.json, log.txt, results.npz, figures/ and an interactive web page (animated modes of an eigenfrequency study);
# progress=True prints short lines while it runs
with api.run(spec, out_dir='headless_run_out', progress=True, figures=True, html=True) as results:
    print(f'run: {results.status}; fields {results.field_names()}; results {results.result_names()}')
    print(f"web page: {results.summary()['files']['pages']}")
    probe = results.result('em.transmission_probe')   # dict: t [s], values ({probe['unit']})
    peak = int(np.argmax(np.abs(probe['values'])))
    print(f"behind the cylinder |E_z| peaks at {probe['t'][peak] * 1e15:.1f} fs: "
          f"{abs(probe['values'][peak]):.3g} {probe['unit']}")
    ez = results.field('em.ez')   # FieldData: values float32 (nx, ny), extent [m]
    print(f'final |E_z| max {np.abs(ez.values).max():.3g} V/m')
