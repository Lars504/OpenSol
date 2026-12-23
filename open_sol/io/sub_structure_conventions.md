# open_sol/io — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). File formats and results IO. Current state, no changelog.

- Every file is written through '<file>.partial' + replace (`_write_atomic`: text and the .csv exports, `_write_npz`,
  `write_json`, `save_model`), except inside `save_results` (`atomic=False`), which deletes the old summary.json first and writes it
  last: a summary.json present vouches for every file its 'files' lists, and `load_results` reads only those.
- Writers and readers are pairs: `export_result` / `export_curve_plots` with `read_curve_data` (`_result_plots` draws
  a read result through `analytic.result_curves`, as the GUI result views do), `_results_arrays` with `_read_arrays`,
  `_snapshot_field_entries` with `_snapshot_fields` (`ResultsArchive` reads single field / result entries of
  results.npz through the same `_field_record` / `_join_result`); each lists the saved entries (FieldData attributes, result kinds,
  CSV metadata keys) explicitly, so a new one is added on both sides. Text metadata that must not be JSON-decoded is a `_CSV_TEXT_KEYS` key.
- A snapshot field's display image (`FieldData.display`, model sub file "Analysis values vs display images") is saved as
  `<field>/display` with metadata 'display' {'reduction'} (`_display_entry`; only uniform pixels over the field's own
  extent, else ValueError) and rebuilt from the field on load; files without the entry (older saves) load with none,
  so their values are shown as they are.
- Exports: a feature result carrying 'export_file' (a plain file name) and 'export_text' is written into the run
  directory by `save_results` (`_write_exports`, summary files.exports; the Touchstone .sNp of the sparameters features
  and of em_fdfd_3d's touchstone feature, all through `core.sparameters.sparameter_result`; the SPICE .sub of the potential / magnetic matrix features, all through
  `model.definition_helpers.subckt_export`): a new file export uses these keys, never a writer of its own in a physics module (physics never imports
  io). The text stays in the result too (results.npz), so a loaded run can rewrite it. Names: a callback sets
  '<feature><ext>'; `Session.feature_result` (the only caller of result callbacks) renames it
  '<physics>.<feature><ext>' when another physics of the run has a built feature of the same name
  (`definition_helpers.run_export` / `run_export_file`: every claimant, so two physics never overwrite each other's
  file, and single-physics / distinct-name runs keep the plain name); live, saved and loaded results carry the written
  name. A renamed SPICE .sub also renames its `.subckt` / `.ends` to the stem with '.' -> '_' (`<physics>_<feature>`,
  `core.circuit_export.rename_subckt`), so both files fit one netlist; Touchstone text holds no feature name. Help
  texts state the rule through `definition_helpers.EXPORT_CLASH_NOTE` (a new export feature reuses it).
  `_write_exports` still raises on a duplicate (a callback whose stem is not its feature name).
- Non-finite floats: `json_safe` writes 'nan' / 'inf' / '-inf'; loading maps them back to floats only in the numeric
  slots `load_summary` names (whole slots of numeric records: `_NUMERIC_SUMMARY_TREES`; and result scalars / table
  cells, `_restore_nonfinite`), so those match live while digests keep the strings. A new non-finite numeric summary
  slot is added to `load_summary` (`loaded_summary`: the same on a live run's summary dict), else loaded runs differ
  from live ones (iteration_history, the core.iteration_log curves, is a `_NUMERIC_SUMMARY_TREES` slot: a diverged
  loop records inf / nan). Export metadata (.npz / .csv '#' lines) is Python JSON: NaN / Infinity tokens, read back by
  json.loads.
- Fab files (`fab_export.write_layout` of a model.fab_layout Layout; api.export_layout): GDSII, DXF R12, SVG are one
  file of all layers; Gerber and STL are one file per layer ('<stem>_<layer>.<ext>', names made file-safe and
  unique). Coordinates are written on an integer grid only in GDSII (database unit) and Gerber (FSLAX46Y46, mm), so
  the default chord tolerance follows that grid (api `export_layout`). GDSII and Gerber regions take no holes: they
  go through `polygon_booleans.hole_free_polygons` (keyholes; GDSII bisects above 8190 points); DXF and SVG keep
  holes as separate loops (SVG fill-rule evenodd). Floats are passed through `float()` before formatting (numpy
  scalars print differently). OASIS and STEP / IGES are not written (no 3D booleans).
- Process stack files (`stack_io.write_stack` / `read_stack`, a pair; format: `model.process_stack` header, its only
  description): to_dict leaves entries at their default out, unknown and repeated keys are errors, and a stack is
  checked on both ways, so a written file always reads back. A new key is a field of ProcessStack / StackLayer.
- Layout cells in memory (`layout_tools.read_cell`: klayout.db Cell / Layout, kfactory, gdsfactory -> the same Layout
  and `LayoutPort`s): only `klayout.db.Region` is imported (inside a function); everything else is used by the
  attributes the objects offer. Ports are read through kfactory's d... values, micrometres for a database-unit and a
  micrometre port alike. The path of a file goes through `read_layout`.
  `read_shapes` gives the Layout alone (api.check_layout).
- Fab imports (`fab_import.read_layout` -> a model.fab_layout Layout, metres): each reader returns per layer one
  region (`_region`: exact booleans, so overlaps and holes are resolved at read time) and appends a note for anything
  it skips; what it cannot read correctly (aperture macros, several GDS top cells without `cell` (top cells in `GDS_META_CELLS`, e.g. KLayout's `$$$CONTEXT_INFO$$$`, or
  drawing no shapes are skipped first; a note names only the skipped non-metadata cells), a DXF / STL / SVG
  without a length unit where one is required, ...) raises ValueError. Region rules differ per format and are the
  writers' conventions read back: GDS union per layer / datatype, DXF even-odd per layer (holes as inner
  polylines), SVG per element fill-rule (`boolean(nonzero=...)`) and y flipped, Gerber polarity in file order.
  GDS layers come back as 'L/D' names (the export writes numbers, not names), DXF names upper case. Gerber: every
  contour of a G36/G37 region is its own operand (they unite), arcs need G75 first, coordinates without D code repeat
  the last operation. SVG: `<style>` sheets apply with simple selectors only (tag, .class, #id; others that set a
  fill raise). DXF ELLIPSE coordinates are world coordinates: the OCS mirror of extrusion (0, 0, -1) is not applied.
