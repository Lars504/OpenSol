# open_sol/io — conventions & gotchas

Read the first section always, then those of the files you touch (`grep '^#'`). Root rules: structure_conventions.md.
What a format holds is in the module headers and docstrings; for users: `describe('results')`.

## Writing and reading
- Write through a temporary file + replace (`_write_atomic`, `_write_npz`, `write_json`, `save_model`; its name is this
  writer's own: `core.shared_file.partial_path`). A file that several processes change (self-test cache, settings of the
  browser windows) is read again and written under `core.shared_file.exclusive_lock`. Only
  `save_results` writes in place: it deletes the old summary.json first and writes the new one last, so a summary.json
  vouches for every file it lists, and `load_results` reads only those.
- Writers and readers are pairs that list the saved entries by name. A new FieldData attribute, result kind or metadata
  key is added on both sides, else it is lost on loading:
  - `export_result` / `export_curve_plots` with `read_curve_data`;
  - `_results_arrays` with `_read_arrays`, and `ResultsArchive`, which reads single entries through the same helpers;
  - `_snapshot_field_entries` with `_snapshot_fields`;
  - `stack_io.write_stack` with `read_stack`; a new key there is a field of ProcessStack / StackLayer.
- CSV metadata is read back as JSON where it parses; the writer quotes a text like '1' or 'true' for that. Only the keys
  in `_CSV_TEXT_KEYS` are never decoded, so a key whose text people write by hand belongs there.

## Run directories (`results_io.py`)
- `running.json` (`io.run_status`) belongs to a run under way; `save_results` deletes it after writing summary.json. A
  folder with both files holds the results of an EARLIER run: whoever reads results there says so.
- Exports: a feature result with 'export_file' and 'export_text' is written into the run directory by `save_results`. A
  new file export uses these two keys, never a writer in a physics module, since physics never imports io. A binary file
  goes as 'export_bytes', kept in no other file and only from the last value of a sweep.
  - Build the text through the shared function: Touchstone by `core.sparameters.sparameter_result`, SPICE by
    `model.definition_helpers.subckt_export`.
  - A callback names the file '<feature><ext>'. `Session.feature_result` renames it when two physics have a feature of
    that name (`definition_helpers.run_export`), so live, saved and loaded results carry the written name. The help text
    of a new export feature reuses `EXPORT_CLASH_NOTE`.
  - A feature that reads a file keeps a copy of it by the same two keys (a large one: 'export_copy', its path, instead
    of the text) and names the parameter that holds the path in
    'export_param': the saved model.json then points to the copy, the spec in memory keeps the typed path.
- Non-finite floats are saved as 'nan' / 'inf' / '-inf'. Loading turns them back only in the numeric slots that
  `loaded_summary` names: add a new non-finite slot there (whole trees: `_NUMERIC_SUMMARY_TREES`), else a loaded run
  holds strings where a live one holds floats. Result scalars and table cells: `_restore_nonfinite`. Digests keep the
  strings on purpose.
- `RESULTS_FORMAT_VERSION` 2 stores the cells of polar / spherical fields and each different grid once
  (`mapped_grid/<digest>`). Pictures are painted on read, so a change of the painting changes old results too. Version 1
  files hold pictures and stay readable.
- A field of one value everywhere is stored as one number: read array entries of a field through `_read_values`.
- Display images (`FieldData.display`): an older save without the entry loads with none and shows its values as they
  are.

## Fab files (`fab_export.py`, `fab_import.py`, `layout_tools.py`; layouts: model sub file "Fab layouts")
- Only GDSII and Gerber write coordinates on an integer grid; the default chord tolerance of `api.export_layout` follows
  that grid.
- The importer reads the conventions of the writer back: a change of holes, layers or units in `fab_export` changes
  `fab_import`. Holes are keyholes in GDSII and Gerber, separate loops in DXF (even-odd) and SVG (fill rule).
- Layer names do not survive GDSII ('L/D' come back) nor DXF (upper case).
- Every reader ends in `_region`, exact booleans at read time. What it skips becomes a note; what it cannot read
  correctly raises ValueError.
- Gerber: every contour of a G36 / G37 region is its own operand, and they unite.
- DXF ELLIPSE coordinates are world coordinates: never apply the mirror of extrusion (0, 0, -1) to them, as the other
  entities need it.
- `layout_tools` imports only `klayout.db.Region`, inside a function. Cells and ports are used by the attributes they
  offer, ports through kfactory's d... values, which are micrometres for both kinds of port.
- Not written: OASIS, STEP / IGES (no 3D booleans).
