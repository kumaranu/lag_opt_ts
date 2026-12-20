# Inputs and outputs

## Molecular XYZ input

Molecular geometry optimization uses `--xyz_file_init_geom` and reads the
first frame. A molecular path uses `--xyz_r_p` and reads the first two frames
as reactant and product. Each frame has an atom count, a comment line, and
one element symbol and three Cartesian coordinates per atom:

```text
3
Water
O 0.00 0.00 0.00
H 0.96 0.00 0.00
H -0.24 0.93 0.00
```

Coordinates must be finite. For paths, the two frames must contain the same
atoms in the same order. Geodesic output is checked against that ordering.
Coordinates are in Angstrom for the molecular examples.

MACE additionally requires a compatible model file via `--ml_model_path`.
Only use trusted files; model loading can execute code. The bundled
double-precision CPU model and example coordinates are test fixtures, not a
general-purpose model for arbitrary molecules.

## Output directory

Every run creates a new `run-*` directory under `--output_dir` (default
`./outputs`) and prints its path. The default repository-root output directory
is ignored by Git. Existing runs are not overwritten.

| File | When written | Contents |
| --- | --- | --- |
| `lag_opt.log` | All jobs | Arguments and optimization log |
| `optimization.png` | Geometry optimization | Analytic contour and path, or molecular energy versus iteration |
| `lag_path.png` | Analytic path, plot type 0 | Final path on the analytic contour |
| `lag_opt_path.gif` | Analytic path, plot type 1 | Animated path evolution |
| `lag_paths.png` | Molecular path | Energy profiles versus path distance |
| `all_path_e.txt` | Path optimization | One row of energies, including endpoints, per iteration |
| `output_path.txt` | Path optimization | Final interior path coordinates |
| `path_dists.txt` | Path optimization | Path distances per iteration |
| `lag_opt_path.txt` | Analytic path | Flattened interior coordinates per iteration |

`--all_path_e_file` selects a different path for the path-energy file. Its
parent must already exist and the file must not exist. See
[examples and plots](examples.md) for visual outputs.

RDKit UFF energies are in kcal/mol and gradients in kcal/(mol Angstrom).
For the included MACE models, energies are in eV and gradients are in
eV/Angstrom. Analytic energies use the units of the defined potential.
