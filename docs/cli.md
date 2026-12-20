# Command-line reference

Use `lag-opt --help` for the parser's complete help and defaults.
`python -m lag_opt_lib` accepts the same arguments. Coordinates must be
finite; positive counts and step sizes are required. Invalid input is
reported before the run directory is created.

## Job and backend

| Option | Default | Meaning |
| --- | --- | --- |
| `--job_type` | `opt` | `opt` for geometry optimization; `ts_lag` for path optimization |
| `--calc_type` | `1` | `1` for the analytic potential; `0` for molecular calculations |
| `--model_software` | `mace_model` | Molecular backend: `mace_model` or `rdkit` |
| `--xyz_file_init_geom` | None | XYZ input for molecular geometry optimization |
| `--xyz_r_p` | None | XYZ file whose first two frames are molecular path endpoints |
| `--ml_model_path` | None | Trusted MACE model file; required for MACE molecular jobs |
| `--opt_type` | `0` | Molecular path endpoint optimizer: `0` built-in, `1` ASE with MACE |
| `--input_dir` | `./inputs` | Legacy argument; currently not used to resolve input files |
| `--output_dir` | `./outputs` | Parent for the newly created `run-*` directory |
| `--all_path_e_file` | None | New path-energy file; by default it is in the run directory |

`--opt_type 1` is only supported for molecular MACE path jobs. The
`--input_dir` default does not require the directory to exist: specify input
files explicitly.

## Geometry optimization

| Option | Default | Meaning |
| --- | --- | --- |
| `--init_geom X Y` | `0.1 0.1` | Initial analytic geometry |
| `--step_size_g_opt` | `0.0001` | Steepest-descent step size |
| `--eps_g_opt` | `1e-9` | Absolute energy-change convergence threshold |
| `--max_iter_g_opt` | `500` | Maximum geometry optimization iterations |

## Initial path and optimization

| Option | Default | Meaning |
| --- | --- | --- |
| `--minima1 X Y` | `-1.1659786 1.4766458` | Analytic start point |
| `--minima2 X Y` | `1.1330013 -1.4857527` | Analytic end point |
| `--n_images` | `20` | Analytic interpolation count; for molecular jobs passed to geodesic |
| `--initial_path_type` | `1` | Analytic path: `1` straight; `0` through `--special_point` |
| `--special_point X Y` | `0.1 0.1` | Intermediate point for analytic path type 0 |
| `--geodesic_code` | Current directory | Working directory for the molecular geodesic executable |
| `--step_size_l_opt` | `0.0001` | Path-optimization step size |
| `--max_iter_l_opt` | `500` | Maximum path iterations |
| `--eps_l_opt` | `1e-9` | Path convergence threshold |
| `--convergence_type` | `1` | `0` path-coordinate change; `1` absolute maximum-energy change |
| `--action_type` | `1` | `0` exponential or `1` quadratic displacement term |
| `--a` | `200` | Coefficient in the displacement term |
| `--path_grad_type` | `1` | `0` full or `1` perpendicular energy-gradient components |

For molecular paths, `geodesic_interpolate` must be on `PATH`. Its exit
status and generated geometry are checked. See
[methods and limitations](methods.md) for interpretation.

## Remeshing

| Option | Default | Meaning |
| --- | --- | --- |
| `--re_meshing_type` | `2` | `0` off; `1` remesh; `2` remesh and weight spring coefficients |
| `--re_mesh_frequency` | `1` | Remesh every N path iterations |
| `--change_factor` | `0.1` | Controls the coefficient weighting for remeshing type 2 |

The implementation skips remeshing with a warning when the maximum is an
endpoint or there are fewer than three interior images.

## Plots

| Option | Default | Meaning |
| --- | --- | --- |
| `--x_min`, `--x_max` | `-2`, `2` | Analytic contour x bounds |
| `--y_min`, `--y_max` | `-2`, `2` | Analytic contour y bounds |
| `--delta` | `0.07` | Analytic contour grid spacing |
| `--lag_opt_plot_type` | `1` | Analytic path: `0` final contour; `1` animated GIF |
| `--frame_frequency` | `1` | Include every Nth analytic path in the GIF |
| `--frames_per_second` | `1` | GIF playback rate |
| `--nth` | `10` | Plot every Nth molecular path energy profile |

For output filenames, see [inputs and outputs](inputs-outputs.md). The
[gallery](examples.md) shows plots generated from real runs.
