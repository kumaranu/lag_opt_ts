# Quickstart

Run commands from the repository root in an environment installed according
to [installation](installation.md). `lag-opt --help` lists all options;
`python -m lag_opt_lib` is an alternative to the installed `lag-opt` command.
The repository also retains `python main.py` as a compatibility entry point.

## Analytic geometry

```bash
lag-opt --init_geom 0.1 0.1 --step_size_g_opt 0.001 --max_iter_g_opt 150
```

The command prints the new run directory. `optimization.png` contains the
optimization path over the potential. See the [plot and full example](examples.md#analytic-geometry-optimization).

## Analytic path

```bash
lag-opt --job_type ts_lag --n_images 12 --max_iter_l_opt 20 \
  --eps_l_opt 0 --re_meshing_type 0 --lag_opt_plot_type 0
```

`lag_path.png` shows the final path. Use `--lag_opt_plot_type 1` for the
animated `lag_opt_path.gif`. Both are shown in the
[gallery](examples.md#analytic-path-optimization).

## Molecular calculations

After installing RDKit and Open Babel:

```bash
lag-opt --calc_type 0 --model_software rdkit \
  --xyz_file_init_geom tests/fixtures/examples/water.xyz --max_iter_g_opt 12
```

For molecular paths, install geodesic as well and supply a two-frame XYZ
file using `--xyz_r_p`. For MACE, choose `--model_software mace_model` and
provide a trusted `--ml_model_path`. Complete commands and output plots for
both backends are in [examples and plots](examples.md).

Every job creates a separate `run-*` subdirectory of `--output_dir`, whose
default is `./outputs`. Existing runs are preserved. The short examples are
not convergence or transition-state validations.
