
More details regarding the theory will be updated on the overleaf
link (https://www.overleaf.com/read/gcghnxkvqnms).


# Lagrangian path optimization

This code performs the following two tasks:
* [Geometry optimization](#Geometry-optimization)
* [Lagrangian path optimization](#Lagrangian-path-optimization)

## Geometry optimization
1. You will need an initial molecular geometry
2. Energy and force calculator

## Lagrangian path optimization
1. You will need a reactant and a product geometry.
2. Geodesic code will be used to obtain an initial path connecting the reactant and the products.
3. Multiple options are provided to define the Lagrangian that is minimized to obtain the transition state geometry.


* [Installation](#installation)
* [Usage](#usage)
* [Contributing](#contributing)
* [License](#license)

## Installation

Clone the repository and create a Python environment. CI tests Python 3.11.
For the analytic examples, install the runtime dependencies:

```bash
python -m pip install numpy matplotlib imageio
```

Molecular calculations need additional dependencies. For MACE, install a
compatible MACE environment as described in the [vendored MACE README](lag_opt_lib/mace-main/README.md)
and provide a model with `--ml_model_path`.

## Usage

Run `python main.py` for the default analytic geometry optimization and
contour plot. Use `python main.py --help` to see all options. On systems with
Bash, `./make.bash` forwards the same options and can be called from another
directory.

For example, to choose an analytic starting point or optimize a path:

```bash
python main.py --init_geom 0.1 0.1
python main.py --job_type ts_lag --minima1 -1.2 1.4 --minima2 1.1 -1.5 --lag_opt_plot_type 0
```

For RDKit UFF geometry optimization, install RDKit and Open Babel
(`python -m pip install rdkit openbabel-wheel`) and run:

```bash
python main.py --calc_type 0 --model_software rdkit --xyz_file_init_geom molecule.xyz
```

RDKit energies are in kcal/mol and gradients in kcal/(mol Angstrom). Open Babel
infers bonds from each geometry, so connectivity may change between evaluations.
UFF is not a reactive potential; use caution interpreting bond-changing paths.
RDKit path optimization uses `--opt_type 0` and also requires the external
geodesic interpolation software. Molecular path jobs require `--xyz_r_p`
pointing to an XYZ file whose first two frames are the reactant and product
with matching atom order. Install the `geodesic_interpolate` Python package
in the active environment and ensure the `geodesic_interpolate` executable
is on `PATH`. `--geodesic_code` optionally selects its working directory;
it defaults to the current directory.

```bash
python main.py --job_type ts_lag --calc_type 0 --model_software rdkit --xyz_r_p endpoints.xyz
```

Each run writes to a new `run-*` subdirectory of `--output_dir` (default:
`./outputs`). The run directory is printed at startup; existing files and
previous runs are preserved.
An optional `--all_path_e_file` sets the path-energy output for a path job;
it must not already exist.

For path optimization, energy convergence uses the absolute change in the
maximum path energy. Remeshing is skipped with a warning when the maximum is
an endpoint or the path has fewer than three interior images.

## Tests

Install NumPy, Matplotlib, ImageIO, RDKit, and Open Babel, then run
`python -m unittest discover -s tests -p 'test_*.py' -v`.
GitHub Actions runs these project tests on pushes and pull requests.
The suite covers analytic gradients, convergence, remeshing, input validation,
and output preservation. Geodesic command tests use a stub executable.

## Contributing

This project is not yet open for contributions from the community!
Contact anukumar94663@gmail.com for more details.

## License

This project is licensed under the MIT License - see the [LICENSE.md](LICENSE.md) file for details.

## Contributors

* Anup Kumar
* Sam Blau

