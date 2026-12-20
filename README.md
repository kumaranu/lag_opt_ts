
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

1. Clone this repository.
2. Install the required dependencies with `npm install`.
3. Run the project with `npm start`.

## Usage

Run `python main.py` for the default analytic geometry optimization and
contour plot.

For RDKit UFF geometry optimization, install RDKit and Open Babel
(`python -m pip install rdkit openbabel-wheel`) and run:

```bash
python main.py --calc_type 0 --model_software rdkit --xyz_file_init_geom molecule.xyz
```

RDKit energies are in kcal/mol and gradients in kcal/(mol Angstrom). Open Babel
infers bonds from each geometry, so connectivity may change between evaluations.
UFF is not a reactive potential; use caution interpreting bond-changing paths.
RDKit path optimization uses `--opt_type 0` and also requires the external
geodesic interpolation software.

Each run writes to a new `run-*` subdirectory of `--output_dir` (default:
`./outputs`). The run directory is printed at startup; existing files and
previous runs are preserved.

For path optimization, energy convergence uses the absolute change in the
maximum path energy. Remeshing is skipped with a warning when the maximum is
an endpoint or the path has fewer than three interior images.

## Tests

Install NumPy, Matplotlib, ImageIO, RDKit, and Open Babel, then run
`python -m unittest discover -s tests -p 'test_*.py' -v`.
GitHub Actions runs these project tests on pushes and pull requests.

## Contributing

This project is not yet open for contributions from the community!
Contact anukumar94663@gmail.com for more details.

## License

This project is licensed under the MIT License - see the [LICENSE.md](LICENSE.md) file for details.

## Contributors

* Anup Kumar
* Sam Blau

