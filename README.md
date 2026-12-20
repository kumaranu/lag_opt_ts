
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
* [Documentation](#documentation)
* [Contributing](#contributing)
* [License](#license)

## Installation

Clone the repository and create a Python virtual environment. CI uses
Python 3.11. From the repository directory:

```bash
git clone https://github.com/kumaranu/lag_opt_ts.git
cd lag_opt_ts
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

On Windows, use `py -3.11 -m venv .venv`, then activate it with
`.venv\Scripts\activate` in Command Prompt or `.venv\Scripts\Activate.ps1` in
PowerShell before installing the package. The base dependencies install
NumPy, Matplotlib, and ImageIO for analytic calculations.
The `requirements*.txt` files remain available as editable-install shortcuts
when run from the repository directory. Use `python -m pip install .` instead
of `-e .` for a non-editable installation.

For molecular calculations using RDKit UFF, install the additional RDKit and
Open Babel dependencies (this also installs the base requirements):

```bash
python -m pip install -e ".[rdkit]"
```

### Geodesic interpolation

Molecular path jobs also require the
[geodesic-interpolate](https://github.com/virtualzx-nad/geodesic-interpolate)
package and its command-line executable:

```bash
python -m pip install -e ".[geodesic]"
python -c "import geodesic_interpolate"
geodesic_interpolate --help
```

Run both commands in the activated environment. If the last command is not
found, make sure that environment's scripts directory is on `PATH`. The
optional `--geodesic_code` argument selects the executable's working
directory, not the executable itself; it defaults to the current directory.
The executable's exit status is checked, and its output is isolated per call.
Analytic paths and molecular geometry-only jobs do not need geodesic.

### MACE

Install the optional MACE dependencies in a fresh Python 3.11 or 3.12
environment. For CPU-only Linux or Windows, install the CPU PyTorch wheel
first to avoid downloading CUDA dependencies:

```bash
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[mace]"
```

The extra installs the official `mace-torch` distribution, pinned to version
0.3.3 with PyTorch 2.4.1 and NumPy below 2 for compatibility with the included
legacy models. The unrelated PyPI package named `MACE` is not this
implementation. Other MACE, PyTorch, and Python versions have not been
validated. Provide a compatible model with `--ml_model_path` for molecular
MACE jobs. CI verifies `tests/fixtures/mace/MACE_model_cpu_double.model` on CPU;
other models may require different devices or precision. Only load models
from trusted sources: PyTorch model deserialization can execute code.

MACE energy evaluations and ASE endpoint optimizations reuse the most recently
loaded model within the process. A change to the model file, device, or
precision causes it to be loaded again.

## Usage

Run the following examples from the repository directory with the environment
activated. Use `lag-opt --help` to see all options. The installed command also
works from other directories; `python -m lag_opt_lib` is an alternative. The
`lag_opt_lib` Python import name remains available, as does the legacy
`python main.py` entry point from the repository after installation.

For an analytic geometry optimization or path optimization:

```bash
lag-opt --init_geom 0.1 0.1
lag-opt --job_type ts_lag --minima1 -1.2 1.4 --minima2 1.1 -1.5 --lag_opt_plot_type 0
```

For RDKit UFF geometry optimization using the included water geometry:

```bash
lag-opt --calc_type 0 --model_software rdkit \
    --xyz_file_init_geom tests/fixtures/examples/water.xyz --max_iter_g_opt 3
```

RDKit energies are in kcal/mol and gradients in kcal/(mol Angstrom). Open Babel
infers bonds from each geometry, so connectivity may change between evaluations.
UFF is not a reactive potential; use caution interpreting bond-changing paths.

With geodesic installed, run a short molecular path example:

```bash
lag-opt --job_type ts_lag --calc_type 0 --model_software rdkit \
    --xyz_r_p tests/fixtures/examples/water-endpoints.xyz --n_images 5 \
    --max_iter_g_opt 3 --max_iter_l_opt 2 --step_size_l_opt 0.000001 \
    --re_meshing_type 0 --path_grad_type 0 --nth 1
```

Molecular path jobs require `--xyz_r_p` pointing to an XYZ file whose first two
frames contain the reactant and product in matching atom order. RDKit path jobs
use `--opt_type 0` (the default). The short water examples demonstrate setup;
their iteration limits do not establish convergence or a physical transition
state.

Each run writes to a new `run-*` subdirectory of `--output_dir` (default:
`./outputs`). The run directory is printed at startup; existing files and
previous runs are preserved. The default repository-root `outputs` directory
is created as needed and ignored by Git.
An optional `--all_path_e_file` sets the path-energy output for a path job;
it must not already exist.

Geometry runs save `optimization.png`. Analytic path runs save either
`lag_path.png` or `lag_opt_path.gif`; molecular paths save `lag_paths.png`.

For path optimization, energy convergence uses the absolute change in the
maximum path energy. Remeshing is skipped with a warning when the maximum is
an endpoint or the path has fewer than three interior images.

## Documentation

The [documentation](docs/index.md) covers installation, methods, inputs,
outputs, the CLI, and Python API. The [example gallery](docs/examples.md)
shows generated plots for analytic, RDKit, and MACE geometry and path jobs,
including an analytic animation. Once GitHub Pages is enabled, the published
site is [kumaranu.github.io/lag_opt_ts](https://kumaranu.github.io/lag_opt_ts/).

![Analytic path example](docs/assets/examples/analytic-path.png)

To build the documentation locally:

```bash
python -m pip install -e ".[docs]"
python -m mkdocs build --strict
python -m mkdocs serve
```

To regenerate all gallery plots, install `.[test,mace,docs]` and run
`python scripts/generate_doc_examples.py`; see
[documentation development](docs/development.md) for details. CI regenerates
the examples and uploads the built site as a workflow artifact; successful
`master` builds also deploy it to GitHub Pages.

## Tests

Install the test dependencies and run the suite:

```bash
python -m pip install -e ".[test]"
python -m unittest discover -s tests -p 'test_*.py' -v
```

GitHub Actions runs these project tests on pushes and pull requests.
The suite covers analytic gradients, convergence, remeshing, input validation,
and output preservation. It also exercises a molecular path with the real
geodesic executable; other geodesic command tests use a stub.
The separate MACE CI job checks the included CPU double-precision model's
energy, gradient, and model caching. To run it locally after installing
`.[mace]`:

```bash
LAG_OPT_TEST_MACE=1 python -m unittest discover -s tests -p 'test_mace_integration.py' -v
```

## Contributing

This project is not yet open for contributions from the community!
Contact anukumar94663@gmail.com for more details.

## License

This project is licensed under the MIT License.

## Contributors

* Anup Kumar
* Sam Blau

