# Installation

Clone the repository and create an isolated Python environment. CI tests
Python 3.11; the pinned MACE setup has also been tested with Python 3.12.

```bash
git clone https://github.com/kumaranu/lag_opt_ts.git
cd lag_opt_ts
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

On Windows, create the environment with `py -3.11 -m venv .venv`, and
activate it with `.venv\Scripts\activate` in Command Prompt or
`.venv\Scripts\Activate.ps1` in PowerShell. Use `python -m pip install .`
instead of `-e .` for a non-editable install.

The base package installs NumPy, Matplotlib, and ImageIO. It supports the
analytic CLI examples without molecular dependencies.

## RDKit UFF

```bash
python -m pip install -e ".[rdkit]"
```

This installs RDKit and Open Babel. Open Babel infers bonds from each geometry
before the RDKit UFF energy and gradient are evaluated.

## Geodesic interpolation

Molecular path jobs also need the `geodesic_interpolate` executable:

```bash
python -m pip install -e ".[geodesic]"
python -c "import geodesic_interpolate"
geodesic_interpolate --help
```

Run these commands in the activated environment. If the executable is not
found, add that environment's scripts directory to `PATH`. `--geodesic_code`
sets its working directory, not the executable location. Analytic paths and
molecular geometry-only jobs do not require geodesic.

## MACE

Use a fresh Python 3.11 or 3.12 environment. On CPU-only Linux or Windows,
install the CPU PyTorch wheel first:

```bash
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[mace]"
```

The extra installs the official `mace-torch==0.3.3`, PyTorch 2.4.1 and NumPy
below 2 for the included legacy models. The unrelated PyPI package `MACE`
is not this implementation. Other version combinations have not been
validated. CI checks the double-precision CPU model under
`tests/fixtures/mace/`; other models may need different precision or devices.
MACE caches the most recently loaded model within a process.

**Only load trusted model files.** PyTorch model deserialization can execute
arbitrary code.

## Documentation and all examples

For the complete gallery, install RDKit, geodesic, MACE, and MkDocs in the
same environment. The `test` extra includes RDKit and geodesic:

```bash
python -m pip install -e ".[test,mace,docs]"
python scripts/generate_doc_examples.py
python -m mkdocs build --strict
python -m mkdocs serve
```

Preinstall the CPU PyTorch wheel as above if needed. The generator runs real
calculations and writes the gallery images under `docs/assets/examples/`.
Use `python -m pip install -e ".[docs]"` alone to build the already-generated
documentation without rerunning molecular examples. See
[development and CI](development.md).
