# Development and CI

## Tests

```bash
python -m pip install -e ".[test]"
python -m unittest discover -s tests -p 'test_*.py' -v
```

Tests cover analytic gradients and convergence, path remeshing, input
validation, outputs, RDKit, and real geodesic execution. The real MACE test
is opt-in; after installing `.[mace]`:

```bash
LAG_OPT_TEST_MACE=1 python -m unittest discover -s tests -p 'test_mace_integration.py' -v
```

On Windows PowerShell, set `$env:LAG_OPT_TEST_MACE = '1'` before running the
test. The normal suite skips this test when the variable is unset.

## Regenerate and build the documentation

Install the combined dependencies as described in
[installation](installation.md), then run:

```bash
python scripts/generate_doc_examples.py
python -m mkdocs build --strict
python -m mkdocs serve
```

The generator executes every gallery command with a headless plotting
backend in temporary output directories. It verifies each image, checks that
the animation has multiple frames, and writes the generated commands and
images to the documentation source. Failures propagate rather than leaving a
successful build. Geodesic interpolation can vary between runs, and images
may also differ across dependency versions.

GitHub Actions runs the unit and MACE tests, regenerates every gallery case,
builds the site in strict mode, and uploads the built `site/` directory as a
workflow artifact. This workflow does not automatically publish a website.
