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
workflow artifact. Pull requests and non-`master` pushes only build the site;
they do not publish it.

## GitHub Pages

The site is intended for
[kumaranu.github.io/lag_opt_ts](https://kumaranu.github.io/lag_opt_ts/).
An administrator must first open the repository's **Settings > Pages** and
select **GitHub Actions** as the build and deployment source. The site will
be available only after this setup and a successful deployment.

On a push to `master` or a manually dispatched workflow on `master`, the
deployment job waits for the documentation build and both test jobs, then
publishes the generated site to the `github-pages` environment. Environment
protection rules may require approval. A pull request's documentation can
instead be downloaded from its Actions run as the `documentation` artifact.
