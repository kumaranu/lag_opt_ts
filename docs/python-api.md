# Python API

The installed import name is `lag_opt_lib`. The command-line interface is the
primary supported workflow; modules also expose numerical helpers.

## Energy and gradients

```python
import numpy as np
from lag_opt_lib.energy_and_grad import get_e_and_e_grad

energy, gradient = get_e_and_e_grad(np.array([0.1, 0.1]), calc_type=1)
print(energy[0], gradient)
```

`calc_type=1` evaluates the two-dimensional analytic potential.
`calc_type=2` evaluates a harmonic potential through the Python API; the CLI
does not expose it. Analytic inputs may be a point of shape `(2,)` or a batch
of shape `(n, 2)`.

For molecules, use `calc_type=0`, atomic symbols, and either
`model_software='rdkit'` or `model_software='mace_model'` with a trusted
`ml_model_path`. Molecular coordinates are flattened in atom order. RDKit
accepts a single geometry or a batch, and returns a flattened gradient for
one geometry or a list of flattened gradients for a batch.

## Reading XYZ

```python
from lag_opt_lib.readIn import read_in_one_xyz_file, read_in_multiple_xyz_file

symbols, coordinates = read_in_one_xyz_file('tests/fixtures/examples/water.xyz')
symbols, frames = read_in_multiple_xyz_file(
    'tests/fixtures/examples/water-endpoints.xyz', n_images=2
)
```

The single-frame coordinates have shape `(n_atoms, 3)`. Multiple frames must
have matching atom order and finite coordinates.

## Optimization helpers

`lag_opt_lib.steepest_descent.steepest_descent` runs geometry optimization.
`lag_opt_lib.lagrangian.get_initial_path` and `find_critical_path` provide
path-building and optimization helpers. Their arguments are used directly by
the [CLI](cli.md); callers should provide output paths and validate molecular
inputs. For a complete working workflow, start with the
[CLI examples](examples.md).
