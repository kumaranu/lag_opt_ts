# Lagrangian Path Optimization

`lag-opt` performs geometry optimization and Lagrangian path optimization for
an analytic two-dimensional potential or molecular energies from RDKit UFF
and MACE. Molecular paths use geodesic interpolation for the initial path.

| Calculation | Analytic | RDKit UFF | MACE |
| --- | --- | --- | --- |
| Geometry optimization | Yes | Yes | Yes |
| Lagrangian path optimization | Yes | Yes, with geodesic | Yes, with geodesic |
| Example plot | [Geometry](examples.md#analytic-geometry-optimization), [path](examples.md#analytic-path-optimization) | [Geometry](examples.md#rdkit-uff-geometry-optimization), [path](examples.md#rdkit-uff-molecular-path) | [Geometry](examples.md#mace-geometry-optimization), [path](examples.md#mace-molecular-path) |

Start with [installation](installation.md), then follow the
[quickstart](quickstart.md) or browse the [generated examples](examples.md).
The [CLI reference](cli.md) describes the available controls, and
[inputs and outputs](inputs-outputs.md) explains the file formats.

These are numerical demonstrations, not validated predictions of physical
transition states. See [methods and limitations](methods.md) before
interpreting results.
