# Methods and limitations

## Geometry optimization

Geometry optimization applies steepest descent using the requested energy
and gradient. The stop condition compares successive energies with
`--eps_g_opt`; `--max_iter_g_opt` caps iterations.

The analytic CLI potential is

```text
E(x,y) = 10 (x^4 + y^4 - 2x^2 - 4y^2 + xy + 0.2x + 0.1y).
```

Molecular jobs use either RDKit UFF or an explicitly supplied MACE model.
MACE forces are negated to obtain energy gradients.

## Path optimization

The analytic initial path is interpolated between `--minima1` and
`--minima2`; the optional special-point mode uses `--special_point`.
For molecular jobs, geodesic interpolation connects the first two XYZ
frames. Endpoints are optimized before the path; `--opt_type 0` uses the
built-in optimizer, and `--opt_type 1` uses ASE for MACE molecular paths.

The objective sums a squared energy difference and a distance term over
adjacent images. `--action_type 1` uses `a * ||dr||^2`; type 0 uses
`exp(a * ||dr||^2) - 1`. The path update can use full or perpendicular
energy-gradient components. Convergence checks either the path-coordinate
change or the absolute change in the maximum path energy.

Remeshing is optional. When enabled, it is skipped with a warning if the
maximum-energy point is an endpoint or fewer than three interior images are
available. Remeshing type 2 additionally changes spring coefficients near
the maximum. See the [CLI reference](cli.md) for controls.

## Interpretation

Short runs in the gallery demonstrate operation, not convergence. An
optimized numerical path is not by itself proof of a physical transition
state. RDKit UFF uses inferred bonds and is not a reactive potential;
bond connectivity may change across evaluations. MACE models are only valid
within their training domain. Check model compatibility, energies, gradients,
convergence, and chemistry independently before drawing conclusions.
