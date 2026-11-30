# Fixed-core local corrector experiments

```sh
python run_experiment.py configs/local-correctors/smoke-test.yaml
python run_experiment.py update configs/local-correctors/smoke-test.yaml
python run_experiment.py plot configs/local-correctors/smoke-test.yaml
```

For a spatial convergence check:

```sh
python run_experiment.py update configs/local-correctors/smoke-test-h.yaml
```

This fixes H=1/16 and epsilon=1/32 and compares h=1/1024, 1/2048, 1/4096
at delta=0.125, 0.375, 0.5, 0.625 and five physical times from 1/256 to 1/64.
There are 72 solves: 12 elliptic and 60 modified. Tight solver tolerances are
specified to isolate spatial discretization effects. Results are saved under
`results/local-correctors/smoke-test-h/`. First compare L2, H1-seminorm, and
H1 errors at identical (H, delta, T) across meshes; then inspect the stability
of best_T. An error plateau versus delta or T alone does not establish spatial
convergence. Existing plots are produced separately for each N_h; the matched
cross-mesh values are available in runs.csv.

The HPC configuration is `configs/local-correctors/final-time.yaml`.
`final_time.spacing` accepts `linear` (default, for older configurations) or
`log` (NumPy `logspace` semantics). For `linear`, start/stop are physical times;
for `log`, they are exponents and `base` defaults to 10 (must be greater than 1).
The HPC configuration uses `spacing: log, base: 2, start: -11, stop: -1, num: 21`,
generating 21 physical times from 0.00048828125 to 0.5 with ratio sqrt(2).
For H=1/16, the smoke configuration refines this to start=-9, stop=-5, num=33:
physical times 0.001953125 to 0.03125 with ratio 2**(1/8).
On the completed h=1/1024 sweep over delta in [0,1], restricting the existing
time samples to this interval increases the best L2 error by at most 0.000534%
and the best H1-seminorm error by at most 0.00000130%. Large reported best times
at several deltas belong to nearly flat error plateaus. This refinement is
supported for H=1/16; other H values retain the broader scan.
Generated times are passed directly to the solver without epsilon-squared scaling.
Parabolic is not supported.
Earlier result snapshots with physical endpoints and no `base` remain readable;
new logarithmic snapshots always store an explicit base.

`delta` accepts an explicit list (or one value) and the same grid syntax:

```yaml
delta: [0, 0.0625, 0.125, 0.1875, 0.25, 0.375, 0.5]
```

Alternatively, use a logarithmic grid (this example generates 1/16, 1/8, 1/4, 1/2):

```yaml
delta:
  spacing: log
  base: 2
  start: -4
  stop: -1
  num: 4
```

Linear grids use actual ratios and can include zero, e.g.
`delta: {spacing: linear, start: 0, stop: 0.5, num: 9}`.
Log grids use exponents, default to base 10, and cannot include zero.
Every generated value must satisfy the mesh alignment condition below;
the runner does not round incompatible ratios to the fine grid.
Changing list/grid notation preserves cached runs for identical parameter values.

For each H=1/N_H, the fixed measurement square is K_H=(-H/2,H/2)^2.
The patch is the concentric square of side R=(1+2*delta)H, discretized into
triangles of coordinate spacing h=1/N_h. There is no global domain clipping
or global coarse mesh. The coefficient and exact correctors are evaluated at
their physical coordinates using `PeriodicCoefficientProblem(epsilon)`.

H/h and delta*H/h must be integers; incompatible inputs are rejected rather
than rounding h or moving the measurement boundary. This experiment also
requires integer H/epsilon as specified by its design. It uses P1 functions,
zero patch Dirichlet conditions, and quadrature degree 12. Modified defaults
to lumped mass, with the same solver option groups as `experiments/correctors`.

Errors are absolute norms against the analytic periodic correctors
chi_1=epsilon*sin(2*pi*x_1/epsilon)/(4*pi), chi_2=0, summed in quadrature over
both directions **only on K_H**. `total_h1` is the square root of
`total_l2**2 + total_h1_semi**2`. The second computed corrector is checked to
vanish. No mean subtraction or discrete periodic reference is used.

Results are in `results/local-correctors/<YAML-stem>/`:

| Path | Contents |
| --- | --- |
| `config.yaml` | Guarded numerical configuration snapshot |
| `config_history/` | Earlier configuration snapshots when the sweep changes |
| `runs.csv` | Parameters, completion/failure status, errors, and timings |
| `best_T.csv` | Best tested T separately for each H, h, delta, and metric |
| `figures/overview/` | T-horizontal, delta-vertical heatmaps and grayscale maps |
| `figures/delta/best_T/` | Four three-panel best-time comparisons per H |
| `figures/T/` | Error versus T with delta colorbars, plus a three-panel figure per delta |

Elliptic is solved once per (H,h,delta); modified once per (H,h,delta,T).
Each run is atomically saved before starting the next; failed runs are retried
and completed runs with valid metrics are skipped on restart. The H, h, delta,
method, and time grids may change in the same experiment: matching run IDs are
reused, and newly requested points are solved. Old CSV rows are retained, while
plots and best_T use only the current requested grid. The latest config snapshot
is written atomically and previous versions are archived in `config_history/`.
Changes to physical problem settings or numerical solver options require a new
YAML filename/result directory. Diagnostic flags can change.
Plots can be regenerated independently. Missing runs are gray holes in heatmaps;
best times on incomplete grids are provisional and explicitly flagged in the CSV.

The four best-time overviews use (1) each panel's own minimizing T, and
(2)-(4) a common minimizing T chosen by L2, H1-seminorm, or H1, respectively,
for each delta. Ties select the smallest T. These are grid minima, not continuous
optima; endpoint minima are flagged. Elliptic is blue dashed, modified green
dash-dot. The T plots instead use a common delta colorbar (larger is darker),
with solid modified curves and dashed elliptic references for **each delta**.
Additionally, each fixed (H, h, epsilon, delta) has a three-panel T overview
showing L2, H1-seminorm, and H1 errors. These use blue dashed elliptic references
and green dash-dot modified curves, with log error axes and the configured T scale.
Example filename: `local_correctors_T_e32_h512_H16_delta0p125.png`.

Heatmaps use log10 error. Grayscale maps clip the color limits to the 5th/95th
percentiles, matching the previous experiment; darker means larger error.
Each metric also has a `relative_grayscale` map of
log10(E_modified/E_elliptic), normalized by the elliptic error at the same delta.
White is improvement over elliptic, black is worse, and the symmetric color scale
is centered at zero. Every heatmap overlays the zero log-ratio contour
(white line with black outline: equal errors) and the metric's best tested T
at each delta (black dotted line with hollow circles). Missing rows break the
best-time curve; missing elliptic baselines mask the relative map. Equality
contours require at least two delta and two time samples.
Nonuniform delta/time grids use actual coordinate cell edges. Example filename:
`overview_local_correctors_h1_semi_e32_h512_H16_grayscale.png`.
With logarithmic time spacing, T axes use a log scale and heatmap cell edges
are geometric midpoints. All labels and saved times remain physical T.
