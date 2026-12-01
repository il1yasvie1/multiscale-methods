# multiscale-methods

Install this package in a Python environment that already provides DOLFINx and
PETSc. The modified corrector also requires SLEPc and `slepc4py`.

```sh
python -m pip install -e ".[experiments]"
```

For the modified corrector, install `.[experiments,modified]` in an environment
with SLEPc as well.

The package imports as `multiscale`; experiments remain outside the installed
package. The current implementation is a two-dimensional oversampling MsFEM.
After a release is published, the distribution can be installed as
`pip install multiscale-methods` in the same DOLFINx environment.

```text
multiscale/             Installable library
  meshes/              Coarse-to-fine mesh relationships
  patches/             Local region selection and submesh construction
  correctors/          Current local corrector solvers
  msfem/               Current oversampling MsFEM and its basis functions
  problems/            Existing elliptic problem data
experiments/msfem/      Batch runs, diagnostics, and plotting
experiments/correctors/ Whole-domain corrector experiments
experiments/local-correctors/ Fixed-core square-patch corrector experiments
configs/msfem/          MsFEM experiment YAML files
configs/correctors/     Corrector experiment YAML files
configs/local-correctors/ Local corrector experiment YAML files
results/                Generated runs and figures, grouped by experiment (ignored by Git)
tests/                  Correctness checks
docs/msfem/             MsFEM mathematical notes and figures
```

The existing MsFEM solver is available as
`from multiscale.msfem import MsFEM_Oversampling`. Local correctors can be
selected independently for each patch:

```python
from multiscale.correctors import create_local_correctors

solver = create_local_correctors(
    patch_mesh,
    ("P", 1),
    problem.coefficient(patch_mesh),
    {"kind": "modified", "final_time": 0.025},
    {"mass": {"ksp_type": "preonly", "pc_type": "lu"}},
)
correctors = solver.solve()
```

When using `MsFEM_Oversampling` directly, call `method.close()` after the
online solve to release its coarse PETSc matrix and vector. A subsequent
`offline()` call also releases the previous coarse system before rebuilding it.

`LocalCorrectors` stores the common patch data and selects a concrete class.
Each of `EllipticCorrectors`, `ParabolicCorrectors`, and
`ModifiedEllipticCorrectors` implements its own `solve()`. The current forms
are scalar diffusion forms and return one function per spatial direction; the
caller supplies the scalar element. Solver parameters are method-specific:
elliptic accepts PETSc options directly, parabolic uses
`initial` and `step` KSP option groups, and modified uses `mass` KSP and `mfn`
option groups. `MeshHierarchy`, LOD, and HMM classes remain future work.

Current batch runs replicate the mesh on each MPI rank. Ranks solve different
coarse-cell patches, and rank 0 assembles and solves the coarse system. This
parallel approach still needs redesign before general 1D, 2D, or 3D support.

Every experiment YAML requires `experiment: msfem`, `experiment: correctors`,
or `experiment: local-correctors` to select its runner. The YAML filename (without
`.yaml`) supplies `experiment_name`, which becomes the result directory name
under `results/<experiment>/`.

`solver_parameters` is grouped by corrector kind. Parabolic correctors use
separate `initial` and `step` KSP option mappings; modified correctors use
`mass` and `mfn` mappings. See the
[corrector experiment configuration](experiments/correctors/README.md#solver-diagnostics).

The periodic recommended-time MsFEM experiment is configured in
`configs/msfem/periodic-best-T.yaml`. Its `delta` grid uses the same linear
`start`/`stop`/`num` convention as local-correctors, and it explicitly selects
`corrector_kind: [elliptic, modified]`. The `sampled-best: true` setting uses
the empirical rule $T_{\mathrm{rec}}=3\varepsilon^2+6.70\varepsilon\delta H$,
which equals $\varepsilon^2(3+13.40\delta)$ for the measured case
$H=2\varepsilon$. It does not look up a row in `best_T.csv`. The extension to
other $H/\varepsilon$ values and the MsFEM error reduction must be checked
numerically. Modified correctors use `mass_lumped: true` in this configuration.
Paired error, ratio, jump, and selected-time figures are saved in
`results/msfem/periodic-best-T/figures/sampled-best/` after the run.

```sh
# Run experiments
python run_experiment.py configs/msfem/periodic-128.yaml
mpiexec -n 2 python run_experiment.py configs/msfem/smoke-test.yaml
python run_experiment.py configs/correctors/periodic-corrector-default-t.yaml
python run_experiment.py configs/local-correctors/smoke-test.yaml

# Redraw experiment plots
python run_experiment.py plot configs/msfem/periodic-128.yaml
python run_experiment.py plot configs/correctors/periodic-corrector-default-t.yaml

# Resume a corrector experiment from its saved completed runs
python run_experiment.py update configs/correctors/default-t.yaml

# Generate field plots / redraw saved fields
python -m experiments.msfem.plotting.fields
python -m experiments.msfem.plotting.fields --plot-only

# Command-line options
python run_experiment.py --help
python -m experiments.msfem.plotting.fields --help
```

[MsFEM notes source](docs/msfem/msfem.qmd)
