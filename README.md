# Regularization can reverse the benefit of physical priors in materials property prediction

Research companion for an Article prepared for *npj Computational Materials*. This is a local release candidate, not an assertion that the repository or manuscript is public. Proposed remote: `https://github.com/OWNER/physical-prior-reversals` (replace OWNER and verify the link before publication).

The paired comparison changes only the regression target at a fixed penalty. The separate tuning experiment asks a different question. Neither a positive gain at one setting nor a theoretical crossing implies that the prior should be deployed.

## Reproduce the results

Use Python 3.11 in a fresh environment. Run from this directory. Do not use `python -O`, as assertions are part of the checks. No network is needed for the analysis once dependencies and derived inputs are available. The run writes to `results/`, `source_data/` and `figures/`; make a working copy to preserve a frozen release.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B run.py --check
python -B run.py
```

The first command after installation checks the distributed data and key results without fitting models. The full command fits models, verifies signs and error identities, and rebuilds all five figures. Runtime and floating-point details depend on BLAS and hardware. Reported timings are descriptive, not a matched-cost benchmark. Figures prefer Times New Roman and fall back to DejaVu Serif. The plotting code requires no proprietary fonts.

## Data and provenance

`data/inputs.csv` is the derived analysis table. `data/screening.csv` retains source indices and dispositions before filtering. The original source archives are not bundled. `data/provenance.json` gives input checksums and software versions, and `data/datasets.json` identifies the two matminer archives. To reconstruct the inputs, put all three original files into a local `raw/` directory, then run `python -B src/benchmark.py prepare` before `python -B run.py`. No `prepare` step is required for the supplied table. Exact archive hashes are checked. Later upstream versions require a separately documented reanalysis.

| Source | Exact local filename | Access |
|---|---|---|
| de Jong et al., computed elastic properties (2015) | `elastic_tensor_2015.json.gz` | https://ndownloader.figshare.com/files/13220603 |
| Experimental gaps, likely Materials Project IDs | `expt_gap_kingsbury.json.gz` | https://ndownloader.figshare.com/files/28232598 |
| Li et al., MD-HIT, Materials Project snapshot | `MP_materials_formulas_bandgap_forme.csv` | https://github.com/usccolumbia/MD-HIT under `data/` |

Elemental inputs are from pymatgen 2024.4.13. Source terms remain applicable. See the upstream MD-HIT notice in `data/`. The gap match uses a likely identifier and an elemental-fraction check, not crystallographic phase validation. Two elastic targets share records. The authors must confirm third-party redistribution rights and the software licence before public release; omit any restricted record-level files and use the reconstruction procedure if required.

## Data dictionary

- `task`: K, computed bulk modulus (GPa); G, computed shear modulus (GPa); gap, experimental band gap (eV). `index` is the zero-based source index within a task. `mpid` identifies the matched material. `family` is the sorted element set and `key` the fractional composition to nine decimal places. `status` records screening. `target` is the reference response.
- `arm`: 0 direct, 1–3 residual. For K and G, `h1`, `h2`, `h3` are arithmetic, harmonic and geometric estimates. For gaps they are calculated, scaled by 1.5, or shifted by 0.5 eV only if positive. `p1`–`p3` are **corrected predictions**, not the input estimates. `feature` uses all three estimates as extra columns, a different information set.
- `fold` starts at zero. `alpha` and ridge `param` are penalties for the sum-of-squares objective. Tree `param` is the minimum leaf size. Gains are direct error minus corrected error. `ridge_paths.csv` stores squared units, `repeated.csv` and `system_bootstrap.csv` store original-unit RMSE reductions. `none` is no sign change on the observed grid, not proof of no root.
- `grid.csv` and `source_data/two_modes.csv` contain analytical and numerical comparisons. Dimensionless example settings are not material estimates. `nested.csv` contains the training-selected penalty and outer MSE for each arm. `heldout_balance.csv` records the post-hoc identity, not a training-only prediction.

## Reproduction map

| Code | Output and manuscript use |
|---|---|
| `src/benchmark.py` | Input screening, grouped fits, predictions, scores, decisions, timings and summary. Supplementary Tables 1 and 5. |
| `src/paths.py` | Five-fold 81-penalty paths and first crossing brackets. Figs. 1 and 3, Supplementary Table 3. |
| `src/audit.py` | Checks, grid of 648 settings, conditional resampling, single-system deletion, sensitivity and feature controls. Supplementary Fig. 2 and Table 2. |
| `src/twomode.py` | Fixed-energy calculation and independent ridge solves. Fig. 2. |
| `src/robustness.py` | Twenty repartitions, held-out balance and separate nested tuning. Supplementary Fig. 1 and Table 4. |
| `src/normalize.py` | Inner-fold penalties proportional to training counts. `locations.csv` reports the lower grid index starting at zero; a blank means no crossing. |
| `src/figures.py` | PNG at 600 dpi, vector PDF, panel data under `source_data/`. Fig. 3d uses `Fig3d.csv`. |

The contribution is the conditional comparison, not a universal critical penalty. The same records recur across folds, penalties and learning rules. Do not use the 60 settings, 180 contrasts or 648 numerical checks as independent materials samples. This repository reproduces the reported study, not the authors’ unrelated previous calibration project.

## Citation and issues

Use the article title above and the final author list and DOI when assigned. Cite original data producers separately. Report the environment, command, input hashes and failing check with any reproducibility query. No archive DOI or release tag has yet been assigned.
