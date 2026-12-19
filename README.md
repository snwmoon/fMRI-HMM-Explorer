# fMRI Event Segmentation | Gaussian HMM & State Explorer

How do patterns of brain activity change as people recall memories evoked by music? This project uses a Gaussian hidden Markov model (HMM) to identify recurring activity patterns in fMRI and examine how shifts between states align with task events.

## Model fitting

[fit_gaussian_HMM.py](src/fit_gaussian_HMM.py) takes masked fMRI runs with matching voxel columns, filters unusable signals and reduces dimensionality with PCA or spatial ICA. It standardizes each run separately and fits a grid of Gaussian HMMs over component and state counts. For each pair, it selects the highest-likelihood restart that passes convergence and occupancy checks. Run boundaries remain separate throughout fitting and decoding.

## HMM Explorer

The [two-pane workspace](src/explorer/workspace_tabs.py) lets users [move tabs](src/explorer/assets/workspace_tabs.js) to compare views side by side.

| Tab | Selected code |
| --- | --- |
| [Overview](src/explorer/tabs/overview.py) | Align state labels across fits and compare transition profiles across runs |
| [State dynamics](src/explorer/tabs/state_dynamics.py) | Measure occupancy, dwell time and switching within each run |
| [Transition](src/explorer/tabs/transitions.py) | Trace cycles among the strongest outgoing transitions |
| [Stimulus analysis](src/explorer/tabs/stimulus.py) | Count state changes within stimulus categories |
| [TR correlation matrix](src/explorer/tabs/correlation.py) | Store symmetric matrices efficiently and outline repeated state episodes |
| [Brain map](src/explorer/tabs/brain_map.py) | Project state means back onto selected voxels |
| [Event boundary](src/explorer/tabs/event_boundary.py) | Build event windows that stop at run boundaries and standardize signals within runs |

**Scope** | Selected research code for review. The explorer includes layout and analysis excerpts. Study data, fitted models, results and the application server are omitted.

**Tools** | Python 3.10+, NumPy, SciPy, scikit-learn, hmmlearn and Dash. See [dependencies](requirements.txt).
