# Housing Market Segmentation

An unsupervised machine-learning project that applies clustering techniques to housing and real-estate data to identify meaningful market segments.

**Course:** ROB 305

## Project Objectives

- Prepare a reliable, documented housing dataset for analysis.
- Clean and preprocess the data, including categorical encoding and feature scaling.
- Build and compare clustering models: K-Means, Agglomerative Clustering, DBSCAN, and Gaussian Mixture Models (GMM).
- Tune model parameters and evaluate results using appropriate clustering metrics and visualizations.
- Interpret the resulting clusters and communicate the findings.
- Provide a GUI for exploring the identified segments.

## Dataset

`data/realestate dataset.csv` has 27,396 listings and 46 columns. It was merged from the unit availability reports of real estate developers in Egypt (Palm Hills, Hyde Park and Mountain View), collected through Nawy Partner. After cleaning there are 5,864 unique units and 137 features. The sources and columns are described in [data/data_knowledge.md](data/data_knowledge.md), the merge in [data/merging.md](data/merging.md) and the cleaning in [data/cleaning.md](data/cleaning.md).

## Final Results

| Model | Chosen setting | Clusters | Noise | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---|---|---|---|---|---|
| **K-Means (final model)** | k = 2 | 2 | 0% | 0.283 | 1.542 | 1,682.1 |
| Agglomerative | k = 3, complete linkage | 3 | 0% | 0.289 | 1.379 | 1,059.1 |
| DBSCAN | eps 2.65, min_samples 100 | 12 | 29.3% | 0.361 | 1.053 | 957.3 |
| GMM | none passed the limits | - | - | - | - | - |
| Bayesian GMM (newer variant) | 10 components | 10 | 0% | 0.211 | 1.859 | 841.9 |
| HDBSCAN (newer variant) | min_cluster_size 60 | 29 | 28.9% | 0.564 | 0.802 | 1,059.8 |

Higher is better for Silhouette and Calinski-Harabasz, and lower is better for Davies-Bouldin. The scores of DBSCAN and HDBSCAN leave out their noise units, so they can't be compared directly with the others.

**The final model is K-Means with k = 2.** It puts every unit in a segment, gives the same clusters with other random seeds and on random parts of the data (ARI 1.00), and can place a new unit. Agglomerative has a slightly higher silhouette, but its third cluster comes from how one set of reports was filled in. The full reasons are in `notebooks/model_selection.ipynb`.

The two segments:

| Segment | Units | Median price | Median BUA | Mostly |
|---|---|---|---|---|
| Units without land | 4,507 (76.9%) | 15.6M EGP | 140 sqm | Apartments |
| Houses with land | 1,357 (23.1%) | 29.2M EGP | 210 sqm | Villas and townhouses |

All the scores are in `results/models_comparison.csv`, and every setting that was tried is in `results/hyperparameter_tuning_results.csv` and `results/newer_models_results.csv`.

## Repository Structure

```text
data/       Dataset files and data documentation
notebooks/  Exploratory analysis and experiments
src/        Reusable preprocessing, modeling, and GUI code
results/    Evaluation tables, plots, and figures
```

Large raw datasets should remain outside Git unless the team agrees on an appropriate storage method. See [CONTRIBUTING.md](CONTRIBUTING.md) for repository and data-handling rules.

## Team and Responsibilities

| Team member | Responsibilities |
|---|---|
| **Youssef** | Find and prepare the project datasets; document dataset sources, structure, features, and relevant details; study the GMM algorithm conceptually. **GMM implementation is not part of this assignment.** |
| **Jana** | Perform data cleaning, categorical encoding, feature scaling, and preparation of the final feature matrix. |
| **Mahmoud** | Implement DBSCAN and GMM; maintain the repository and README; coordinate pull-request reviews and merges; review the team's integration. |
| **Rana** | Implement K-Means and Agglomerative Clustering; investigate the choice of *k*; develop the GUI. |
| **Basmala** | Handle hyperparameter tuning, including GridSearchCV where appropriate; prepare the evaluation metrics table and visualizations. |
| **Ahmed** | Interpret the clustering results and prepare the final presentation. |

### Responsibility Boundaries

- Youssef's GMM task is algorithm study and understanding only. He is not responsible for writing, integrating, or maintaining the GMM implementation.
- Jana owns the shared preprocessing pipeline and the final feature matrix. Model implementations should consume that agreed matrix rather than independently recreating preprocessing.
- Dataset changes, feature definitions, and preprocessing changes must be coordinated with the team because they affect every model.

## Project Workflow and Dependencies

1. **Dataset preparation — Youssef:** identify and prepare the datasets, then document their sources, structure, features, and any relevant limitations. Raw data should be stored according to the repository's data-handling rules.
2. **Preprocessing — Jana:** work from the agreed dataset to clean the data, encode categorical features, scale features as appropriate, and produce the final feature matrix. Document the preprocessing decisions.
3. **Model development — Mahmoud and Rana:** after Jana's feature-matrix work is merged and its interface is agreed, implement and run the assigned clustering algorithms using the shared matrix.
4. **Evaluation — Basmala:** prepare tuning, metrics, and plots using the agreed inputs and evaluation approach.
5. **Interpretation and delivery — Ahmed:** interpret the final clustering results and prepare the presentation.

Youssef can study GMM in parallel with dataset preparation. This is a learning task and does not make him an implementation owner for GMM.

## Pull Request Sequence

The sequence below reflects task dependencies. If the team changes a dependency, agree on it before starting dependent work.

1. **Youssef — Dataset and documentation:** add the approved dataset files or retrieval instructions, dataset source references, and dataset description.
2. **Jana — Preprocessing and feature matrix:** add cleaning, encoding, scaling, and the final feature matrix after the dataset structure is agreed.
3. **Jana — Exploratory Data Analysis:** submit EDA separately if it is not included with the preprocessing work.
4. **Mahmoud and Rana — Model implementations:** submit focused PRs for DBSCAN, GMM, K-Means, and Agglomerative Clustering after the feature matrix is merged.
5. **Rana — GUI:** integrate the GUI with the agreed model outputs and data interface.
6. **Basmala — Evaluation:** submit tuning, metrics, and plots against the agreed model outputs. Coordinate timing with model development.
7. **Ahmed — Interpretation and presentation:** use the reviewed and merged results for cluster interpretation and the final presentation.
8. **Mahmoud — Final documentation:** update the README and repository documentation to reflect the final project results.

Each pull request should cover one coherent task. The order above describes dependencies, not a requirement to combine different members' work into one PR.

## Contribution and Git Workflow

- Never push directly to `main`. All changes must be submitted through a pull request.
- Before starting a task, update your local `main` from `origin/main`.
- Create a separate branch for each task. Use descriptive names such as `feature/data-cleaning`, `feature/feature-matrix`, or `feature/dbscan`.
- Keep each PR focused and explain what changed, why it changed, and how it was checked.
- Request a review and address feedback before merging.
- Mahmoud coordinates reviews and performs merges.
- Do not force-push, commit credentials, or include unrelated generated files.

Read [CONTRIBUTING.md](CONTRIBUTING.md) before contributing. New pull requests use the template in `.github/PULL_REQUEST_TEMPLATE.md`.

## Environment Setup

Create a local virtual environment, then install the packages used by the notebooks:

```bash
python -m venv .venv
.venv\\Scripts\\python -m pip install pandas matplotlib seaborn "scikit-learn>=1.3" jupyter
```

The repository no longer contains a `requirements.txt`. Use the Python version agreed by the team. Do not commit virtual environments, local configuration files, or secrets.
