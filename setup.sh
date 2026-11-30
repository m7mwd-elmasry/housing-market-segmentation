#!/bin/bash
# Run inside the repo root: bash setup.sh
mkdir -p data/raw notebooks src results
touch data/.gitkeep data/raw/.gitkeep notebooks/.gitkeep src/.gitkeep results/.gitkeep
cat > 'README.md' <<'HMS_EOF'
# Housing Market Segmentation

Unsupervised clustering of housing/real-estate data to find distinct market segments. Course project, ROB 305.

## Goals
- Clean and encode the housing dataset.
- Fit and compare clustering models: K-Means, Agglomerative, DBSCAN, GMM.
- Tune with GridSearchCV, compare with a metrics table and plots.
- Interpret each cluster and present the results.
- Provide a GUI to explore the segments.

## Repository layout
```
data/       raw and cleaned data (large files stay out of git)
notebooks/  EDA and experiments
src/        reusable code (preprocessing, models, GUI)
results/    metrics tables, plots, figures
```

## Team and responsibilities
| Member | Responsibility |
|---|---|
| Youssef | Dataset, encoding, scaling, final feature matrix |
| Jana | Data cleaning, before/after cleaning docs, initial EDA |
| Mahmoud | DBSCAN, GMM, repo setup, README, PR merging, group review |
| Rana | GUI, K-Means, Agglomerative, choosing k |
| Basmala | GridSearchCV, metrics table, plots |
| Ahmed | Cluster interpretation, presentation |

## Workflow
1. Youssef finishes the feature matrix first. All models run on it.
2. Models (Mahmoud, Rana) run in parallel.
3. Basmala runs tuning and metrics.
4. Ahmed writes the interpretation, then the presentation.

## PR order
1. PR 1, Jana: cleaned data and before/after docs.
2. PR 2, Youssef: encoding, scaling, feature matrix (branch from main after PR 1).
3. PR 3, Jana: initial EDA.
4. PRs 4 to 7, in parallel after PR 2: Mahmoud (DBSCAN, GMM), Rana (K-Means, Agglomerative, choosing k), Basmala (GridSearchCV, metrics, plots), Rana (GUI).
5. PR 8, Ahmed: cluster interpretation.
6. PR 9, Ahmed: presentation, plus final README polish by Mahmoud.

## Contribution rules
- Never push to `main`. Open a PR.
- Pull `main` before branching. Branch names: `feature/encoding`, `feature/dbscan`, etc.
- One topic per PR, with a short description of what changed.
- At least one review. Mahmoud merges.

## Setup
```
pip install -r requirements.txt
```

HMS_EOF
cat > '.gitignore' <<'HMS_EOF'
__pycache__/
*.py[cod]
.ipynb_checkpoints/
.venv/
venv/
env/
.env
.DS_Store
.vscode/
.idea/
*.egg-info/
build/
dist/
data/raw/*
!data/raw/.gitkeep
*.csv.zip

HMS_EOF
cat > 'requirements.txt' <<'HMS_EOF'
numpy
pandas
scikit-learn
matplotlib
seaborn
jupyter

HMS_EOF
cat > 'BRANCH_PROTECTION.md' <<'HMS_EOF'
# Protect main (do once, as repo owner)
1. Repo > Settings > Branches > Add branch protection rule (or Rules > Rulesets > New branch ruleset).
2. Branch name pattern: main
3. Tick "Require a pull request before merging".
4. Set "Required approvals" to 1.
5. Tick "Dismiss stale approvals when new commits are pushed" (optional).
6. Tick "Do not allow bypassing the above settings" if you want it applied to you too.
7. Save.
Note: private repos on a free plan may not support branch protection. Then the rule is by agreement only.
Add teammates: Settings > Collaborators > Add people.

HMS_EOF
