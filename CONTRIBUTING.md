# Contributing

This repository uses a pull-request workflow. The `main` branch is the shared, stable branch.

## Before you start

1. Read the project responsibilities and dependencies in [README.md](README.md).
2. Check with the team before changing shared preprocessing, feature definitions, or dataset files.
3. Do not start model implementation until Jana's final feature matrix is merged into `main`, unless the team explicitly agrees on a separate task.

## Branch rules

- Never commit or push directly to `main`.
- Start each task from the latest `origin/main`.
- Use one branch per task and one topic per pull request.
- Use descriptive branch names:
  - `feature/dataset-documentation`
  - `feature/data-cleaning`
  - `feature/encoding-scaling`
  - `feature/feature-matrix`
  - `feature/eda`
  - `feature/kmeans-agglomerative`
  - `feature/dbscan-gmm`
  - `feature/model-evaluation`
  - `feature/gui`
  - `docs/cluster-interpretation`
- Avoid putting unrelated changes in the same branch.

Example:

```bash
git switch main
git pull origin main
git switch -c feature/your-task
# make and test your changes
git add <your-files>
git commit -m "Add <short description>"
git push -u origin feature/your-task
```

## Pull request rules

1. Open a pull request from your task branch into `main`.
2. Complete the pull request template. Explain what changed, why, and how you tested it.
3. Link related issues or tasks when applicable.
4. Keep the PR focused and reasonably small. Do not include unrelated formatting or generated files.
5. Wait for review. Do not merge your own PR unless Mahmoud explicitly asks you to.
6. Address review comments by pushing follow-up commits to the same branch.
7. After merge, delete the remote feature branch if it is no longer needed.

## Project-specific dependencies

- Youssef is responsible for dataset sourcing/preparation and dataset documentation. He is also studying the GMM algorithm conceptually; GMM implementation is not part of his assignment.
- Jana owns data cleaning, categorical encoding, feature scaling, and the final shared feature matrix.
- Jana's preprocessing and feature-matrix work must be merged before model implementations are finalized.
- DBSCAN and GMM (Mahmoud), K-Means and Agglomerative Clustering (Rana), and the GUI (Rana) can proceed after the feature-matrix contract is agreed and merged.
- Evaluation/tuning should use the agreed data split and feature matrix. Do not independently recreate preprocessing or silently change the feature columns.
- Cluster interpretation and the final presentation should use the merged model/evaluation results.

If a dependency changes, coordinate with the team before rebasing or changing shared interfaces.

## Data, notebooks, and security

- Do not commit credentials, API keys, passwords, tokens, private data, or local environment files.
- Keep large raw datasets out of Git unless the project owner explicitly approves a storage method. The repository's `.gitignore` already excludes files under `data/raw/` except its placeholder.
- Do not commit virtual environments, caches, temporary files, or unnecessary notebook outputs.
- Keep notebooks reproducible: state required inputs, dependencies, and execution order.
- Never overwrite another member's work. Coordinate shared-file edits first.

## Review and merge ownership

Mahmoud coordinates pull-request review and performs merges. A PR is ready to merge only when:
- its scope matches the assigned task;
- it does not break the agreed folder structure or data contract;
- its code/notebook has been checked by the author;
- required upstream work is already merged;
- review comments are resolved.

Prefer **Squash and merge** for focused task branches so each PR lands as one clear commit.
