# K-Means Clustering

Notebook: `notebooks/kmeans.ipynb`

In this part I group similar properties using K-Means, and choose the number of clusters (k). The models are compared in the GUI (`src/gui.py`).

**The results are preliminary.** BUA and Garden_Area look swapped in part of the data, so I'll run the notebook again after the data is fixed.

## How to run it

1. Install numpy, pandas, matplotlib, scikit-learn and Jupyter.
2. Open the notebook from the `notebooks` folder.
3. Run all the cells in order.

It uses `data/clean/prepared_features.csv` from the cleaning step. It also reads `data/clean/cleaned_data.csv` and `data/realestate dataset.csv`, but only for checks. It doesn't change any data files.

## What the notebook does

1. **Loads the features.** There are 5,866 units and 145 features. They're already encoded and scaled, so I use them as they are. `row_id` is only an ID, so it isn't used for clustering.
2. **Tries k from 2 to 10.** K-Means puts each unit in the cluster with the closest center, moves each center to the middle of its cluster, and repeats until they stop changing.
3. **Chooses k.**
4. **Checks if the clusters just follow the type of report** the data came from.
5. **Saves the results** in `results/` for the GUI.

## Scores

| Score | What it means |
|---|---|
| Silhouette | Higher is better |
| Davies-Bouldin | Lower is better |
| Calinski-Harabasz | Higher is better |
| Inertia | The distance from units to their centers. It gets smaller as k gets bigger, so I look for an elbow |
| Smallest cluster | The number of units in the smallest cluster |
| Stability | I run K-Means with 5 other random seeds and keep the lowest ARI. 1 means the clusters stay the same |

There are no correct labels in clustering, so I don't use accuracy or split the data into train and test.

## Choosing k

I removed a k if a cluster had less than 1% of the units, or if the stability was below 0.8. From the rest, I chose the k with the highest silhouette. I chose these limits myself, so the team can change them.

**The chosen k is 2 for now.** It has a silhouette of 0.374, a Davies-Bouldin of 1.761 and a Calinski-Harabasz of 1160.4. The clusters have 4,865 and 1,001 units, and they're the same with all 5 other seeds. There's no clear elbow, and 2 groups may be too broad, so k should be checked again after the data is fixed.

## Report type check

Some columns only exist in some reports, so the model might group units by report instead of by property. At k = 2 the ARI with the report type is about 0, but at k = 3 it's 0.512.

## Output files

| File | What's in it |
|---|---|
| `results/kmeans_scores.csv` | The scores for every k |
| `results/kmeans_labels.csv` | The cluster of each unit for every k, linked by `row_id` |
| `results/kmeans_info.json` | The chosen k and a hash of each data file |

The hashes let the GUI check if the data has changed since the notebook was run.

## Next steps

- Run the notebook again after the data is fixed, and check k again with the team.
- Change `RESULTS_STATUS` to `'final'` only after the team agrees on the data and k.
