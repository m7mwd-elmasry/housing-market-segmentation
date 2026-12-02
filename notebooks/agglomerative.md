# Agglomerative Clustering

Notebook: `notebooks/agglomerative.ipynb`

In this part I group similar properties using Agglomerative Clustering, choose the linkage, and choose the number of clusters (k). The models are compared in the GUI (`src/gui.py`).

**The results are preliminary.** BUA and Garden_Area look swapped in part of the data, so I'll run the notebook again after the data is fixed.

## How to run it

1. Install numpy, pandas, matplotlib, scipy, scikit-learn and Jupyter.
2. Open the notebook from the `notebooks` folder.
3. Run all the cells in order.

It uses `data/clean/prepared_features.csv` from the cleaning step. It also reads `data/clean/cleaned_data.csv` and `data/realestate dataset.csv`, but only for checks. It doesn't change any data files.

## What the notebook does

1. **Loads the features.** There are 5,866 units and 145 features. They're already encoded and scaled, so I use them as they are. `row_id` is only an ID, so it isn't used for clustering.
2. **Chooses the linkage.**
3. **Tries k from 2 to 10** with the chosen linkage.
4. **Draws a dendrogram** of the last 20 groups.
5. **Chooses k.**
6. **Checks if the clusters just follow the type of report** the data came from.
7. **Saves the results** in `results/` for the GUI.

## Choosing the linkage

Agglomerative starts with each unit alone and keeps joining the two closest clusters. The linkage decides which clusters are the closest. I tried ward, average, complete and single linkage.

Average, complete and single had higher silhouette scores, up to 0.898, but they always put at least one unit alone in its own cluster. That makes the score look good, but the groups aren't useful.

Ward was the only linkage where every cluster had at least 1% of the units, for k from 2 to 8. So I used Ward.

## Scores

| Score | What it means |
|---|---|
| Silhouette | Higher is better |
| Davies-Bouldin | Lower is better |
| Calinski-Harabasz | Higher is better |
| Smallest cluster | The number of units in the smallest cluster |

There are no correct labels in clustering, so I don't use accuracy or split the data into train and test.

## Choosing k

I removed a k if a cluster had less than 1% of the units. From the rest, I chose the k with the highest silhouette. I chose this limit myself, so the team can change it.

**The chosen k is 2 for now.** It has a silhouette of 0.372, a Davies-Bouldin of 1.735 and a Calinski-Harabasz of 1010.0. The clusters have 5,028 and 838 units. 2 groups may be too broad, so k should be checked again after the data is fixed.

## Report type check

Some columns only exist in some reports, so the model might group units by report instead of by property. At k = 2 the ARI with the report type is about 0, but at k = 3 it's 0.482.

## Output files

| File | What's in it |
|---|---|
| `results/agglomerative_scores.csv` | The scores for every k |
| `results/agglomerative_labels.csv` | The cluster of each unit for every k, linked by `row_id` |
| `results/agglomerative_info.json` | The chosen k, the linkage and a hash of each data file |

The hashes let the GUI check if the data has changed since the notebook was run.

## Next steps

- Run the notebook again after the data is fixed, and check the linkage and k again with the team.
- Change `RESULTS_STATUS` to `'final'` only after the team agrees on the data and k.
