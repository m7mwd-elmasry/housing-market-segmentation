# K-Means and Agglomerative Clustering

Notebook: `notebooks/kmeans_agglomerative.ipynb`

In this part I group similar properties using K-Means and Agglomerative Clustering, and choose the number of clusters (k).

**The results are preliminary.** BUA and Garden_Area look swapped in part of the data, so I'll run the notebook again after the data is fixed.

## How to run it

1. Install numpy, pandas, matplotlib, scipy, scikit-learn and Jupyter.
2. Open the notebook from the `notebooks` folder.
3. Run all the cells in order.

It uses `data/clean/prepared_features.csv` from the cleaning step. It also reads `data/clean/cleaned_data.csv` and `data/realestate dataset.csv`, but only for checks. It doesn't change any data files.

## What the notebook does

1. **Loads the features.** There are 5,866 units and 145 features. They're already encoded and scaled, so I use them as they are. `row_id` is only an ID, so it isn't used for clustering.
2. **Checks the size columns.** Many model names end with the unit size, like `3BR-150`. I compare that number with `BUA` and `Garden_Area`.
3. **Chooses the linkage for Agglomerative.** I try ward, average, complete and single linkage.
4. **Tries k from 2 to 10** for both models.
5. **Draws a dendrogram** of the last 20 groups.
6. **Chooses k.**
7. **Compares the two models** using the chosen k.
8. **Checks if the clusters just follow the type of report** the data came from.
9. **Saves the results** in `results/` for the GUI.

## Scores

| Score | What it means |
|---|---|
| Silhouette | Higher is better |
| Davies-Bouldin | Lower is better |
| Calinski-Harabasz | Higher is better |
| Inertia | K-Means only. It gets smaller as k gets bigger, so I look for an elbow |
| Smallest cluster | The number of units in the smallest cluster |
| Stability | K-Means only. I run it with 5 other random seeds and keep the lowest ARI. 1 means the clusters stay the same |

There are no correct labels in clustering, so I don't use accuracy or split the data into train and test.

## Choosing the linkage

Average, complete and single linkage had higher silhouette scores, up to 0.898, but they always put at least one unit alone in its own cluster. That makes the score look good, but the groups aren't useful.

Ward was the only linkage where every cluster had at least 1% of the units, for k from 2 to 8. So I used Ward.

## Choosing k

I removed a k if either model had a cluster with less than 1% of the units, or if K-Means stability was below 0.8. From the rest, I chose the k with the highest average silhouette for both models. I chose these limits myself, so the team can change them.

**The chosen k is 2 for now.** The next best k is 8, but its average silhouette is lower: 0.268, compared with 0.373 for k = 2. There's no clear elbow, and 2 groups may be too broad, so k should be checked again after the data is fixed.

## Results (k = 2)

| | K-Means | Agglomerative |
|---|---|---|
| Silhouette | 0.374 | 0.372 |
| Davies-Bouldin | 1.761 | 1.735 |
| Calinski-Harabasz | 1160.428 | 1009.980 |
| Cluster sizes | 4,865 and 1,001 | 5,028 and 838 |

K-Means is better on silhouette and Calinski-Harabasz, and Agglomerative is better on Davies-Bouldin. The silhouette scores are very close, so I didn't choose a model from one score. The final choice should compare all the team's models.

The two models have an ARI of 0.753, so their clusters are quite similar.

## Problems found in the data

- **BUA and Garden_Area look swapped.** I could check 1,406 units, and in all of them the size in `Model` matches `Garden_Area`, not `BUA`.
- **Some clusters follow the report type.** At k = 3, the ARI with the report type is 0.512 for K-Means and 0.482 for Agglomerative. Some columns only exist in some reports, so the models might be grouping by report instead of by property.

## Output files

| File | What's in it |
|---|---|
| `results/clustering_scores.csv` | The scores for both models and every k |
| `results/cluster_labels.csv` | The cluster of each unit for both models and every k, linked by `row_id` |
| `results/clustering_info.json` | The chosen k, the result of the size check, and a hash of each data file |

The hashes let the GUI check if the data has changed since the notebook was run.

## Next steps

- Run the notebook again after the data is fixed.
- Check the linkage, k and clusters again with the team.
- Change `RESULTS_STATUS` to `'final'` only after the team agrees on the data and k.
