# GUI

File: `src/gui.py`

This is a simple desktop app to explore and compare the clusters from K-Means and Agglomerative Clustering. It doesn't train the models. It only shows the results saved by `notebooks/kmeans.ipynb` and `notebooks/agglomerative.ipynb`.

**The results are preliminary.** The GUI shows a warning until the data is fixed and the team agrees on k.

## How to run it

From the repo folder:

```bash
python -m pip install -r src/requirements.txt
python src/gui.py
```

It needs pandas, matplotlib and scikit-learn. It also needs tkinter, which comes with Python on Windows, but on some computers it has to be installed separately.

The GUI needs these files:

- `data/clean/cleaned_data.csv`, `data/clean/prepared_features.csv` and `data/realestate dataset.csv`
- `results/kmeans_labels.csv`, `results/kmeans_scores.csv` and `results/kmeans_info.json`
- `results/agglomerative_labels.csv`, `results/agglomerative_scores.csv` and `results/agglomerative_info.json`

If any of them are missing, it shows a message.

## What's in the GUI

**Filters:** you can choose the model, k, cluster, project, unit type and price range (in million EGP). When you change the model, k goes to that model's chosen k. The totals at the top show the number of units, number of clusters, median price and price range for the units you selected.

**Segments tab:** a table with one row for each cluster. It shows the number of units, median price, the percentage of units with a roof, garage or pergola (only counting units where it's recorded), and the most common project and unit type. There are also charts of the number of units and median price in each cluster.

**Cluster map tab:** one small chart for each cluster. The units in that cluster are blue, and all the other units are gray. The map uses PCA to show the 145 features in 2D. It's only for the map, not for clustering, and it shows about a third of the variation (33.6%), so clusters can look closer than they really are.

**Properties tab:** a table of the units that match the filters. Click a column name to sort it, and double-click a unit to see all its details. The table shows up to 500 units, but sorting uses all the units that match.

**Compare models tab:** the scores of each model at its chosen k, which model is better on each score, and how similar their clusters are (ARI). There are also the elbow chart for K-Means and the silhouette scores of both models for every k.

## Checks in the GUI

- **Changed data:** when it opens, the GUI checks the data files against the hashes saved by each notebook. If the data has changed, it says which notebook to run again, so it doesn't show old clusters with new data.
- **Size data:** the GUI checks if BUA and Garden_Area may be swapped. Many model names end with the unit size, and if even one unit's size matches Garden_Area but not BUA, it hides these values. They're still part of the features used for clustering.
- **Wrong prices:** if a price isn't a number, or the min price is higher than the max, it shows a message and goes back to the last prices that worked.
- **Missing columns:** if a column the GUI needs isn't in `cleaned_data.csv`, it says which one.

## Notes

- Cluster numbers are just names, so cluster 1 isn't better than cluster 0.
- The GUI only has K-Means and Agglomerative for now. DBSCAN and GMM can be added when their results are ready. Their scores need to be calculated the same way to be compared fairly.
- It was tested on Windows with Python 3.12. It still needs to be tried on another computer.
