# GUI

File: `src/gui.py`

This is a simple desktop app to explore and compare the clusters from the four main models (K-Means, Agglomerative, DBSCAN and GMM) and the two newer ones (Bayesian GMM and HDBSCAN), and to see which cluster a new unit goes to. It doesn't train the models. It uses the results saved by `notebooks/kmeans.ipynb`, `notebooks/agglomerative.ipynb`, `notebooks/dbscan.ipynb`, `notebooks/gmm.ipynb` and `notebooks/newer_models.ipynb`, and the pipeline saved by `notebooks/data_preprocessing.ipynb`.

**The results are final.** If a model notebook is run with its status set back to `preliminary`, the GUI shows a warning.

## How to run it

From the repo folder:

```bash
python -m pip install pandas matplotlib scikit-learn
python src/gui.py
```

It needs pandas, matplotlib and scikit-learn. It also needs tkinter, which comes with Python on Windows, but on some computers it has to be installed separately.

The GUI needs these files:

- `data/clean/cleaned_data.csv`, `data/clean/prepared_features.csv` and `data/realestate dataset.csv`
- `data/clean/preprocessing_pipeline.joblib` for the Predict tab. Without it, the rest of the GUI still works
- `results/final_model.json` from `notebooks/model_selection.ipynb`, so the GUI starts on the final model. Without it, the GUI starts on K-Means
- For Bayesian GMM and HDBSCAN: `results/<model>_labels.csv` and `results/<model>_info.json` (`bayesian_gmm` and `hdbscan`), and `results/newer_models_results.csv`
- For each main model (`kmeans`, `agglomerative`, `dbscan` and `gmm`): `results/<model>_labels.csv`, `results/<model>_scores.csv` and `results/<model>_info.json`

If any of them are missing, it shows a message.

## What's in the GUI

**Filters:** you can choose the model, its setting, the cluster, project, unit type and price range (in million EGP). The setting depends on the model: k for K-Means and Agglomerative, the number of components for GMM and Bayesian GMM, eps and min_samples for DBSCAN, and the smallest cluster size and min_samples for HDBSCAN. When you change the model, the setting goes to that model's chosen result. The totals at the top show the number of units, number of clusters, median price and price range for the units you selected.

**Noise:** DBSCAN and HDBSCAN put some units in no cluster. These are shown as "Noise", not as a normal cluster, and you can pick Noise in the cluster filter.

**Segments tab:** a table with one row for each cluster. It shows the number of units, median price, BUA, the percentage of units with a garden or a roof (only counting units where it's recorded), and the most common project and unit type. There are also charts of the number of units and median price in each cluster.

**Profiles tab:** shows what makes each cluster different. Each row is a cluster, and the last row is all units. The columns are the median price, the percentage of units with land or a roof (only counting units where it's recorded), the median floor and the median delivery year. The numbers are real values, and the colors compare them with all units: red is higher, blue is lower and gray is about the same. BUA and garden are added when the size check passes. If there are more than 30 clusters, it shows the largest ones.

**Cluster map tab:** one small chart for each cluster. Some DBSCAN settings have up to 255 clusters, which used to freeze the GUI, so it shows up to 15 charts: the largest clusters and the noise. To see another cluster, pick it in the Cluster filter. The units in that cluster are blue, and all the other units are gray. The map uses PCA to show the 137 features in 2D. It's only for the map, not for clustering, and it shows less than half of the variation (41.9%), so clusters can look closer than they really are.

**Properties tab:** a table of the units that match the filters. Click a column name to sort it, and double-click a unit to see all its details. The table shows up to 500 units, but sorting uses all the units that match. **Save table as CSV** saves all the units that match the filters, with their cluster. Hidden size columns aren't saved. The file has real unit data, so don't upload it to GitHub.

**How to read the scores:** the button at the top right explains silhouette, Davies-Bouldin, Calinski-Harabasz, ARI and noise.

**Compare models tab:** the chosen result of each model with its scores, the noise percentage, which model is better on each score (or a tie), and how similar each chosen result is to the final model (ARI, leaving out noise units). It also says if a newer model isn't stable with other random seeds. The last line names the final model (K-Means, k = 2), and the reasons are in `notebooks/model_selection.ipynb`. There's a chart of the silhouette by number of clusters for K-Means, Agglomerative, GMM and Bayesian GMM, and a chart of all DBSCAN and HDBSCAN settings by noise percentage and silhouette.

**Predict a new unit tab:** a form where you enter a unit (project, unit type, park, phase, finishing, price, BUA, garden, roof, land, penthouse, finishing price, floor and delivery year) and press **Predict cluster**. The unit goes through the same cleaning pipeline as the data (`preprocessing_pipeline.joblib`), then the model and setting chosen at the top put it in a cluster. It starts on the final model, and if you change the model or setting, the result changes too. It shows the unit next to the medians of its cluster and of all units, and the most similar units in that cluster.

- Price and BUA are required. An empty garden, roof or land means none. Other empty numbers get the median, like missing values in the data. Details that aren't in the form take the most common value in the chosen project.
- How each model places a new unit:
  - **K-Means:** the cluster with the closest center (the same rule as `KMeans.predict`)
  - **GMM and Bayesian GMM:** the cluster where the unit is most likely, using the mean and spread of each cluster
  - **DBSCAN:** the cluster of a core unit within eps. If there isn't one, it's noise
  - **Agglomerative and HDBSCAN:** they can't place new units by themselves here, so the unit goes to the cluster of most of its 5 most similar units. With HDBSCAN it can also be noise
- We tested it on 300 real units typed into the form. They got their own cluster 100% of the time with K-Means, 99.7% with Agglomerative, 98% with DBSCAN, 96% with GMM and Bayesian GMM, and 95% with HDBSCAN.
- If a value is wrong (like text, a negative size or a price of 0), it shows a message. If the price or BUA is outside the data, it warns that the result may not mean much.

## How the models are compared

- All scores use all 5,864 units, except DBSCAN and HDBSCAN, whose scores leave out their noise units.
- Because of that, the "better on each score" line only compares the models with no noise. Check the Noise % of DBSCAN and HDBSCAN before comparing them.
- If a model has no result that passed its limits, the table says "None passed the limits", and that model starts on its first setting.

## Checks in the GUI

- **Changed data:** when it opens, the GUI checks the data files against the hashes saved by each notebook. If the data has changed, it says which notebook to run again, so it doesn't show old clusters with new data.
- **Matching files:** it checks that each model's scores and labels match, and that its chosen result is in its labels.
- **Size data:** the GUI checks if BUA and Garden_Area may be swapped. Many model names end with the unit size, and if even one unit's size matches Garden_Area but not BUA, it hides these values. With the fixed data, every size matches BUA, so they're shown. They're still part of the features used for clustering.
- **Wrong prices:** if a price isn't a number, or the min price is higher than the max, it shows a message and goes back to the last prices that worked.
- **Missing columns:** if a column the GUI needs isn't in `cleaned_data.csv`, it says which one.
- **Saved pipeline:** before predicting, it checks that the saved pipeline gives the same features as `prepared_features.csv`. If not, the Predict tab says to run `data_preprocessing.ipynb` again.

## Notes

- Cluster numbers are just names, so cluster 1 isn't better than cluster 0.
- It was tested on Windows with Python 3.12. It still needs to be tried on another computer.
