# Data Cleaning

Data: `data/realestate dataset.csv`

Notebooks: `notebooks/data_preprocessing.ipynb` (cleaning) and `notebooks/eda.ipynb` (before/after numbers and initial EDA). Run the cleaning notebook first.

The data we got after the merge had **27,396 rows and 46 columns**. After cleaning we have **5,864 units and 137 features** with no missing values, ready for clustering.

Our project is clustering, so we don't have a target column and we don't split the data into train and test. `Price` is used as a normal feature.

## Before vs after

| | Before | After cleaning | Final features |
|---|---|---|---|
| Rows | 27,396 | 5,864 | 5,864 |
| Columns | 46 | 22 | 137 |
| Duplicate rows | 20,841 | 0 | 0 |
| Empty cells | 58.4% | 31.0% | 0% |
| Columns 100% empty | 2 | 0 | 0 |
| Columns more than 90% empty | 11 | 0 | 0 |
| Columns with one value | 7 | 0 | 0 |
| Text columns | 20 | 8 | 0 |
| Numbers saved as text | 3 | 0 | 0 |

- 21,532 rows removed in total (20,841 duplicates, 688 repeated units, 2 test rows and 1 unit with no price)
- 6 columns merged and 21 columns removed by the pipeline
- "After cleaning" still has empty cells because some columns only exist for some projects (like `Finishing_Price`). These are filled in the last step.

## Problems I found in the data

- **Duplicates:** 20,841 rows were repeated. Some files were added to the merge more than once.
- **Same unit more than once:** 688 units showed up in more than one report with different values.
- **Test rows:** 2 rows from a "Test Project".
- **BUA and garden swapped:** most Model names end with the unit size (like `M-Mill-Garden-Corner-2 BR-115`). In all 16 Mountain View files this size was in `Garden_Area` and never in `BUA`, so the two columns were swapped. That's why many units had BUA = 0 and Crysta showed about 1.5M EGP per sqm.
- **Project names:** `1.1` is Mountain View 1.1 in New Cairo, but the name looked like a number. `mv4 -mv` is the same project as `mv4`, and `grandvallyes` is a typo.
- **No price:** 1 unit had no price.
- **Outliers:** price goes from 3.7M to 385M, with 131 far outliers (more than 3 IQR away). They are real luxury units, not mistakes.
- **Empty columns:** `Actual Delivery Date` and `Zone Completion Date` had no data at all.
- **Columns with one value:** `Unit_Status` was always "Available", so it doesn't help.
- **Almost empty columns:** `Model_Group_Code`, `Unit_Type_Code` and `Rooms` were more than 90% empty.
- **Almost always zero:** some area columns (basement, garage, pergola...) and `Completion Progress` were 0 or empty for more than 90% of the units.
- **Same column with two names:** 6 area columns came twice, like `Garage Area` and `Garage Area (Pricing Structure)`. A row never had both filled, so I merged them.
- **Numbers saved as text:** `Building_No`, `Floor_No`, `Unit_No`.
- **Codes saved as numbers:** `Building_No` and `Unit_No` are codes, so building 400 isn't "more" than building 4.
- **Dates in the wrong place:** some rows in `Phase_or_Stage` had a date instead of the phase name.
- **Two things in one column:** `Delivery_Status` had the type and a number together, like "OFF PLAN - 3".
- **Same value written in different ways:** like "Town House" and "Townhouse".
- **Almost the same column twice:** `Total_Price_With_Finishing` is almost the same as `Price`.
- **Too many values:** `Category` had 446 different values and `Model` had 299, which would make too many columns.

## What I did

### 1. Cleaning the rows (pandas)

I did this before the pipeline because the sklearn pipeline works on columns and shouldn't remove rows.

- Swapped `BUA` and `Garden_Area` back in every source file where the size from the Model name matches `Garden_Area` more than `BUA` (16 files)
- Renamed `1.1` to `MV 1.1`, `mv4 -mv` to `mv4` and `grandvallyes` to `Grand Valleys`
- Removed the source columns (`Source_File`, `Source_Sheet`) and the duplicate rows → 6,554 rows
- Removed the test rows → 6,552 rows
- Removed the unit with no price, because filling it with the median would make up a price → 6,551 rows
- Kept only one row for each unit (`Project` + `Unit_Code`) → **5,864 rows**

### 2. The sklearn pipeline

Everything else is inside one sklearn pipeline, in this order. The transformers are in `src/preprocessing.py`.

1. **Merge similar columns:** finds columns with the same name in a different form and merges them (6 pairs).
2. **Fix types:** turns number columns saved as text into numbers, removes the dates from `Phase_or_Stage`, and makes all text lowercase with no spaces or symbols.
3. **Split text and number:** splits `Delivery_Status` into a type column and a number column.
4. **Date features:** takes the year from `Planned_Delivery_Date`.
5. **Area features:** adds up `BUA` and all the columns with "area" in their name (garden, roof, land, basement and so on) into `total_area`, and adds how many area types each unit has.
6. **Drop useless columns:** removes columns that are almost empty or almost always zero, have one value, are IDs (`Unit_Code`), are codes (`Building_No`, `Unit_No`), or have too many values (`Category`, `Model`).
7. **Drop repeated columns:** if two number columns are almost the same, it keeps only one (removed `Total_Price_With_Finishing`).
8. **Prepare for the model:**
   - Number columns: fill empty cells with the median, reduce the outliers, then scale them so they are on the same range.
   - Text columns: fill empty cells with "missing", then one-hot encode them. Rare values go into one "infrequent" column.

### 3. Outliers

I didn't remove the outliers, because the most expensive units are real and the luxury units are a real segment. But the models use distances, so a few very far units can pull a whole cluster. So the pipeline:

- puts the very skewed number columns (skew above 1, like price and areas) on a log scale
- caps the values that are still more than 3 IQR away from the middle half

The caps are learned when the pipeline is fitted, so a new unit gets the same caps. Before this, 28 units were more than 10 standard deviations away in a number column (price was up to 22.7). Now no unit is, and price is up to 4.

### 4. Imbalance

Imbalance usually means one class of the target has many more rows than the others. Clustering has no target, so there is nothing to balance with oversampling or class weights. But some groups are much bigger than others: Badya has 17.4% of the units and apartments are 42% of them, while 14 projects and 13 unit types have less than 20 units. I didn't remove or copy units, because the segments should show the market as it is. Instead:

- the encoder puts values with less than 20 units in one "infrequent" column
- the model notebooks don't accept a result where a cluster has less than 1% of the units

### 5. No hardcoding

The pipeline finds most problems by itself using simple rules. All the numbers and words these rules use are in the first cell of the notebook, so they are easy to change. For example:

- `MISSING_THRESHOLD = 0.9`: remove columns that are more than 90% empty (or 90% zero)
- `MAX_TEXT_UNIQUE = 100`: remove text columns with more than 100 different values
- `MAX_CATEGORIES = 20`: max 20 one-hot columns for each text column
- `SKEW_LIMIT = 1` and `IQR_FACTOR = 3`: which columns get a log scale, and where the caps are

A few fixes come from knowing the data, so they need column names: the swapped columns (`SIZE_COLS`), the project names (`PROJECT_NAMES`), the price (`REQUIRED_COLS`) and the codes (`CODE_COLS`). These are in the first cell too.

I picked 20 for `MAX_CATEGORIES` because with 10, around a third of the units lost their project name (location), and the project needs location for the segments.

## Result

- 5,864 units, 137 features (14 number + 123 from text), no missing values
- It has what the project asks for: price, size (BUA and areas), location (project, cluster, phase) and extras (garden, roof, finishing)
- The cleaning notebook saves three files in `data/clean/`:
  - `cleaned_data.csv`: clean data before encoding (22 columns)
  - `prepared_features.csv`: the final 137 features, used by the clustering notebooks
  - `preprocessing_pipeline.joblib`: the fitted pipeline, so a new unit can be prepared the same way (like in the GUI)

## Notes

- For the 688 units that came more than once, I kept the last one because the files don't have a clear date.
- The other files don't have the size in the Model name, so their BUA can't be checked the same way. Their BUA was never 0 or missing.

The initial EDA (charts and what I noticed) is in `eda.ipynb`.
