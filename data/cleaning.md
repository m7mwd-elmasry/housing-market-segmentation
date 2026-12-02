# Data Cleaning

Data: `data/realestate dataset.csv`

Notebooks: `notebooks/data_preprocessing_sklearn.ipynb` (cleaning) and `notebooks/eda.ipynb` (before/after numbers and initial EDA). Run the cleaning notebook first.

The data we got after the merge had **27,396 rows and 46 columns**. After cleaning we have **5,866 units and 145 features** with no missing values, ready for clustering.

Our project is clustering, so we don't have a target column and we don't split the data into train and test. `Price` is used as a normal feature.

## Before vs after

| | Before | After cleaning | Final features |
|---|---|---|---|
| Rows | 27,396 | 5,866 | 5,866 |
| Columns | 46 | 30 | 145 |
| Duplicate rows | 20,841 | 0 | 0 |
| Empty cells | 58.4% | 37.3% | 0% |
| Columns 100% empty | 2 | 0 | 0 |
| Columns more than 90% empty | 11 | 0 | 0 |
| Columns with one value | 7 | 0 | 0 |
| Text columns | 20 | 8 | 0 |
| Numbers saved as text | 3 | 0 | 0 |

- 21,530 rows removed in total (duplicates, 687 repeated units, 2 test rows)
- 6 columns merged and 13 columns removed by the pipeline
- "After cleaning" still has empty cells because some columns only exist for some projects (like `Finishing_Price`). These are filled in the last step.

## Problems I found in the data

- **Duplicates:** 20,841 rows were repeated. Some files were added to the merge more than once.
- **Same unit more than once:** 687 units showed up in more than one report with different values.
- **Test rows:** 2 rows from a "Test Project".
- **Empty columns:** `Actual Delivery Date` and `Zone Completion Date` had no data at all.
- **Columns with one value:** `Unit_Status` was always "Available", so it doesn't help.
- **Almost empty columns:** `Model_Group_Code`, `Unit_Type_Code` and `Rooms` were more than 90% empty.
- **Same column with two names:** 6 area columns came twice, like `Garage Area` and `Garage Area (Pricing Structure)`. A row never had both filled, so I merged them.
- **Numbers saved as text:** `Building_No`, `Floor_No`, `Unit_No`.
- **Dates in the wrong place:** some rows in `Phase_or_Stage` had a date instead of the phase name.
- **Two things in one column:** `Delivery_Status` had the type and a number together, like "OFF PLAN - 3".
- **Same value written in different ways:** like "Town House" and "Townhouse".
- **Almost the same column twice:** `Total_Price_With_Finishing` is almost the same as `Price`.
- **Too many values:** `Category` had 446 different values and `Model` had 299, which would make too many columns.

## What I did

### 1. Cleaning the rows (pandas)

I did this before the pipeline because the sklearn pipeline works on columns and shouldn't remove rows.

- Removed the source columns (`Source_File`, `Source_Sheet`) and the duplicate rows → 6,555 rows
- Removed the test rows → 6,553 rows
- Kept only one row for each unit (`Project` + `Unit_Code`) → **5,866 rows**

### 2. The sklearn pipeline

Everything else is inside one sklearn pipeline, in this order:

1. **Merge similar columns:** finds columns with the same name in a different form and merges them (6 pairs).
2. **Fix types:** turns number columns saved as text into numbers, removes the dates from `Phase_or_Stage`, and makes all text lowercase with no spaces or symbols.
3. **Split text and number:** splits `Delivery_Status` into a type column and a number column.
4. **Date features:** takes the year from `Planned_Delivery_Date`.
5. **Area features:** adds up all the columns with "area" in their name (garden, roof, land, basement and so on) into `total_area`, and adds how many area types each unit has.
6. **Drop useless columns:** removes columns that are almost empty, have one value, are IDs (`Unit_Code`), or have too many values (`Category`, `Model`).
7. **Drop repeated columns:** if two number columns are almost the same, it keeps only one (removed `Total_Price_With_Finishing`).
8. **Prepare for the model:**
   - Number columns: fill empty cells with the median, then scale them so they are on the same range.
   - Text columns: fill empty cells with "missing", then one-hot encode them. Rare values go into one "infrequent" column.

### 3. No hardcoding

I didn't write any column names inside the cleaning steps. The pipeline finds the problems by itself using simple rules. All the numbers and words these rules use are in the first cell of the notebook, so they are easy to change. For example:

- `MISSING_THRESHOLD = 0.9`: remove columns that are more than 90% empty
- `MAX_TEXT_UNIQUE = 100`: remove text columns with more than 100 different values
- `MAX_CATEGORIES = 20`: max 20 one-hot columns for each text column

I picked 20 because with 10, around a third of the units lost their project name (location), and the project needs location for the segments. With 20, 90% of units keep their project, and we have 145 features instead of 268.

## Result

- 5,866 units, 145 features (22 number + 123 from text), no missing values
- It has what the project asks for: price, size (areas), location (project, cluster, phase) and extras (garden, roof, finishing)
- The cleaning notebook saves two files in `data/clean/`: `cleaned_data.csv` (clean data before encoding, 30 columns) and `prepared_features.csv` (final 145 features). These files are not uploaded to GitHub. The clustering part can use `prepared_features.csv` directly

## Notes

- For the 687 units that came more than once, I kept the last one because the files don't have a clear date.
- `Building_No` and `Unit_No` are codes, not real numbers. I kept them, but maybe we should remove them before clustering.
- From the EDA: 142 units have "1.1" as the project name. This is the sheet name from the source file, not a real project (they look like Mountain View units). This needs to be fixed in the merge.
- From the EDA: many units in crysta, aliva, jirian and i city oct have BUA missing or under 20 sqm, so their price per sqm can't be trusted yet.

The initial EDA (charts and what I noticed) is in `eda.ipynb`.
