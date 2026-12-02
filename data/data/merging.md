# Data Merging & Schema Unification

## 1) Merge Overview & Scope
- **Input scope:** Raw real estate unit inventory reports collected from partner developers (via Nawy Partner) across multiple files, sheets, and snapshots.
- **Output artifact:** Unified merged dataset (`data/realestate dataset.csv`) prior to row-level deduplication and feature pipeline execution (`notebooks/data_preprocessing_sklearn.ipynb`).
- **Merged volume:** **27,396 rows** and **46 columns** produced from the merge stage, subsequently reduced to **5,866 unique units** and **145 final features** after cleaning and transformation.
- **Purpose of merging:** Consolidate heterogeneous developer sheets and snapshots into a single tabular schema so downstream cleaning, EDA, and clustering can operate consistently.

## 2) Source Families & Structural Differences Merged
Different developer files and snapshots arrived with varying file layouts, header rows, column counts, and naming conventions:

| Source / Dataset Family | Structure & Notes | Key Fields Represented |
|---|---|---|
| **Palm Hills – Sales Availability** | Single worksheet; files vary between 14 and 25 columns; headers often start around row 5; includes `Test Project` rows and trailing spaces in column names | Project, Stage, Category, Unit Type, Unit Code, Total Price, Finishing, Total with Finishing, Planned/Actual Delivery, Completion Progress, Land/Built/Basement/Garden/Roof Area |
| **Hyde Park – Sales Availability** | Single worksheet (13 columns); header around row 2; repeated across multiple identical copies; lacks date columns | Project, Cluster, Inventory Item, Unit Type, Building, Floor, Rooms, BUA, Land/Garden/Roof Area, Price, Finishing Type |
| **Mountain View – Multi-sheet Snapshots** | Multi-sheet workbooks (one sheet per project/park, ~9–12 sheets) across snapshots (`27-9` / `29-9`, `9-11`, `11-11`, `14-11`); later snapshots add fields like Building, Floor, Delivery Status | Park, Phase, Unit Code, Unit Price, Unit Status, Category, Garden/Built Up/Roof/Land Area, Model, Entrance (plus Building, Floor, Delivery Status in newer snapshots) |
| **Palm Hills – Hacienda Pricing Sheets** | Pricing/re-schedule templates (`Hacienda_Ras_Elhekma`, `…_monthIy`) containing placeholders (`xxxx`) rather than unit inventory | Payment/pricing schedule template fields (excluded from training/inventory modeling) |

## 3) Merge & Alignment Rules Applied
1. **Multi-file & multi-sheet consolidation:** Combined unit records across developer reports and sheets into one table while tracking origin metadata (`Source_File`, `Source_Sheet`) during merge/initial cleaning.
2. **Schema & synonym alignment:** Aligned columns representing the same concept under different labels or naming variants (including 6 area column pairs such as `Garage Area` and `Garage Area (Pricing Structure)` that were never populated together on the same row).
3. **Handling non-inventory / template records:** Excluded non-inventory pricing templates from model training, and removed `Test Project` rows during cleaning.
4. **Deduplication & unit identity:**
   - Out of **27,396** merged rows, **20,841** were exact/repeated duplicate rows (many files were identical copies or included repeatedly in the merge).
   - After removing source columns, exact duplicates (`6,555` rows), and test rows (`6,553` rows), **687** units still appeared more than once across reports with differing values; deduplicating on `(Project, Unit_Code)` (keeping the last occurrence due to missing explicit snapshot dates) yielded **5,866** unique units.
5. **Redundant / near-duplicate column consolidation:** Handled overlapping price/area fields (such as `Total_Price_With_Finishing` vs. `Price`) and high-cardinality/sparse fields during pipeline processing (`30` columns after cleaning → `145` encoded/engineered features).

## 4) Data Quality & Merge Caveats
- **Heavy file duplication:** Only 11 distinct file contents existed among 36 uploaded files (e.g., 19 identical Hyde Park files; identical `27-9` and `29-9` Mountain View snapshots).
- **Missing explicit dates:** Snapshot dates are not stored inside the files (only inferable from filenames for some Mountain View snapshots, and unknown/missing for Palm Hills and Hyde Park).
- **Missing area/location mapping:** No explicit geographic Area/City column exists in the raw files; project-to-area mapping is needed for location-level price-per-sqm analysis.
- **Sheet-name leakage into `Project`:** In EDA, **142 units** had `"1.1"` as their project name because a source sheet name was captured instead of a real project name (resembling Mountain View units)—needs to be fixed upstream in the merge.
- **Zero as "not applicable" & sparse BUA:** `0` values in area/numeric fields often indicate not applicable/missing rather than true zero, and several units in `crysta`, `aliva`, `jirian`, and `i city oct` have missing or `< 20 sqm` BUA, affecting price-per-sqm reliability.
- **Snapshot availability bias:** Reports reflect available asking-price inventory at snapshot time rather than completed transaction prices or explicit sold/withdrawn status logs.

## 5) Next Steps for Merge & Pipeline
- Fix `"1.1"` project labels originating from sheet names during the merge step.
- Attach explicit snapshot dates and developer metadata where available, and add a `Project -> Area` mapping table.
- Keep `data/clean/cleaned_data.csv` and `data/clean/prepared_features.csv` aligned with any upstream merge fixes before running clustering.
