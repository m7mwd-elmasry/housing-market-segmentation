# data_knowledge.md — Data Knowledge

## 1) Data Source
- The data comes from **Nawy Partner** (a partner of Nawy).
- We contacted partner real estate development companies and obtained reports of their available units (Sales Availability) directly from them.
- Developers currently represented in the files:

| Developer | Evidence in the files |
|---|---|
| **Palm Hills** | Badya, Palm Hills New Cairo/Alexandria/Jirian, Hacienda (Waters, Blue, West, Bay), PX, Bamboo III, Palm Parks, The Crown, Capital Gardens… |
| **Hyde Park** | Hyde Park North, One Hyde Park, Hyde Park Central, Signature, Garden Lakes, Business District… |
| **Mountain View** (inferred from park names such as MV The Villas 2 / iCity / Aliva / Chillout) | LVLS, Crysta, Jirian, i City (New Cairo / October), Ras El Hekma, Grand Valleys, MV4, Creek View, Aliva, Chillout |

> ⚠️ The attribution of the Crysta / Jirian / LVLS… spreadsheets to Mountain View is an inference based on their naming/format and needs your confirmation.

## 2) Data Type
- **Format:** Excel (.xlsx), structured tabular data.
- **Content:** Inventory of real estate units available for sale (Sales Availability) — price, areas, project, phase, and delivery status.
- **Nature:** Point-in-time snapshots, not a historical transaction record.
- **Details:**

| Dataset family | Number of unique files | Structure | Main columns |
|---|---:|---|---|
| **Palm Hills – Sales Availability** | 4 (`Sales_Availability1_31_`, `1_32_`, `Report_17-3-2025`, `Report__6_`) | One worksheet; two files have 14 columns and two have 25 columns | Project, Stage, Category, Unit Type, Unit Code, Total Price, Finishing, Total with Finishing, Planned/Actual Delivery, Completion Progress, Land/Built/Basement/Garden/Roof Area… |
| **Hyde Park – Sales Availability** | 1 (the same content is repeated in every `Sales_Availability_Report_N`) | One worksheet, 13 columns | Project, Cluster, Inventory Item, Unit Type, Building, Floor, Rooms, BUA, Land/Garden/Roof Area, Price, Finishing Type |
| **Mountain View – Multi-sheet** | 4 snapshots (`27-9` = `29-9`, `9-11`, `11-11`, `14-11`) | A workbook with one worksheet per project (9–12 worksheets) | Park, Phase, Unit Code, Unit Price, Unit Status, Category, Garden/Built Up/Roof/Land Area, Model, Entrance; in the latest files: Building, Floor, Delivery Status |
| **Palm Hills – Hacienda Pricing Sheets** | 2 (`Hacienda_Ras_Elhekma`, `…_monthIy`) | Contract/pricing and payment-schedule template (Contract Pricing / Re-Schedule) containing `xxxx` placeholders | Not inventory data — a template for calculating prices and payment plans |

## 3) Dataset Size
- **36 files** were actually uploaded (20 in the first batch + 16 in the second batch).
- Only **11 files are genuinely unique** — the remaining 25 are 100% identical copies in terms of content (confirmed by comparing the content itself, not just the filenames).

| File | Approximate number of units |
|---|---:|
| Palm Hills `Report__6_` | ~2,699 |
| Palm Hills `Report_17-3-2025` | ~1,702 |
| Palm Hills `1_31_` / `1_32_` | 799 / 781 |
| Hyde Park (all copies) | 479 |
| Mountain View 27/29-9 | ~600 (9 worksheets) |
| Mountain View 9-11 / 11-11 / 14-11 | ~470 / ~480 / ~1,080 (the last is larger because it adds i City Oct, Aliva, and Chillout) |

- The total size of all 36 files is approximately **3 MB** (mostly duplicate copies).
- The total number of rows in the unique files is approximately **9,000 rows** across all snapshots (Palm Hills ~5,980 + Hyde Park 479 + Mountain View ~2,600 across the four snapshots).
- All files are small (32–250 KB each) and can easily be loaded into memory.

## 3-b) Detailed Size Breakdown: Inventory of All Files (36 Files → 11 Unique Files)

| # | Unique content | Developer | Files matching it |
|---:|---|---|---|
| 1 | Hyde Park — 479 units | Hyde Park | `Sales_Availability_Report_` ← 2, 3, 3_1, 4, 4_1, 5, 6, 6_1, 7, 7_1, 8, 8_1, 9, 10, 11, 11_1, 51, 51_1, 52 (**19 files**) |
| 2 | Palm Hills — 799 units | Palm Hills | `Sales_Availability1_31_` + `1_31__1` |
| 3 | Palm Hills — 781 units | Palm Hills | `Sales_Availability1_32_` + `1_32__1` |
| 4 | Palm Hills — 1,702 units (March 2025) | Palm Hills | `Sales_Availability_Report_17-3-2025` + `_1` |
| 5 | Palm Hills — 2,699 units (includes Jirian) | Palm Hills | `Sales_Availability_Report__6_` + `__6__1` |
| 6 | Mountain View — snapshot dated 27/29-9-2026 | Mountain View | `27-9-2026`, `27-9-2026_2`, `29-9-2026`, `29-9-2026_2` (**4 files**) |
| 7 | Mountain View — 9-11-2026 | Mountain View | `9-11-2026` |
| 8 | Mountain View — 11-11-2026 | Mountain View | `11-11-2026_2` |
| 9 | Mountain View — 14-11-2026 | Mountain View | `14-11-2026_2` |
| 10 | Hacienda Ras Elhekma — Template | Palm Hills | `Hacienda_Ras_Elhekma` |
| 11 | Hacienda Ras Elhekma — Template (monthly) | Palm Hills | `Hacienda_Ras_Elhekma_-_monthIy` |

> 19 of the 36 files are exactly the same Hyde Park report, and the 4 Mountain View files represent only two snapshots (27-9 and 29-9 have identical content).

## 4) Purpose
**Main objective:** Train a Machine Learning model on real estate unit prices in order to:

1. **Predict a unit's price** based on its attributes (project, type, areas, finishing, delivery, etc.).
2. **Understand the factors affecting price** (the most important variables driving prices).
3. **Understand prices across different areas** and compare areas with one another.
4. **Determine the price per square meter in each location** (price per sqm for each area / project / unit type).

**Supporting objectives:**
- Standardize columns from different developers into one unified schema.
- Track changes over time (new units, units that disappear, and price changes between snapshots).

### What the Current Data Means for This Goal

| Model requirement | Current status |
|---|---|
| **Target (price)** | Available in all files (Total Price / Unit Price / Price) |
| **Area (for calculating price per sqm)** | Available (Built / Land / Garden / Roof), but there is no unified column; values of `0` must be treated as "not applicable" |
| **Area / location** | ❌ There is no area column — we must manually map Project ← Area (New Cairo, North Coast, October, etc.) |
| **Date** | ❌ Not included inside the files — it must be taken from the filename or obtained from the partner |
| **Unit type / finishing / delivery** | Available to varying degrees depending on the developer |
| **Sample size** | ~9,000 rows across the snapshots, but the number of unique units is much lower because the same unit may appear in multiple snapshots |

### Important Training Notes
- The data contains **asking prices** for available units, not actual completed sale prices.
- Sold units disappear from the reports → this creates **survivorship bias** (the model only sees units that remain available).
- We must remove duplicates across snapshots or treat time as a feature to avoid **data leakage** when splitting into training and test sets.
- The Hacienda templates must not be used for training (they are blank templates).
- The split should be performed **by project or by time**, not randomly, so that we can measure generalization to new areas and projects.

## 5) Important Data Quality Notes
- **Significant duplication:** All Hyde Park files are identical; the Mountain View files dated 27-9 and 29-9 are identical (meaning the data was not updated, or the same file was sent twice).
- **Unit Status** in Mountain View is almost always `Available` → the files show available units only, so a unit sale is represented by its disappearance.
- Columns containing `0` indicate "unavailable / not applicable", not an actual zero value.
- Palm Hills files contain `Test Project` rows, column names with extra spaces, and a header that starts on row 5.
- The Hyde Park file's header is on row 2, and it contains no date columns.
- **There is no date inside the files** — the date must be taken from the filename (Mountain View) or is unknown (Palm Hills / Hyde Park).

## 6) What Is Still Required From You
The 16 files uploaded in the second batch **did not add any new data** (they were all copies), so the gaps remain unchanged. What is needed are **genuinely different snapshots**:

1. **Hyde Park:** Snapshots with different dates (we currently have only one unique version) — we need 3–4 snapshots.
2. **Palm Hills:** Snapshots with clear dates between March 2025 and the present, because the available files do not form a continuous sequence.
3. **Mountain View:** Snapshots from between 29-9 and 9-11, and additional snapshots after 14-11.
4. **Snapshot date and developer name** for every file (dates are not included inside the files).
5. **Sold / Reserved data**, if available, so we can distinguish between a unit being "sold" and being "withdrawn from the offering".
6. **Other developers**, if available (we currently have only 3).
7. **A project-to-area mapping file** (Project ← Area/City), which is essential for calculating the price per square meter in each area.
