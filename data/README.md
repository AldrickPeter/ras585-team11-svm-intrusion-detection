# Data: UNSW-NB15

We use the **pre-split training and testing CSVs** of UNSW-NB15 (Moustafa & Slay, UNSW Canberra, 2015).

| File | Records | Used for |
|---|---|---|
| `UNSW_NB15_training-set.csv` | 175,341 | train + validation (80/20 stratified split) |
| `UNSW_NB15_testing-set.csv` | 82,332 | final test, used once |

Each file has `id`, 42 features, `attack_cat` (Normal + 9 attack families) and `label` (0 normal / 1 attack).

## How to get it

1. Open the UNSW-NB15 link in the course guideline PDF (Topic 7), or the dataset page at
   <https://research.unsw.edu.au/projects/unsw-nb15-dataset>.
2. Open the **"Training and Testing Sets"** folder and download the two CSVs above.
   *Do not* use the four raw files `UNSW-NB15_1.csv` to `_4.csv`; they have a different layout.
3. Put both files in `data/raw/` with their names unchanged.
4. Check them: `python scripts/00_check_data.py`. The row counts should match the table above.

**Data quality (from `00_check_data.py`):** no missing values. However, 39% of training rows and 32% of
test rows are exact duplicates (ignoring `id`). The code drops training duplicates before splitting
(`DEDUPE_TRAIN` in `ids_svm/config.py`) and leaves the test file as published. The files also start
with a UTF-8 byte-order mark, which the loader handles.

The CSVs are git-ignored: we commit the download steps, not the data.
