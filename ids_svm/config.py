"""Shared settings. Change values here, not inside individual scripts,
so every teammate's results are comparable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Override with the IDS_DATA_DIR environment variable (the smoke test does this).
DATA_DIR = Path(os.environ.get("IDS_DATA_DIR", ROOT / "data" / "raw"))
TRAIN_CSV = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_CSV = DATA_DIR / "UNSW_NB15_testing-set.csv"

RESULTS_DIR = Path(os.environ.get("IDS_RESULTS_DIR", ROOT / "results"))
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
PRED_DIR = RESULTS_DIR / "predictions"
for _d in (FIG_DIR, TABLE_DIR, PRED_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
# ~39% of training rows are exact duplicates (ignoring id). Removing them BEFORE the
# train/validation split keeps identical records from landing on both sides.
# The official test file is left untouched so results stay comparable to the benchmark.
DEDUPE_TRAIN = True
VAL_FRACTION = 0.2          # held out from the official TRAIN set for model selection
KERNEL_TRAIN_SIZE = 20_000  # stratified subsample for exact kernel SVC (O(n^2) memory/time)
QUICK_SIZE = 5_000          # --quick mode: tiny runs while developing

TARGET_BINARY = "label"       # 0 = normal, 1 = attack
TARGET_MULTI = "attack_cat"   # Normal + 9 attack families
DROP_COLS = ["id"]
CATEGORICAL_COLS = ["proto", "service", "state"]

MULTI_CLASSES = [
    "Normal", "Generic", "Exploits", "Fuzzers", "DoS",
    "Reconnaissance", "Analysis", "Backdoor", "Shellcode", "Worms",
]
