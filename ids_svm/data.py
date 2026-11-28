"""Loading and splitting UNSW-NB15. The official TEST file is only touched by
scripts/05_final_test_eval.py."""
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows identical in every column except id (features + both labels)."""
    return df.drop_duplicates(subset=[c for c in df.columns if c not in C.DROP_COLS])


def load(which: str = "train", dedup: bool | None = None) -> pd.DataFrame:
    """dedup defaults to config.DEDUPE_TRAIN for the train file; test is never deduped by default."""
    path = {"train": C.TRAIN_CSV, "test": C.TEST_CSV}[which]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See data/README.md for download steps.")
    df = pd.read_csv(path, encoding="utf-8-sig")  # official CSVs start with a BOM
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]
    cat = df[C.TARGET_MULTI].fillna("Normal").astype(str).str.strip()
    df[C.TARGET_MULTI] = cat.replace({"Backdoors": "Backdoor", "": "Normal"})
    if dedup is None:
        dedup = which == "train" and C.DEDUPE_TRAIN
    return dedupe(df).reset_index(drop=True) if dedup else df


def xy(df: pd.DataFrame, task: str):
    """task: 'binary' (normal vs attack) or 'multi' (attack family)."""
    target = C.TARGET_BINARY if task == "binary" else C.TARGET_MULTI
    X = df.drop(columns=[c for c in C.DROP_COLS + [C.TARGET_BINARY, C.TARGET_MULTI] if c in df])
    return X, df[target]


def train_val(task: str, quick: bool = False):
    """Stratified train/validation split of the official TRAIN set."""
    X, y = xy(load("train"), task)
    if quick:
        X, y = subsample(X, y, C.QUICK_SIZE)
    return train_test_split(X, y, test_size=C.VAL_FRACTION, stratify=y, random_state=C.SEED)


def subsample(X, y, n: int, seed: int = C.SEED):
    """Stratified subsample of size n (returns inputs unchanged if already smaller)."""
    if len(y) <= n:
        return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    return Xs, ys
