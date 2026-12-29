#!/usr/bin/env python3
"""Crash-resistant time-ordered IEEE-CIS prep using chunked streaming & checkpoints."""
import argparse
import gc
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler


def save_labels(path_base: Path, y: np.ndarray) -> None:
    y = np.asarray(y, dtype=np.float32)
    try:
        pd.DataFrame({"fraud_bool": y}).to_parquet(path_base.with_suffix(".parquet"), index=False)
    except Exception:
        np.savez_compressed(path_base.with_suffix(".npz"), fraud_bool=y)


def iter_chunks(csv_path: Path, usecols: list[str], chunksize: int):
    return pd.read_csv(
        csv_path,
        usecols=usecols,
        chunksize=chunksize,
        low_memory=True,
    )


def encode_chunk_numeric(df: pd.DataFrame, feature_cols: list[str], cat_maps: dict[str, dict[str, int]]) -> np.ndarray:
    n = len(df)
    X = np.empty((n, len(feature_cols)), dtype=np.float32)
    for j, col in enumerate(feature_cols):
        s = df[col]
        if col in cat_maps:
            mapping = cat_maps[col]
            vals = s.astype("object").where(s.notna(), None).map(mapping).fillna(-1.0).to_numpy(dtype=np.float32)
            X[:, j] = vals
        else:
            X[:, j] = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float32)
    return X


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("data/ieee"))
    ap.add_argument("--chunksize", type=int, default=40000)
    ap.add_argument("--max-cols", type=int, default=220, help="Keep top N lowest-missingness features (0=all).")
    ap.add_argument("--models", nargs="+", default=["hgb", "logreg"], choices=["hgb", "logreg"])
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    pred_dir = args.out_dir / "predictions"
    lab_dir = args.out_dir / "splits"
    pred_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)

    header = pd.read_csv(args.train_csv, nrows=0).columns.tolist()
    drop_cols = {"isFraud", "TransactionID", "TransactionDT"}
    all_features = [c for c in header if c not in drop_cols]

    # Pass 1: find dt_min, split labels, and per-column missingness on months 0-2
    dt_min = np.inf
    na_counts = np.zeros(len(all_features), dtype=np.int64)
    train_rows = 0
    cat_values: dict[str, set[str]] = {}
    labels = {"calibration": [], "test_w1": [], "test_w2": []}

    for chunk in iter_chunks(args.train_csv, ["TransactionDT", "isFraud"] + all_features, args.chunksize):
        dt = chunk["TransactionDT"].to_numpy(dtype=np.int64)
        dt_min = min(dt_min, int(dt.min()))
        del chunk
        gc.collect()

    for chunk in iter_chunks(args.train_csv, ["TransactionDT", "isFraud"] + all_features, args.chunksize):
        dt = chunk["TransactionDT"].to_numpy(dtype=np.int64)
        month = np.minimum((dt - dt_min) // (30 * 86400), 5)
        y = chunk["isFraud"].to_numpy(dtype=np.float32)

        tr_mask = month <= 2
        if tr_mask.any():
            train_rows += int(tr_mask.sum())
            sub = chunk.loc[tr_mask, all_features]
            na_counts += sub.isna().to_numpy().sum(axis=0)
            for col in sub.columns:
                if not pd.api.types.is_numeric_dtype(sub[col]):
                    s_set = cat_values.setdefault(col, set())
                    if len(s_set) < 5000:
                        vals = sub[col].dropna().astype(str).unique().tolist()
                        s_set.update(vals[: max(0, 5000 - len(s_set))])
        for name, m in (("calibration", 3), ("test_w1", 4), ("test_w2", 5)):
            mask = month == m
            if mask.any():
                labels[name].append(y[mask])
        del chunk, dt, month, y
        gc.collect()

    for name, parts in labels.items():
        arr = np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)
        save_labels(lab_dir / name, arr)

    order = np.argsort(na_counts)
    if args.max_cols and args.max_cols < len(all_features):
        order = order[: args.max_cols]
    feature_cols = [all_features[i] for i in order]
    cat_maps = {
        col: {v: float(i) for i, v in enumerate(sorted(vals))}
        for col, vals in cat_values.items()
        if col in set(feature_cols)
    }
    del cat_values
    gc.collect()

    # Pass 2A: HistGradientBoosting (bounded training buffer, chunked inference)
    if "hgb" in args.models:
        hgb_files = [pred_dir / f"hgb_{s}.npz" for s in ("calibration", "test_w1", "test_w2")]
        if not (args.resume and all(p.exists() for p in hgb_files)):
            X_tr_list, y_tr_list = [], []
            for chunk in iter_chunks(args.train_csv, ["TransactionDT", "isFraud"] + feature_cols, args.chunksize):
                dt = chunk["TransactionDT"].to_numpy(dtype=np.int64)
                month = np.minimum((dt - dt_min) // (30 * 86400), 5)
                tr_mask = month <= 2
                if tr_mask.any():
                    X_tr_list.append(encode_chunk_numeric(chunk.loc[tr_mask], feature_cols, cat_maps))
                    y_tr_list.append(chunk.loc[tr_mask, "isFraud"].to_numpy(dtype=np.float32))
                del chunk, dt, month
                gc.collect()

            X_tr = np.vstack(X_tr_list)
            y_tr = np.concatenate(y_tr_list)
            del X_tr_list, y_tr_list
            gc.collect()

            hgb = HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.05,
                max_bins=128,
                early_stopping=False,
                random_state=42,
            )
            hgb.fit(X_tr, y_tr)
            del X_tr, y_tr
            gc.collect()

            probs_by_split = {"calibration": [], "test_w1": [], "test_w2": []}
            for chunk in iter_chunks(args.train_csv, ["TransactionDT"] + feature_cols, args.chunksize):
                dt = chunk["TransactionDT"].to_numpy(dtype=np.int64)
                month = np.minimum((dt - dt_min) // (30 * 86400), 5)
                for name, m in (("calibration", 3), ("test_w1", 4), ("test_w2", 5)):
                    mask = month == m
                    if mask.any():
                        Xs = encode_chunk_numeric(chunk.loc[mask], feature_cols, cat_maps)
                        probs_by_split[name].append(hgb.predict_proba(Xs)[:, 1].astype(np.float32))
                        del Xs
                del chunk, dt, month
                gc.collect()

            for name, parts in probs_by_split.items():
                arr = np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)
                np.savez_compressed(pred_dir / f"hgb_{name}.npz", probs=arr)
            del hgb, probs_by_split
            gc.collect()
            print("done hgb")

    # Pass 2B: Streaming SGDClassifier (log_loss) — O(chunk) RAM, no dense scaler blowup
    if "logreg" in args.models:
        lr_files = [pred_dir / f"logreg_{s}.npz" for s in ("calibration", "test_w1", "test_w2")]
        if not (args.resume and all(p.exists() for p in lr_files)):
            scaler = StandardScaler()
            for chunk in iter_chunks(args.train_csv, ["TransactionDT"] + feature_cols, args.chunksize):
                dt = chunk["TransactionDT"].to_numpy(dtype=np.int64)
                month = np.minimum((dt - dt_min) // (30 * 86400), 5)
                tr_mask = month <= 2
                if tr_mask.any():
                    X = np.nan_to_num(encode_chunk_numeric(chunk.loc[tr_mask], feature_cols, cat_maps), nan=0.0)
                    scaler.partial_fit(X)
                    del X
                del chunk, dt, month
                gc.collect()

            clf = SGDClassifier(loss="log_loss", alpha=1e-4, random_state=42)
            classes = np.array([0.0, 1.0], dtype=np.float32)
            for _ in range(3):
                for chunk in iter_chunks(args.train_csv, ["TransactionDT", "isFraud"] + feature_cols, args.chunksize):
                    dt = chunk["TransactionDT"].to_numpy(dtype=np.int64)
                    month = np.minimum((dt - dt_min) // (30 * 86400), 5)
                    tr_mask = month <= 2
                    if tr_mask.any():
                        X = np.nan_to_num(encode_chunk_numeric(chunk.loc[tr_mask], feature_cols, cat_maps), nan=0.0)
                        X = scaler.transform(X).astype(np.float32)
                        y = chunk.loc[tr_mask, "isFraud"].to_numpy(dtype=np.float32)
                        clf.partial_fit(X, y, classes=classes)
                        del X, y
                    del chunk, dt, month
                    gc.collect()

            probs_by_split = {"calibration": [], "test_w1": [], "test_w2": []}
            for chunk in iter_chunks(args.train_csv, ["TransactionDT"] + feature_cols, args.chunksize):
                dt = chunk["TransactionDT"].to_numpy(dtype=np.int64)
                month = np.minimum((dt - dt_min) // (30 * 86400), 5)
                for name, m in (("calibration", 3), ("test_w1", 4), ("test_w2", 5)):
                    mask = month == m
                    if mask.any():
                        X = np.nan_to_num(encode_chunk_numeric(chunk.loc[mask], feature_cols, cat_maps), nan=0.0)
                        X = scaler.transform(X).astype(np.float32)
                        probs_by_split[name].append(clf.predict_proba(X)[:, 1].astype(np.float32))
                        del X
                del chunk, dt, month
                gc.collect()

            for name, parts in probs_by_split.items():
                arr = np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)
                np.savez_compressed(pred_dir / f"logreg_{name}.npz", probs=arr)
            del clf, scaler, probs_by_split
            gc.collect()
            print("done logreg")


if __name__ == "__main__":
    main()
