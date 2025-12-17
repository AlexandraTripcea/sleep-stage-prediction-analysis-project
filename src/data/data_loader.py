"""
PhysioNet Data Loader with Strict Label Correctness
"""

from pathlib import Path
from typing import List, Tuple
import pickle
import hashlib
import time

import numpy as np
import pandas as pd
import yaml
from types import SimpleNamespace
from sklearn.model_selection import train_test_split


# ======================================================
# Config helpers
# ======================================================

def dict_to_namespace(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: dict_to_namespace(v) for k, v in d.items()})
    elif isinstance(d, list):
        return [dict_to_namespace(x) for x in d]
    return d


def load_config(path: str):
    with open(path, "r") as f:
        return dict_to_namespace(yaml.safe_load(f))


# ======================================================
# Utils
# ======================================================

def read_txt_numeric(path: Path, columns: List[str]) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=columns,
        dtype=str,
        engine="python",
    )
    for c in columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna()


def safe_resample(data: np.ndarray, target_len: int) -> np.ndarray:
    if len(data) == 0:
        return np.zeros(target_len, dtype=np.float32)
    if len(data) == 1:
        return np.full(target_len, data[0], dtype=np.float32)

    x_old = np.linspace(0, 1, len(data))
    x_new = np.linspace(0, 1, target_len)
    return np.interp(x_new, x_old, data).astype(np.float32)


def rolling_std(x: np.ndarray, win: int) -> np.ndarray:
    out = np.zeros_like(x)
    for i in range(len(x)):
        s = max(0, i - win + 1)
        w = x[s:i + 1]
        out[i] = np.std(w) if len(w) > 1 else 0.0
    return out


def clear_all_cache(cache_dir: str = "cache"):
    cache_path = Path(cache_dir)
    if not cache_path.exists():
        print("Cache directory does not exist.")
        return

    files = list(cache_path.glob("*.pkl"))
    print(f"ðŸ§¹ Clearing {len(files)} cache files...")
    for f in files:
        f.unlink()
    print("âœ… Cache cleared")


# ======================================================
# Loader
# ======================================================

class CachedPhysioNetDataLoader:
    """
    Data-tolerant loader with strict label correctness.
    """

    def __init__(self, config, cache_dir="cache"):
        self.cfg = config
        self.lookback = config.training.lookback_window
        self.hr_windows = config.features.hr_window_sizes

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)

        self.cache_version = hashlib.md5(
            f"{self.lookback}_{self.hr_windows}".encode()
        ).hexdigest()[:8]

    # --------------------------------------------------

    def _cache_path(self, sid: str):
        return self.cache_dir / f"{sid}_{self.cache_version}.pkl"

    # --------------------------------------------------

    def get_cache_stats(self):
        files = list(self.cache_dir.glob("*.pkl"))
        total_size = sum(f.stat().st_size for f in files)
        return {
            "num_cached": len(files),
            "total_size_mb": total_size / (1024 * 1024),
            "cache_version": self.cache_version,
        }

    # --------------------------------------------------

    def load_subject(self, subject_id: str, root: str) -> Tuple[np.ndarray, np.ndarray]:
        cache = self._cache_path(subject_id)
        if cache.exists():
            with open(cache, "rb") as f:
                d = pickle.load(f)
            return d["X"], d["y"]

        base = Path(root)

        # ---------- Load raw ----------
        labels_df = read_txt_numeric(
            base / self.cfg.data.labels_dir / f"{subject_id}_labeled_sleep.txt",
            ["t", "stage"],
        )

        if len(labels_df) == 0:
            raise RuntimeError(f"No labels for {subject_id}")

        hr_df = read_txt_numeric(
            base / self.cfg.data.heart_rate_dir / f"{subject_id}_heartrate.txt",
            ["t", "hr"],
        )

        mot_df = read_txt_numeric(
            base / self.cfg.data.motion_dir / f"{subject_id}_acceleration.txt",
            ["t", "x", "y", "z"],
        )

        # ---------- Labels (CRITICAL FILTER) ----------
        labels = labels_df.stage.astype(int).to_numpy()
        ts = labels_df.t.to_numpy()

        # First, remap stages BEFORE filtering
        # PhysioNet stages: 0=Wake, 1=N1, 2=N2, 3=N3, 4=N4, 5=REM, -1=Unknown
        # Target: 0=Wake, 1=NREM (N1-N4), 2=REM
        
        # Create remapped labels
        remapped_labels = np.full_like(labels, -1)
        remapped_labels[labels == 0] = 0  # Wake -> 0
        remapped_labels[labels == 5] = 2  # REM -> 2
        remapped_labels[(labels >= 1) & (labels <= 4)] = 1  # N1-N4 -> NREM (1)
        
        # Now filter out invalid labels (where remapped is still -1)
        valid = remapped_labels >= 0
        labels = remapped_labels[valid]
        ts = ts[valid]

        # ---------- Time span ----------
        t0 = ts[0] - self.lookback
        t1 = ts[-1]
        T = int(t1 - t0) + 1

        # ---------- HR ----------
        hr = hr_df.hr.to_numpy() if len(hr_df) else np.array([])
        hr = safe_resample(hr, T)
        hr = (hr - hr.mean()) / (hr.std() + 1e-6)

        hr_feats = np.stack(
            [rolling_std(hr, w) for w in self.hr_windows],
            axis=-1,
        )

        # ---------- Motion ----------
        if len(mot_df):
            mag = np.sqrt(
                mot_df.x.to_numpy() ** 2
                + mot_df.y.to_numpy() ** 2
                + mot_df.z.to_numpy() ** 2
            )
            mag = np.maximum(mag - 1.0, 0)
        else:
            mag = np.array([])

        motion = safe_resample(mag, T).reshape(-1, 1)

        # ---------- Features ----------
        feats = np.concatenate([motion, hr_feats], axis=-1)

        # ---------- Windows (PAD, NEVER DROP) ----------
        X, y = [], []
        for i, t in enumerate(ts.astype(int)):
            end = t - t0
            start = end - self.lookback

            window = np.zeros((self.lookback, feats.shape[1]), dtype=np.float32)

            s_src = max(start, 0)
            e_src = min(end, len(feats))

            if e_src > s_src:
                s_dst = s_src - start
                window[s_dst : s_dst + (e_src - s_src)] = feats[s_src:e_src]

            X.append(window)
            y.append(labels[i])

        X = np.stack(X)
        y = np.array(y, dtype=np.int64)

        # Debug: show label distribution for this subject
        unique, counts = np.unique(y, return_counts=True)
        print(f"  {subject_id}: {len(y)} windows | Classes: {dict(zip(unique.tolist(), counts.tolist()))}")

        with open(cache, "wb") as f:
            pickle.dump({"X": X, "y": y}, f)

        return X, y

    # --------------------------------------------------

    def load_all(self, root: str):
        subjects = sorted(
            p.stem.replace("_labeled_sleep", "")
            for p in (Path(root) / self.cfg.data.labels_dir).glob("*_labeled_sleep.txt")
        )

        print(f"\nLoading {len(subjects)} subjects...")
        Xs, ys = [], []
        for sid in subjects:
            X, y = self.load_subject(sid, root)
            Xs.append(X)
            ys.append(y)

        return np.concatenate(Xs), np.concatenate(ys)

    # --------------------------------------------------

    def prepare_data(self, use_cache: bool = True):
        X, y = self.load_all(self.cfg.data.root_path)

        print("\n" + "=" * 60)
        print("Data Distribution After Loading:")
        print("=" * 60)
        unique_classes, counts = np.unique(y, return_counts=True)
        class_names = {0: "Wake", 1: "NREM", 2: "REM"}
        total = len(y)
        
        for cls, count in zip(unique_classes, counts):
            name = class_names.get(cls, f"Unknown({cls})")
            pct = count / total * 100
            print(f"  {name:<6}: {count:6d} samples ({pct:5.1f}%)")
        print(f"  Total : {total:6d} samples")
        print("=" * 60)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.cfg.training.test_size_subjects,
            random_state=self.cfg.training.random_state,
            stratify=y,
        )

        scaler = None
        return X_train, X_test, y_train, y_test, scaler