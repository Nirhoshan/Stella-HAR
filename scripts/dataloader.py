"""Data loading: dataset readers, windows, subject splits and prompt/label batches.

Expected --root layouts:
  hhar     Watch_accelerometer.csv, Watch_gyroscope.csv
  pamap2   PAMAP2_Dataset/Protocol/subject101.dat ... subject109.dat
  mhealth  MHEALTHDATASET/mHealth_subject1.log ... mHealth_subject10.log
  uschad   USC-HAD/Subject1/a1t1.mat ... USC-HAD/Subject14/a12t5.mat
"""

import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import torch
from torch.utils.data import Dataset

from utils import sliding_windows

IGNORE_INDEX = -100

# ---------------------------------------------------------------------------
# Readers. Each yields (subject, x [T, C] float32, class id) for every constant-label recording.
# ---------------------------------------------------------------------------

HHAR_CLASSES = ["bike", "sit", "stand", "walk", "stairsup", "stairsdown"]


def read_hhar(root):
    """Smartwatch accelerometer + gyroscope (6 channels), joined on (Creation_Time, User, Device, gt).

    One recording per (user, device, activity), in creation-time order; 'null' rows are dropped.
    """
    keys = ["Creation_Time", "User", "Device", "gt"]
    tables = []
    for filename, prefix in (("Watch_accelerometer.csv", "acc"), ("Watch_gyroscope.csv", "gyro")):
        df = pd.read_csv(Path(root) / filename, usecols=keys + ["x", "y", "z"])
        df = df[df["gt"].isin(HHAR_CLASSES)]
        tables.append(df.rename(columns={a: f"{prefix}_{a}" for a in "xyz"}))
    merged = tables[0].merge(tables[1], on=keys, how="inner").dropna()
    merged = merged.sort_values(["User", "Device", "Creation_Time"])
    channels = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
    for (user, _device, activity), group in merged.groupby(["User", "Device", "gt"]):
        yield user, group[channels].to_numpy(np.float32), HHAR_CLASSES.index(activity)


PAMAP2_ACTIVITIES = {
    1: "lying", 2: "sitting", 3: "standing", 4: "walking", 5: "running", 6: "cycling",
    7: "nordic_walking", 12: "ascending_stairs", 13: "descending_stairs",
    16: "vacuum_cleaning", 17: "ironing", 24: "rope_jumping",
}
_PAMAP2_IMU_FIELDS = ["temp", "acc16_x", "acc16_y", "acc16_z", "acc6_x", "acc6_y", "acc6_z", "gyro_x", "gyro_y",
                      "gyro_z", "mag_x", "mag_y", "mag_z", "orient_x", "orient_y", "orient_z", "orient_w"]
PAMAP2_COLUMNS = ["timestamp", "activity_id", "heartrate"] + [
    f"{imu}_{field}" for imu in ("hand", "chest", "ankle") for field in _PAMAP2_IMU_FIELDS
]
PAMAP2_CHANNELS = [f"{imu}_{s}_{a}" for imu in ("hand", "chest", "ankle") for s in ("acc16", "gyro", "mag") for a in "xyz"]

MHEALTH_ACTIVITIES = {
    1: "standing_still", 2: "sitting_relaxing", 3: "lying_down", 4: "walking", 5: "climbing_stairs",
    6: "waist_bends_forward", 7: "frontal_elevation_arms", 8: "knees_bending", 9: "cycling",
    10: "jogging", 11: "running", 12: "jump_front_back",
}
MHEALTH_COLUMNS = (
    ["chest_acc_x", "chest_acc_y", "chest_acc_z", "chest_ecg1", "chest_ecg2"]
    + [f"{part}_{s}_{a}" for part in ("ankle", "arm") for s in ("acc", "gyro", "mag") for a in "xyz"]
    + ["activity_id"]
)
MHEALTH_CHANNELS = [c for c in MHEALTH_COLUMNS if c not in ("chest_ecg1", "chest_ecg2", "activity_id")]


def _subject_files(root, pattern):
    """(subject id, path) for every file under root whose name matches pattern, sorted by path."""
    files = [
        (int(m.group(1)), path)
        for path in sorted(Path(root).rglob("*"), key=str)
        if (m := re.fullmatch(pattern, path.name, re.IGNORECASE)) and path.is_file()
    ]
    ids = [subject for subject, _ in files]
    if not files or len(set(ids)) != len(ids):
        raise FileNotFoundError(f"Expected exactly one '{pattern}' file per subject under {root}")
    return files


def _read_activity_tables(root, pattern, sep, columns, channels, activities):
    """PAMAP2/MHEALTH: one recording per (subject, activity); unlisted activities and NaN rows dropped."""
    ids = list(activities)
    for subject, path in _subject_files(root, pattern):
        df = pd.read_csv(path, sep=sep, header=None, na_values="NaN", low_memory=False)
        df.columns = columns
        df = df[df["activity_id"].isin(ids)][["activity_id"] + channels].dropna()
        for activity_id, group in df.groupby("activity_id"):
            yield subject, group[channels].to_numpy(np.float32), ids.index(int(activity_id))


def read_pamap2(root):
    """Hand, chest and ankle IMUs (16 g accelerometer, gyroscope, magnetometer): 27 channels, 100 Hz."""
    return _read_activity_tables(root, r"subject(\d+)\.dat", " ", PAMAP2_COLUMNS, PAMAP2_CHANNELS, PAMAP2_ACTIVITIES)


def read_mhealth(root):
    """Chest accelerometer, ankle and arm accelerometer/gyroscope/magnetometer: 21 channels, 50 Hz."""
    return _read_activity_tables(root, r"mhealth_subject(\d+)\.log", "\t", MHEALTH_COLUMNS, MHEALTH_CHANNELS, MHEALTH_ACTIVITIES)


USCHAD_CLASSES = [
    "walking forward", "walking left", "walking right", "walking upstairs", "walking downstairs",
    "running forward", "jumping up", "sitting", "standing", "sleeping", "elevator up", "elevator down",
]


def read_uschad(root):
    """Hip IMU, accelerometer + gyroscope (6 channels, 100 Hz); each .mat file is one trial."""
    for path in sorted(Path(root).rglob("*.mat"), key=str):
        match = re.fullmatch(r"subject(\d+)", path.parent.name, re.IGNORECASE)
        if match is None:
            continue
        mat = scipy.io.loadmat(path)
        label_key = "activity_number" if "activity_number" in mat else "activity_numbr"  # typo in one file
        label = int(np.asarray(mat[label_key]).flat[0]) - 1
        yield int(match.group(1)), mat["sensor_readings"].astype(np.float32), label


DATASETS = {  # name -> (reader, class names)
    "hhar": (read_hhar, HHAR_CLASSES),
    "pamap2": (read_pamap2, list(PAMAP2_ACTIVITIES.values())),
    "mhealth": (read_mhealth, list(MHEALTH_ACTIVITIES.values())),
    "uschad": (read_uschad, USCHAD_CLASSES),
}


def load_windows(dataset, root, win, stride):
    """{subject: (X [N, win, C] float32, Y [N] int64)} with windows cut inside each recording."""
    reader, _ = DATASETS[dataset]
    xs, ys = {}, {}
    for subject, x, label in reader(root):
        w = sliding_windows(x, win, stride)
        if len(w):
            xs.setdefault(subject, []).append(w)
            ys.setdefault(subject, []).append(np.full(len(w), label, dtype=np.int64))
    if not xs:
        raise RuntimeError(f"No {dataset} windows of {win} samples found under {root}")
    return {s: (np.concatenate(xs[s]), np.concatenate(ys[s])) for s in xs}


def gather(windows, subjects):
    """Concatenate (as a copy) the windows of the given subjects, in loading order."""
    missing = set(subjects) - set(windows)
    if missing:
        raise KeyError(f"No windows for subjects {sorted(missing, key=str)}; available: {list(windows)}")
    parts = [windows[s] for s in windows if s in set(subjects)]
    return np.concatenate([x for x, _ in parts]), np.concatenate([y for _, y in parts])


# ---------------------------------------------------------------------------
# Subject-independent splits
# ---------------------------------------------------------------------------

def make_splits(protocol, subjects, k_folds=5, test_subjects=None, seed=42):
    """List of (train_subjects, test_subjects).

    loso          one fold per subject
    kfold         subjects shuffled with seed, dealt round-robin into k_folds test groups
    holdout       one fold that tests test_subjects
    uschad_5fold  fold 1 tests subjects 13-14; folds 2-5 test four disjoint random pairs of subjects 1-12
    """
    subjects = list(subjects)
    if protocol == "loso":
        return [([s for s in subjects if s != t], [t]) for t in subjects]
    if protocol == "kfold":
        if not 2 <= k_folds <= len(subjects):
            raise ValueError(f"k_folds must be between 2 and {len(subjects)}")
        order = subjects[:]
        random.Random(seed).shuffle(order)
        groups = [order[i::k_folds] for i in range(k_folds)]
        return [([s for s in order if s not in group], group) for group in groups]
    if protocol == "holdout":
        return [([s for s in subjects if s not in test_subjects], list(test_subjects))]
    if protocol == "uschad_5fold":
        held_out = [13, 14]
        rest = sorted(s for s in subjects if s not in held_out)
        shuffled = rest[:]
        random.Random(seed).shuffle(shuffled)
        splits = [(rest, held_out)]
        for i in range(4):
            test = sorted(shuffled[2 * i: 2 * i + 2])
            splits.append((sorted(held_out + [s for s in rest if s not in test]), test))
        return splits
    raise ValueError(f"Unknown protocol {protocol!r}")


# ---------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------

def label_texts(dataset, style):
    """Label text per class: the activity names ('names') or 'class_<id>' ('class_id')."""
    names = DATASETS[dataset][1]
    return list(names) if style == "names" else [f"class_{i}" for i in range(len(names))]


class WindowDataset(Dataset):
    def __init__(self, X, Y):
        self.X, self.Y = X, Y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]), int(self.Y[idx])


class LabelPrompts:
    """Tokenised "<prompt> <label>" for every class (right-padded, one row per class).

    labels holds the label tokens and IGNORE_INDEX on prompt and padding positions. Row k is the
    training target of class k and the k-th candidate scored at inference.
    """

    def __init__(self, tokenizer, prompt, texts):
        enc = tokenizer([f"{prompt} {text}" for text in texts], padding=True, return_tensors="pt")
        labels = enc["input_ids"].clone()
        labels[:, : len(tokenizer(prompt)["input_ids"])] = IGNORE_INDEX
        labels[enc["attention_mask"] == 0] = IGNORE_INDEX
        if not (labels != IGNORE_INDEX).any(dim=1).all():
            raise ValueError("A label text has no tokens after the prompt")
        self.prompt, self.texts = prompt, list(texts)
        self.input_ids, self.attention_mask, self.labels = enc["input_ids"], enc["attention_mask"], labels

    def __len__(self):
        return len(self.texts)


class TrainCollator:
    """(window, class) pairs -> (sensor_x, input_ids, attention_mask, labels), augmenting the windows."""

    def __init__(self, prompts, augment=None):
        self.prompts, self.augment = prompts, augment

    def __call__(self, batch):
        sensor_x = torch.stack([x for x, _ in batch])
        if self.augment is not None:
            sensor_x = self.augment(sensor_x)
        y = torch.tensor([label for _, label in batch])
        p = self.prompts
        return sensor_x, p.input_ids[y], p.attention_mask[y], p.labels[y]
