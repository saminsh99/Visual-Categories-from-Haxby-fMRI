from __future__ import annotations

import math
import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import image, plotting
from nilearn.maskers import NiftiMasker
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset

    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    DataLoader = None
    Dataset = object
    TORCH_AVAILABLE = False

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(iterable, **_: Any):
        return iterable


PROJECT_TITLE = (
    "Advanced Subject-Specific Visual Category Decoding from fMRI Using the Haxby Dataset"
)

# Same core runtime controls/settings as advanced_haxby_kfold_experiments.py,
# but split within each subject by complete Haxby runs/chunks instead of by
# subject-level K-Fold.
SUBJECTS_TO_USE = None
TASKS = [("face", "house"), ("face", "cat"), ("house", "chair")]
MAIN_TASK = ("face", "house")

RUN_SVM = True
RUN_CNN = True
RUN_CNN_FOR_ALL_TASKS = False

VALIDATION_RUN_FRACTION = 0.25
RANDOM_STATE = 42

# Analysis-level preprocessing for already prepared educational Haxby data.
# This is not full raw fMRI preprocessing: no slice-timing correction, motion
# correction, anatomical coregistration, or full spatial normalization is done.
SMOOTHING_FWHM = 4
HIGH_PASS = 0.01
LOW_PASS = None
TR_SECONDS = 2.5

SVM_FEATURE_PERCENTILES = [5, 10, 20]
SVM_C_VALUES = [0.1, 1.0, 10.0]
SVM_MAX_ITER = 20000

CNN_EPOCHS = 30
CNN_BATCH_SIZE = 8
CNN_PATIENCE = 6
CNN_LEARNING_RATE = 1e-3
CNN_WEIGHT_DECAY = 1e-4
CNN_CROP_MARGIN_VOXELS = 2


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
HAXBY_DIR = DATA_DIR / "haxby2001"

OUTPUT_DIR = PROJECT_DIR / "outputs_subject_specific_advanced"
FIGURES_DIR = OUTPUT_DIR / "figures"
RESULTS_DIR = OUTPUT_DIR / "results"
REPORTS_DIR = OUTPUT_DIR / "reports"
MODELS_DIR = OUTPUT_DIR / "models"
TABLES_DIR = OUTPUT_DIR / "tables"
CACHE_DIR = OUTPUT_DIR / "cache"

SVM_RESULTS_DIR = RESULTS_DIR / "svm"
CNN_RESULTS_DIR = RESULTS_DIR / "cnn"
SVM_FIGURES_DIR = FIGURES_DIR / "svm"
CNN_FIGURES_DIR = FIGURES_DIR / "cnn"
CNN_MODELS_DIR = MODELS_DIR / "cnn"
SVM_WEIGHT_MAP_RESULTS_DIR = RESULTS_DIR / "svm_weight_maps"
SVM_WEIGHT_MAP_FIGURES_DIR = FIGURES_DIR / "svm_weight_maps"


@dataclass
class SubjectData:
    subject_id: int
    func_path: Path
    mask_path: Path
    labels_path: Path
    labels: pd.DataFrame
    func_shape: tuple[int, ...]
    mask_shape: tuple[int, ...]
    mask_voxel_count: int
    n_chunks: int


@dataclass
class SkippedSubject:
    subject_id: int
    reason: str


def setup_directories() -> None:
    for directory in [
        FIGURES_DIR,
        RESULTS_DIR,
        REPORTS_DIR,
        MODELS_DIR,
        TABLES_DIR,
        CACHE_DIR,
        SVM_RESULTS_DIR,
        CNN_RESULTS_DIR,
        SVM_FIGURES_DIR,
        CNN_FIGURES_DIR,
        CNN_MODELS_DIR,
        SVM_WEIGHT_MAP_RESULTS_DIR,
        SVM_WEIGHT_MAP_FIGURES_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def configure_warnings() -> None:
    warnings.filterwarnings(
        "ignore",
        message=r"\[NiftiMasker\.fit\] Generation of a mask has been requested.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r"The provided image has no sform in its header.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r"The 'zscore' strategy incorrectly uses population std.*",
        category=FutureWarning,
    )


def safe_task_name(classes: tuple[str, str]) -> str:
    return f"{classes[0]}_vs_{classes[1]}".replace(" ", "_").lower()


def percent(value: float) -> float:
    return 100.0 * float(value)


def join_ids(values: list[Any] | np.ndarray) -> str:
    return ",".join(str(value) for value in values)


def set_random_seeds() -> None:
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    if TORCH_AVAILABLE:
        torch.manual_seed(RANDOM_STATE)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(RANDOM_STATE)


def read_labels(labels_path: Path) -> pd.DataFrame:
    labels = pd.read_csv(labels_path, sep=r"\s+")
    if not {"labels", "chunks"}.issubset(labels.columns):
        raise ValueError(f"{labels_path} must contain columns named labels and chunks.")
    return labels


def discover_local_subjects() -> tuple[list[SubjectData], list[SkippedSubject]]:
    if SUBJECTS_TO_USE is None:
        subject_dirs = sorted(
            HAXBY_DIR.glob("subj*"),
            key=lambda path: int(path.name.replace("subj", ""))
            if path.name.replace("subj", "").isdigit()
            else 999,
        )
        subject_ids = [
            int(path.name.replace("subj", ""))
            for path in subject_dirs
            if path.is_dir() and path.name.replace("subj", "").isdigit()
        ]
    else:
        subject_ids = [int(subject_id) for subject_id in SUBJECTS_TO_USE]

    subjects: list[SubjectData] = []
    skipped: list[SkippedSubject] = []

    print("\nDiscovering local Haxby subjects...")
    for subject_id in subject_ids:
        subject_dir = HAXBY_DIR / f"subj{subject_id}"
        func_path = subject_dir / "bold.nii.gz"
        mask_path = subject_dir / "mask4_vt.nii.gz"
        labels_path = subject_dir / "labels.txt"
        missing = [str(path) for path in [func_path, mask_path, labels_path] if not path.exists()]
        if missing:
            skipped.append(SkippedSubject(subject_id, f"Missing files: {'; '.join(missing)}"))
            print(f"Skipped subject {subject_id}: missing files")
            continue

        try:
            labels = read_labels(labels_path)
            func_img = nib.load(str(func_path))
            mask_img = nib.load(str(mask_path))
            func_shape = tuple(func_img.shape)
            mask_shape = tuple(mask_img.shape)
            if len(func_shape) != 4:
                raise ValueError(f"Functional image is not 4D: {func_shape}")
            if len(labels) != func_shape[-1]:
                raise ValueError(
                    f"Labels count {len(labels)} does not match fMRI volumes {func_shape[-1]}."
                )
            mask_voxel_count = int(np.count_nonzero(mask_img.get_fdata() > 0))
            subject = SubjectData(
                subject_id=subject_id,
                func_path=func_path,
                mask_path=mask_path,
                labels_path=labels_path,
                labels=labels,
                func_shape=func_shape,
                mask_shape=mask_shape,
                mask_voxel_count=mask_voxel_count,
                n_chunks=int(labels["chunks"].nunique()),
            )
            subjects.append(subject)
            print(f"Included subject {subject_id}: {func_path}")
        except Exception as exc:
            skipped.append(
                SkippedSubject(subject_id, f"{type(exc).__name__}: {exc}")
            )
            print(f"Skipped subject {subject_id}: {exc}")

    return subjects, skipped


def build_nifti_masker(mask_path: Path) -> NiftiMasker:
    return NiftiMasker(
        mask_img=str(mask_path),
        smoothing_fwhm=SMOOTHING_FWHM,
        standardize=True,
        detrend=True,
        high_pass=HIGH_PASS,
        low_pass=LOW_PASS,
        t_r=TR_SECONDS,
        memory=str(CACHE_DIR),
        memory_level=1,
    )


def select_task_indices(
    labels: pd.DataFrame,
    classes: tuple[str, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    task_mask = labels["labels"].isin(classes).to_numpy()
    y = labels.loc[task_mask, "labels"].to_numpy()
    chunks = labels.loc[task_mask, "chunks"].to_numpy()
    return task_mask, y, chunks


def select_task_volumes(subject: SubjectData, classes: tuple[str, str]):
    task_mask, y, chunks = select_task_indices(subject.labels, classes)
    task_img = image.index_img(str(subject.func_path), task_mask)
    return task_img, y, chunks


def split_train_validation_runs(
    y: np.ndarray,
    chunks: np.ndarray,
    train_val_chunks: list[Any],
    subject_id: int,
    fold: int,
) -> tuple[list[Any], list[Any], str]:
    """Split non-test chunks into training and validation chunks."""
    train_val_chunks = sorted(train_val_chunks)
    if len(train_val_chunks) <= 1:
        return train_val_chunks, train_val_chunks, "Only one non-test run was available."

    n_validation = max(1, int(math.ceil(len(train_val_chunks) * VALIDATION_RUN_FRACTION)))
    if n_validation >= len(train_val_chunks):
        n_validation = len(train_val_chunks) - 1

    rng = np.random.default_rng(RANDOM_STATE + subject_id * 100 + fold)
    for _ in range(200):
        shuffled = train_val_chunks.copy()
        rng.shuffle(shuffled)
        validation_chunks = sorted(shuffled[:n_validation])
        train_chunks = sorted(shuffled[n_validation:])

        train_mask = np.isin(chunks, train_chunks)
        validation_mask = np.isin(chunks, validation_chunks)
        if len(np.unique(y[train_mask])) == 2 and len(np.unique(y[validation_mask])) == 2:
            return train_chunks, validation_chunks, ""

    shuffled = train_val_chunks.copy()
    rng.shuffle(shuffled)
    validation_chunks = sorted(shuffled[:n_validation])
    train_chunks = sorted(shuffled[n_validation:])
    return (
        train_chunks,
        validation_chunks,
        "Could not guarantee both classes in train/validation after random attempts.",
    )


def create_run_folds(subject: SubjectData, classes: tuple[str, str]) -> list[dict[str, Any]]:
    _, y, chunks = select_task_indices(subject.labels, classes)
    unique_chunks = sorted(np.unique(chunks).tolist())
    folds = []
    for fold, test_chunk in enumerate(unique_chunks, start=1):
        train_val_chunks = [chunk for chunk in unique_chunks if chunk != test_chunk]
        train_chunks, validation_chunks, note = split_train_validation_runs(
            y,
            chunks,
            train_val_chunks,
            subject.subject_id,
            fold,
        )
        folds.append(
            {
                "subject_id": subject.subject_id,
                "fold": fold,
                "train_chunks": train_chunks,
                "validation_chunks": validation_chunks,
                "test_chunks": [test_chunk],
                "validation_note": note,
            }
        )
    return folds


def build_svm_pipeline(percentile_value: int, c_value: float) -> Pipeline:
    return Pipeline(
        steps=[
            ("select", SelectPercentile(score_func=f_classif, percentile=percentile_value)),
            ("scale", StandardScaler()),
            ("classifier", LinearSVC(C=c_value, max_iter=SVM_MAX_ITER)),
        ]
    )


def save_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    title: str,
    figure_path: Path,
) -> None:
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_svm_weight_map(
    subject: SubjectData,
    masker: NiftiMasker,
    pipeline: Pipeline,
    fold: int,
    classes: tuple[str, str],
) -> None:
    selector = pipeline.named_steps["select"]
    scaler = pipeline.named_steps["scale"]
    classifier = pipeline.named_steps["classifier"]
    selected_weights = classifier.coef_.ravel().astype(np.float64)
    if hasattr(scaler, "scale_"):
        selected_weights = selected_weights / scaler.scale_

    mask_voxels = int(np.count_nonzero(masker.mask_img_.get_fdata() > 0))
    full_weight_vector = np.zeros(mask_voxels, dtype=np.float64)
    full_weight_vector[selector.get_support()] = selected_weights
    weight_img = masker.inverse_transform(full_weight_vector)

    task_name = safe_task_name(classes)
    nifti_path = SVM_WEIGHT_MAP_RESULTS_DIR / (
        f"svm_subject{subject.subject_id}_fold{fold}_{task_name}_weight_map.nii.gz"
    )
    figure_path = SVM_WEIGHT_MAP_FIGURES_DIR / (
        f"svm_subject{subject.subject_id}_fold{fold}_{task_name}_weight_map.png"
    )
    classes_path = SVM_WEIGHT_MAP_RESULTS_DIR / (
        f"svm_subject{subject.subject_id}_fold{fold}_{task_name}_classes.txt"
    )

    weight_img.to_filename(nifti_path)
    mean_func_img = image.mean_img(str(subject.func_path))
    display = plotting.plot_stat_map(
        weight_img,
        bg_img=mean_func_img,
        title=f"Subject {subject.subject_id} fold {fold}: {classes[0]} vs {classes[1]}",
        display_mode="z",
        cut_coords=7,
        colorbar=True,
        black_bg=False,
    )
    display.savefig(figure_path, dpi=150)
    display.close()

    with classes_path.open("w", encoding="utf-8") as file:
        file.write(f"LinearSVC classes: {list(classifier.classes_)}\n")
        file.write(
            "For binary LinearSVC, positive weights favor classifier.classes_[1] "
            "relative to classifier.classes_[0].\n"
        )


def run_svm_for_subject_task(
    subject: SubjectData,
    classes: tuple[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    task_name = safe_task_name(classes)
    class_names = list(classes)
    print(f"SVM subject {subject.subject_id} task {task_name}...")

    task_img, y, chunks = select_task_volumes(subject, classes)
    masker = build_nifti_masker(subject.mask_path)
    X = masker.fit_transform(task_img)
    folds = create_run_folds(subject, classes)

    fold_rows = []
    report_rows = []
    pooled_true = []
    pooled_pred = []

    for fold_info in folds:
        fold = int(fold_info["fold"])
        train_mask = np.isin(chunks, fold_info["train_chunks"])
        val_mask = np.isin(chunks, fold_info["validation_chunks"])
        test_mask = np.isin(chunks, fold_info["test_chunks"])

        X_train, y_train = X[train_mask], y[train_mask]
        X_val, y_val = X[val_mask], y[val_mask]
        X_test, y_test = X[test_mask], y[test_mask]

        best_score = (-np.inf, -np.inf)
        best_params = {"percentile": SVM_FEATURE_PERCENTILES[0], "C": SVM_C_VALUES[0]}
        for percentile_value in SVM_FEATURE_PERCENTILES:
            for c_value in SVM_C_VALUES:
                candidate = build_svm_pipeline(percentile_value, c_value)
                candidate.fit(X_train, y_train)
                val_pred = candidate.predict(X_val)
                val_accuracy = accuracy_score(y_val, val_pred)
                val_balanced = balanced_accuracy_score(y_val, val_pred)
                score = (val_balanced, val_accuracy)
                if score > best_score:
                    best_score = score
                    best_params = {"percentile": percentile_value, "C": c_value}

        X_train_val = np.vstack([X_train, X_val])
        y_train_val = np.concatenate([y_train, y_val])
        final_model = build_svm_pipeline(best_params["percentile"], best_params["C"])
        final_model.fit(X_train_val, y_train_val)

        train_pred = final_model.predict(X_train)
        val_pred = final_model.predict(X_val)
        test_pred = final_model.predict(X_test)
        train_accuracy = accuracy_score(y_train, train_pred)
        val_accuracy = accuracy_score(y_val, val_pred)
        test_accuracy = accuracy_score(y_test, test_pred)
        test_balanced_accuracy = balanced_accuracy_score(y_test, test_pred)
        pooled_true.extend(y_test.tolist())
        pooled_pred.extend(test_pred.tolist())

        cm = confusion_matrix(y_test, test_pred, labels=class_names)
        report = classification_report(
            y_test,
            test_pred,
            labels=class_names,
            target_names=class_names,
            zero_division=0,
        )
        n_features_after_selection = int(final_model.named_steps["select"].get_support().sum())

        report_path = SVM_RESULTS_DIR / (
            f"svm_subject{subject.subject_id}_fold{fold}_{task_name}_report.txt"
        )
        figure_path = SVM_FIGURES_DIR / (
            f"svm_subject{subject.subject_id}_fold{fold}_{task_name}_confusion_matrix.png"
        )
        with report_path.open("w", encoding="utf-8") as file:
            file.write(f"Model: SVM\nSubject: {subject.subject_id}\nTask: {task_name}\nFold: {fold}\n\n")
            file.write(f"Train chunks: {join_ids(fold_info['train_chunks'])}\n")
            file.write(f"Validation chunks: {join_ids(fold_info['validation_chunks'])}\n")
            file.write(f"Test chunks: {join_ids(fold_info['test_chunks'])}\n")
            if fold_info["validation_note"]:
                file.write(f"Validation note: {fold_info['validation_note']}\n")
            file.write("\n")
            file.write(f"Best percentile: {best_params['percentile']}\n")
            file.write(f"Best C: {best_params['C']}\n")
            file.write(f"Voxel features before selection: {X.shape[1]}\n")
            file.write(f"Features after selection: {n_features_after_selection}\n\n")
            file.write(f"Train accuracy: {train_accuracy:.4f} ({percent(train_accuracy):.2f}%)\n")
            file.write(f"Validation accuracy: {val_accuracy:.4f} ({percent(val_accuracy):.2f}%)\n")
            file.write(f"Test accuracy: {test_accuracy:.4f} ({percent(test_accuracy):.2f}%)\n")
            file.write(
                "Test balanced accuracy: "
                f"{test_balanced_accuracy:.4f} ({percent(test_balanced_accuracy):.2f}%)\n\n"
            )
            file.write("Classification report on held-out test run:\n")
            file.write(report)
            file.write("\nConfusion matrix:\n")
            file.write(np.array2string(cm))
            file.write("\n")

        save_confusion_matrix(
            cm,
            class_names,
            f"SVM subject {subject.subject_id} fold {fold}: {classes[0]} vs {classes[1]}\n"
            f"Test accuracy = {percent(test_accuracy):.2f}%",
            figure_path,
        )

        if classes == MAIN_TASK:
            save_svm_weight_map(subject, masker, final_model, fold, classes)

        row = {
            "model": "SVM",
            "subject_id": subject.subject_id,
            "fold": fold,
            "task": task_name,
            "train_chunks": join_ids(fold_info["train_chunks"]),
            "validation_chunks": join_ids(fold_info["validation_chunks"]),
            "test_chunks": join_ids(fold_info["test_chunks"]),
            "train_accuracy": train_accuracy,
            "train_accuracy_percent": percent(train_accuracy),
            "val_accuracy": val_accuracy,
            "val_accuracy_percent": percent(val_accuracy),
            "test_accuracy": test_accuracy,
            "test_accuracy_percent": percent(test_accuracy),
            "test_balanced_accuracy": test_balanced_accuracy,
            "test_balanced_accuracy_percent": percent(test_balanced_accuracy),
            "best_percentile": best_params["percentile"],
            "best_C": best_params["C"],
            "n_train": int(len(y_train)),
            "n_val": int(len(y_val)),
            "n_test": int(len(y_test)),
            "n_voxels_before_selection": int(X.shape[1]),
            "n_features_after_selection": n_features_after_selection,
            "cv_type": "subject_specific_leave_one_run_out",
        }
        fold_rows.append(row)
        report_rows.append(row)

    pooled_true_array = np.array(pooled_true)
    pooled_pred_array = np.array(pooled_pred)
    pooled_cm = confusion_matrix(pooled_true_array, pooled_pred_array, labels=class_names)
    pooled_report_path = SVM_RESULTS_DIR / f"svm_subject{subject.subject_id}_{task_name}_pooled_report.txt"
    with pooled_report_path.open("w", encoding="utf-8") as file:
        file.write(f"Subject {subject.subject_id} pooled held-out SVM report: {task_name}\n")
        file.write(classification_report(
            pooled_true_array,
            pooled_pred_array,
            labels=class_names,
            target_names=class_names,
            zero_division=0,
        ))
        file.write("\nPooled confusion matrix:\n")
        file.write(np.array2string(pooled_cm))
        file.write("\n")

    return fold_rows, report_rows


def get_subject_mask_bbox(subject: SubjectData) -> tuple[slice, slice, slice]:
    mask = nib.load(str(subject.mask_path)).get_fdata() > 0
    coords = np.argwhere(mask)
    if coords.size == 0:
        raise RuntimeError(f"Subject {subject.subject_id} VT mask is empty.")
    mins = np.maximum(coords.min(axis=0) - CNN_CROP_MARGIN_VOXELS, 0)
    maxs = np.minimum(coords.max(axis=0) + CNN_CROP_MARGIN_VOXELS + 1, mask.shape)
    return tuple(slice(int(mins[axis]), int(maxs[axis])) for axis in range(3))


def prepare_cnn_arrays_for_subject(
    subject: SubjectData,
    classes: tuple[str, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int]]:
    task_img, labels, chunks = select_task_volumes(subject, classes)
    crop_slices = get_subject_mask_bbox(subject)
    mask = nib.load(str(subject.mask_path)).get_fdata() > 0
    cropped_mask = mask[crop_slices].astype(np.float32)
    data = task_img.get_fdata(dtype=np.float32)
    if data.ndim == 3:
        data = data[..., np.newaxis]
    cropped = data[crop_slices + (slice(None),)] * cropped_mask[..., np.newaxis]
    X = np.moveaxis(cropped, -1, 0).astype(np.float32)
    y = np.array([0 if label == classes[0] else 1 for label in labels], dtype=np.int64)
    return X, y, chunks, tuple(int(dim) for dim in X.shape[1:])


if TORCH_AVAILABLE:

    class HaxbyVolumeDataset(Dataset):
        def __init__(self, X: np.ndarray, y: np.ndarray):
            self.X = torch.from_numpy(X[:, np.newaxis, ...].astype(np.float32))
            self.y = torch.from_numpy(y.astype(np.int64))

        def __len__(self) -> int:
            return int(self.y.shape[0])

        def __getitem__(self, index: int):
            return self.X[index], self.y[index]


    class Small3DCNN(nn.Module):
        def __init__(self, n_classes: int = 2):
            super().__init__()
            self.block1 = nn.Sequential(
                nn.Conv3d(1, 8, kernel_size=3, padding=1),
                nn.BatchNorm3d(8),
                nn.ReLU(inplace=True),
            )
            self.block2 = nn.Sequential(
                nn.Conv3d(8, 16, kernel_size=3, padding=1),
                nn.BatchNorm3d(16),
                nn.ReLU(inplace=True),
            )
            self.block3 = nn.Sequential(
                nn.Conv3d(16, 32, kernel_size=3, padding=1),
                nn.BatchNorm3d(32),
                nn.ReLU(inplace=True),
            )
            self.pool = nn.MaxPool3d(kernel_size=2)
            self.global_pool = nn.AdaptiveAvgPool3d(1)
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(p=0.35),
                nn.Linear(32, n_classes),
            )

        def forward(self, x):
            x = self.block1(x)
            if min(x.shape[-3:]) >= 2:
                x = self.pool(x)
            x = self.block2(x)
            if min(x.shape[-3:]) >= 2:
                x = self.pool(x)
            x = self.block3(x)
            x = self.global_pool(x)
            return self.classifier(x)

else:

    class HaxbyVolumeDataset:  # type: ignore[no-redef]
        pass


    class Small3DCNN:  # type: ignore[no-redef]
        pass


def standardize_cnn_splits(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = float(X_train.mean())
    std = float(X_train.std())
    if std < 1e-6:
        std = 1.0
    return (
        ((X_train - mean) / std).astype(np.float32),
        ((X_val - mean) / std).astype(np.float32),
        ((X_test - mean) / std).astype(np.float32),
    )


def evaluate_cnn_model(model: Any, X: np.ndarray, y: np.ndarray, device: Any) -> dict[str, Any]:
    dataset = HaxbyVolumeDataset(X, y)
    loader = DataLoader(dataset, batch_size=CNN_BATCH_SIZE, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    model.eval()
    y_true = []
    y_pred = []
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for batch_X, batch_y in loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            pred = logits.argmax(dim=1)
            y_true.extend(batch_y.cpu().numpy().tolist())
            y_pred.extend(pred.cpu().numpy().tolist())
            total_loss += float(loss.item()) * int(batch_y.shape[0])
            total_count += int(batch_y.shape[0])

    y_true = np.array(y_true, dtype=np.int64)
    y_pred = np.array(y_pred, dtype=np.int64)
    return {
        "loss": total_loss / max(1, total_count),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def train_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    checkpoint_path: Path,
    input_shape: tuple[int, int, int],
    classes: tuple[str, str],
) -> tuple[Any, int]:
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is not installed.")

    set_random_seeds()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Small3DCNN(n_classes=2).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=CNN_LEARNING_RATE,
        weight_decay=CNN_WEIGHT_DECAY,
    )
    criterion = nn.CrossEntropyLoss()
    train_dataset = HaxbyVolumeDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=CNN_BATCH_SIZE, shuffle=True)

    best_state = None
    best_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0
    for epoch in tqdm(range(1, CNN_EPOCHS + 1), desc="CNN epochs", leave=False):
        model.train()
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

        val_metrics = evaluate_cnn_model(model, X_val, y_val, device)
        val_loss = float(val_metrics["loss"])
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            torch.save(
                {
                    "model_state_dict": best_state,
                    "best_epoch": best_epoch,
                    "input_shape": input_shape,
                    "classes": classes,
                    "cnn_type": "Small3DCNN",
                },
                checkpoint_path,
            )
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= CNN_PATIENCE:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch


def run_cnn_for_subject_task(
    subject: SubjectData,
    classes: tuple[str, str],
) -> list[dict[str, Any]]:
    if not TORCH_AVAILABLE:
        print("PyTorch is not installed. CNN experiment will be skipped.")
        return []

    task_name = safe_task_name(classes)
    print(f"CNN subject {subject.subject_id} task {task_name}...")
    X_all, y_all, chunks, input_shape = prepare_cnn_arrays_for_subject(subject, classes)
    folds = create_run_folds(subject, classes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = list(classes)
    rows = []

    for fold_info in folds:
        fold = int(fold_info["fold"])
        train_mask = np.isin(chunks, fold_info["train_chunks"])
        val_mask = np.isin(chunks, fold_info["validation_chunks"])
        test_mask = np.isin(chunks, fold_info["test_chunks"])
        X_train, y_train = X_all[train_mask], y_all[train_mask]
        X_val, y_val = X_all[val_mask], y_all[val_mask]
        X_test, y_test = X_all[test_mask], y_all[test_mask]
        X_train, X_val, X_test = standardize_cnn_splits(X_train, X_val, X_test)

        checkpoint_path = CNN_MODELS_DIR / (
            f"cnn_subject{subject.subject_id}_fold{fold}_{task_name}_best.pt"
        )
        model, best_epoch = train_cnn(
            X_train,
            y_train,
            X_val,
            y_val,
            checkpoint_path,
            input_shape,
            classes,
        )
        train_metrics = evaluate_cnn_model(model, X_train, y_train, device)
        val_metrics = evaluate_cnn_model(model, X_val, y_val, device)
        test_metrics = evaluate_cnn_model(model, X_test, y_test, device)

        train_accuracy = float(train_metrics["accuracy"])
        val_accuracy = float(val_metrics["accuracy"])
        test_accuracy = float(test_metrics["accuracy"])
        test_balanced_accuracy = float(test_metrics["balanced_accuracy"])
        cm = confusion_matrix(test_metrics["y_true"], test_metrics["y_pred"], labels=[0, 1])
        report = classification_report(
            test_metrics["y_true"],
            test_metrics["y_pred"],
            labels=[0, 1],
            target_names=class_names,
            zero_division=0,
        )

        report_path = CNN_RESULTS_DIR / (
            f"cnn_subject{subject.subject_id}_fold{fold}_{task_name}_report.txt"
        )
        figure_path = CNN_FIGURES_DIR / (
            f"cnn_subject{subject.subject_id}_fold{fold}_{task_name}_confusion_matrix.png"
        )
        with report_path.open("w", encoding="utf-8") as file:
            file.write(f"Model: CNN\nSubject: {subject.subject_id}\nTask: {task_name}\nFold: {fold}\n\n")
            file.write(f"Train chunks: {join_ids(fold_info['train_chunks'])}\n")
            file.write(f"Validation chunks: {join_ids(fold_info['validation_chunks'])}\n")
            file.write(f"Test chunks: {join_ids(fold_info['test_chunks'])}\n\n")
            file.write(f"CNN type: Small3DCNN\n")
            file.write(f"Input shape: {input_shape}\n")
            file.write(f"Best epoch: {best_epoch}\n")
            file.write(f"Checkpoint: {checkpoint_path}\n\n")
            file.write(f"Train accuracy: {train_accuracy:.4f} ({percent(train_accuracy):.2f}%)\n")
            file.write(f"Validation accuracy: {val_accuracy:.4f} ({percent(val_accuracy):.2f}%)\n")
            file.write(f"Test accuracy: {test_accuracy:.4f} ({percent(test_accuracy):.2f}%)\n")
            file.write(
                "Test balanced accuracy: "
                f"{test_balanced_accuracy:.4f} ({percent(test_balanced_accuracy):.2f}%)\n\n"
            )
            file.write("Classification report on held-out test run:\n")
            file.write(report)
            file.write("\nConfusion matrix:\n")
            file.write(np.array2string(cm))
            file.write("\n")

        save_confusion_matrix(
            cm,
            class_names,
            f"CNN subject {subject.subject_id} fold {fold}: {classes[0]} vs {classes[1]}\n"
            f"Test accuracy = {percent(test_accuracy):.2f}%",
            figure_path,
        )

        rows.append(
            {
                "model": "CNN",
                "subject_id": subject.subject_id,
                "fold": fold,
                "task": task_name,
                "train_chunks": join_ids(fold_info["train_chunks"]),
                "validation_chunks": join_ids(fold_info["validation_chunks"]),
                "test_chunks": join_ids(fold_info["test_chunks"]),
                "train_accuracy": train_accuracy,
                "train_accuracy_percent": percent(train_accuracy),
                "val_accuracy": val_accuracy,
                "val_accuracy_percent": percent(val_accuracy),
                "test_accuracy": test_accuracy,
                "test_accuracy_percent": percent(test_accuracy),
                "test_balanced_accuracy": test_balanced_accuracy,
                "test_balanced_accuracy_percent": percent(test_balanced_accuracy),
                "best_epoch": int(best_epoch),
                "n_train": int(len(y_train)),
                "n_val": int(len(y_val)),
                "n_test": int(len(y_test)),
                "input_shape": str(input_shape),
                "cnn_type": "Small3DCNN",
                "cv_type": "subject_specific_leave_one_run_out",
            }
        )

    return rows


SUMMARY_COLUMNS = [
    "model",
    "subject_id",
    "task",
    "number_of_folds",
    "mean_test_accuracy",
    "std_test_accuracy",
    "mean_test_accuracy_percent",
    "std_test_accuracy_percent",
    "mean_test_balanced_accuracy",
    "std_test_balanced_accuracy",
    "mean_test_balanced_accuracy_percent",
    "std_test_balanced_accuracy_percent",
    "best_fold",
    "best_fold_test_accuracy",
    "best_fold_test_accuracy_percent",
]


def summarize_by_subject_task(results_df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    if results_df.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    rows = []
    for (subject_id, task_name), group in results_df.groupby(["subject_id", "task"], sort=True):
        group = group.sort_values("fold")
        accuracies = group["test_accuracy"].astype(float)
        balanced = group["test_balanced_accuracy"].astype(float)
        ddof = 1 if len(group) > 1 else 0
        best_row = group.loc[group["test_accuracy"].astype(float).idxmax()]
        rows.append(
            {
                "model": model_name,
                "subject_id": int(subject_id),
                "task": task_name,
                "number_of_folds": int(len(group)),
                "mean_test_accuracy": float(accuracies.mean()),
                "std_test_accuracy": float(accuracies.std(ddof=ddof)),
                "mean_test_accuracy_percent": percent(float(accuracies.mean())),
                "std_test_accuracy_percent": percent(float(accuracies.std(ddof=ddof))),
                "mean_test_balanced_accuracy": float(balanced.mean()),
                "std_test_balanced_accuracy": float(balanced.std(ddof=ddof)),
                "mean_test_balanced_accuracy_percent": percent(float(balanced.mean())),
                "std_test_balanced_accuracy_percent": percent(float(balanced.std(ddof=ddof))),
                "best_fold": int(best_row["fold"]),
                "best_fold_test_accuracy": float(best_row["test_accuracy"]),
                "best_fold_test_accuracy_percent": percent(float(best_row["test_accuracy"])),
            }
        )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def summarize_by_task(subject_task_summary: pd.DataFrame) -> pd.DataFrame:
    if subject_task_summary.empty:
        return pd.DataFrame()
    rows = []
    for (model_name, task_name), group in subject_task_summary.groupby(["model", "task"], sort=True):
        mean_acc = group["mean_test_accuracy"].astype(float)
        mean_bal = group["mean_test_balanced_accuracy"].astype(float)
        ddof = 1 if len(group) > 1 else 0
        best_row = group.loc[group["mean_test_accuracy"].astype(float).idxmax()]
        rows.append(
            {
                "model": model_name,
                "task": task_name,
                "number_of_subjects": int(len(group)),
                "mean_of_subject_mean_accuracy": float(mean_acc.mean()),
                "std_of_subject_mean_accuracy": float(mean_acc.std(ddof=ddof)),
                "mean_of_subject_mean_accuracy_percent": percent(float(mean_acc.mean())),
                "std_of_subject_mean_accuracy_percent": percent(float(mean_acc.std(ddof=ddof))),
                "mean_of_subject_mean_balanced_accuracy": float(mean_bal.mean()),
                "std_of_subject_mean_balanced_accuracy": float(mean_bal.std(ddof=ddof)),
                "mean_of_subject_mean_balanced_accuracy_percent": percent(float(mean_bal.mean())),
                "std_of_subject_mean_balanced_accuracy_percent": percent(float(mean_bal.std(ddof=ddof))),
                "best_subject": int(best_row["subject_id"]),
                "best_subject_mean_accuracy": float(best_row["mean_test_accuracy"]),
                "best_subject_mean_accuracy_percent": percent(float(best_row["mean_test_accuracy"])),
            }
        )
    return pd.DataFrame(rows)


def write_data_report(
    subjects: list[SubjectData],
    skipped_subjects: list[SkippedSubject],
) -> None:
    subject_rows = []
    for subject in subjects:
        subject_rows.append(
            {
                "subject_id": subject.subject_id,
                "func_path": str(subject.func_path),
                "mask_path": str(subject.mask_path),
                "labels_path": str(subject.labels_path),
                "func_shape": str(subject.func_shape),
                "mask_shape": str(subject.mask_shape),
                "mask_voxel_count": subject.mask_voxel_count,
                "number_of_chunks_runs": subject.n_chunks,
                "class_counts": str(subject.labels["labels"].value_counts().sort_index().to_dict()),
            }
        )
    pd.DataFrame(subject_rows).to_csv(TABLES_DIR / "subject_summary.csv", index=False)
    pd.DataFrame(
        [{"subject_id": item.subject_id, "reason": item.reason} for item in skipped_subjects],
        columns=["subject_id", "reason"],
    ).to_csv(TABLES_DIR / "skipped_subjects.csv", index=False)

    report_path = REPORTS_DIR / "data_summary_report.txt"
    with report_path.open("w", encoding="utf-8") as file:
        file.write(f"{PROJECT_TITLE}\n")
        file.write("Data Summary Report\n")
        file.write("=" * 80 + "\n\n")
        file.write("Strategy:\n")
        file.write(
            "This script keeps the advanced preprocessing/model settings but "
            "runs subject-specific experiments. Within each subject, each outer "
            "fold holds out a complete Haxby run/chunk as the test set. Validation "
            "runs are selected only from the remaining non-test runs.\n\n"
        )
        file.write(
            "Preprocessing is analysis-level only: task-volume selection, subject "
            "VT masking, smoothing, detrending, z-scoring, and optional filtering. "
            "It is not full raw fMRI preprocessing.\n\n"
        )
        file.write(f"Tasks: {', '.join(safe_task_name(task) for task in TASKS)}\n")
        file.write(f"Smoothing FWHM: {SMOOTHING_FWHM}\n")
        file.write(f"High-pass: {HIGH_PASS}\n")
        file.write(f"Low-pass: {LOW_PASS}\n")
        file.write(f"TR seconds: {TR_SECONDS}\n")
        file.write(f"SVM percentiles: {SVM_FEATURE_PERCENTILES}\n")
        file.write(f"SVM C values: {SVM_C_VALUES}\n")
        file.write(f"CNN enabled: {RUN_CNN}\n")
        file.write(f"CNN all tasks: {RUN_CNN_FOR_ALL_TASKS}\n\n")
        file.write("Included subjects:\n")
        for subject in subjects:
            file.write(
                f"  Subject {subject.subject_id}: shape={subject.func_shape}, "
                f"mask_voxels={subject.mask_voxel_count}, chunks={subject.n_chunks}\n"
            )
        if skipped_subjects:
            file.write("\nSkipped subjects:\n")
            for item in skipped_subjects:
                file.write(f"  Subject {item.subject_id}: {item.reason}\n")
        else:
            file.write("\nSkipped subjects: none\n")


def write_final_report(
    svm_results_df: pd.DataFrame,
    cnn_results_df: pd.DataFrame,
    all_subject_task_summary: pd.DataFrame,
    all_task_summary: pd.DataFrame,
) -> None:
    report_path = REPORTS_DIR / "final_subject_specific_advanced_report.txt"
    with report_path.open("w", encoding="utf-8") as file:
        file.write(f"{PROJECT_TITLE}\n")
        file.write("Final Report\n")
        file.write("=" * 80 + "\n\n")
        file.write(
            "These are subject-specific results using the advanced preprocessing "
            "and model-selection settings. They are not subject-level K-Fold "
            "cross-subject results.\n\n"
        )

        file.write("Average Performance Across Subject-Specific Run Splits\n")
        file.write("-" * 80 + "\n")
        file.write(
            "Model | Subject | Task | Mean Test Accuracy (%) | Std (%) | "
            "Mean Balanced Accuracy (%) | Std (%)\n"
        )
        if all_subject_task_summary.empty:
            file.write("No subject-task summaries available.\n")
        else:
            for _, row in all_subject_task_summary.sort_values(["model", "subject_id", "task"]).iterrows():
                file.write(
                    f"{row['model']} | {int(row['subject_id'])} | {row['task']} | "
                    f"{float(row['mean_test_accuracy_percent']):.2f} | "
                    f"{float(row['std_test_accuracy_percent']):.2f} | "
                    f"{float(row['mean_test_balanced_accuracy_percent']):.2f} | "
                    f"{float(row['std_test_balanced_accuracy_percent']):.2f}\n"
                )

        file.write("\nAverage Performance Across Subjects\n")
        file.write("-" * 80 + "\n")
        file.write(
            "Model | Task | Mean Of Subject Mean Accuracy (%) | Std Across Subjects (%) | "
            "Mean Balanced Accuracy (%) | Std Across Subjects (%)\n"
        )
        if all_task_summary.empty:
            file.write("No across-subject summaries available.\n")
        else:
            for _, row in all_task_summary.sort_values(["model", "task"]).iterrows():
                file.write(
                    f"{row['model']} | {row['task']} | "
                    f"{float(row['mean_of_subject_mean_accuracy_percent']):.2f} | "
                    f"{float(row['std_of_subject_mean_accuracy_percent']):.2f} | "
                    f"{float(row['mean_of_subject_mean_balanced_accuracy_percent']):.2f} | "
                    f"{float(row['std_of_subject_mean_balanced_accuracy_percent']):.2f}\n"
                )

        file.write("\nIndividual Fold Results\n")
        file.write("-" * 80 + "\n")
        result_tables = [table for table in [svm_results_df, cnn_results_df] if not table.empty]
        all_results = pd.concat(result_tables, ignore_index=True) if result_tables else pd.DataFrame()
        if all_results.empty:
            file.write("No fold-level results available.\n")
        else:
            for _, row in all_results.sort_values(["model", "subject_id", "task", "fold"]).iterrows():
                file.write(
                    f"{row['model']} subject {int(row['subject_id'])} {row['task']} "
                    f"fold {int(row['fold'])}: test accuracy "
                    f"{float(row['test_accuracy_percent']):.2f}%, balanced "
                    f"{float(row['test_balanced_accuracy_percent']):.2f}%\n"
                )

        file.write("\nInterpretation and limitations:\n")
        file.write(
            "Subject-specific decoding is usually easier than cross-subject "
            "decoding because training and testing happen in the same subject's "
            "voxel space. These results are useful as a within-subject reference "
            "for the advanced subject-level K-Fold experiment. Haxby is small, "
            "CNNs may overfit, and these are visual-category decoding results, "
            "not clinical predictions.\n"
        )


def main() -> None:
    print(PROJECT_TITLE)
    setup_directories()
    configure_warnings()
    set_random_seeds()

    subjects, skipped_subjects = discover_local_subjects()
    if not subjects:
        raise RuntimeError("No valid Haxby subjects were found.")
    write_data_report(subjects, skipped_subjects)

    svm_rows: list[dict[str, Any]] = []
    cnn_rows: list[dict[str, Any]] = []

    if RUN_SVM:
        print("\nRunning subject-specific SVM experiments...")
        for subject in subjects:
            for classes in TASKS:
                fold_rows, _ = run_svm_for_subject_task(subject, classes)
                svm_rows.extend(fold_rows)

    if RUN_CNN:
        print("\nRunning subject-specific CNN experiments...")
        cnn_tasks = TASKS if RUN_CNN_FOR_ALL_TASKS else [MAIN_TASK]
        for subject in subjects:
            for classes in cnn_tasks:
                cnn_rows.extend(run_cnn_for_subject_task(subject, classes))

    svm_results_df = pd.DataFrame(svm_rows)
    cnn_results_df = pd.DataFrame(cnn_rows)
    svm_results_df.to_csv(TABLES_DIR / "all_results_svm.csv", index=False)
    cnn_results_df.to_csv(TABLES_DIR / "all_results_cnn.csv", index=False)

    svm_summary = summarize_by_subject_task(svm_results_df, "SVM")
    cnn_summary = summarize_by_subject_task(cnn_results_df, "CNN")
    summary_tables = [table for table in [svm_summary, cnn_summary] if not table.empty]
    all_subject_task_summary = (
        pd.concat(summary_tables, ignore_index=True)
        if summary_tables
        else pd.DataFrame(columns=SUMMARY_COLUMNS)
    )

    svm_task_summary = summarize_by_task(svm_summary)
    cnn_task_summary = summarize_by_task(cnn_summary)
    task_summary_tables = [
        table for table in [svm_task_summary, cnn_task_summary] if not table.empty
    ]
    all_task_summary = (
        pd.concat(task_summary_tables, ignore_index=True)
        if task_summary_tables
        else pd.DataFrame()
    )

    svm_summary.to_csv(TABLES_DIR / "summary_results_svm_by_subject_task.csv", index=False)
    cnn_summary.to_csv(TABLES_DIR / "summary_results_cnn_by_subject_task.csv", index=False)
    all_subject_task_summary.to_csv(
        TABLES_DIR / "summary_results_all_models_by_subject_task.csv",
        index=False,
    )
    svm_task_summary.to_csv(TABLES_DIR / "summary_results_svm_by_task.csv", index=False)
    cnn_task_summary.to_csv(TABLES_DIR / "summary_results_cnn_by_task.csv", index=False)
    all_task_summary.to_csv(TABLES_DIR / "summary_results_all_models_by_task.csv", index=False)

    write_final_report(
        svm_results_df,
        cnn_results_df,
        all_subject_task_summary,
        all_task_summary,
    )

    print("\nAdvanced subject-specific experiment complete.")
    print(f"SVM results: {SVM_RESULTS_DIR}")
    print(f"CNN results: {CNN_RESULTS_DIR}")
    print(f"Tables: {TABLES_DIR}")
    print(f"Reports: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
