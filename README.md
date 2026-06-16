# Subject-Specific SVM Decoding of Haxby fMRI

This repository contains an SVM-only subject-specific fMRI decoding experiment using the Haxby visual object dataset. The analysis trains and evaluates a linear support vector machine separately for each subject, using ventral temporal cortex voxel patterns to decode visual categories.

The main script is:

```text
advanced_subject_specific_haxby_experiments.py
```

The uploaded outputs are stored under:

```text
outputs_subject_specific_advanced/
```

This README documents the SVM experiment and its saved outputs.

## Project Goal

The goal is to test whether visual categories can be decoded from task-based fMRI activity in the Haxby dataset using a reproducible subject-specific SVM pipeline.

Three binary decoding tasks are evaluated:

- `face_vs_house`
- `face_vs_cat`
- `house_vs_chair`

The primary task is `face_vs_house`, a standard Haxby visual category decoding contrast.

## Method Summary

Each subject is analyzed independently. The classifier is trained and tested only within the same subject's voxel space, so the results should be interpreted as subject-specific decoding performance rather than cross-subject generalization.

The SVM pipeline is:

```text
SelectPercentile(f_classif) -> StandardScaler -> LinearSVC
```

The script searches these SVM hyperparameters:

- Feature-selection percentiles: `5`, `10`, `20`
- Linear SVM regularization values: `C = 0.1`, `1.0`, `10.0`

Evaluation uses complete Haxby runs/chunks as train, validation, and test partitions. Holding out whole runs helps avoid leakage from temporally related fMRI volumes appearing in both training and testing.

## Dataset

The experiment uses the Haxby 2001 fMRI dataset through Nilearn. For each available subject, the script uses:

- `bold.nii.gz`: functional fMRI image
- `mask4_vt.nii.gz`: ventral temporal cortex mask
- `labels.txt`: visual category labels and run/chunk identifiers

The local run used six subjects. Most subjects had 12 runs; subject 5 had 11 usable runs in the saved SVM outputs.

## Headline SVM Results

Results below are mean subject-level held-out test accuracy across six subjects.

| Task | Mean accuracy | Standard deviation | Best subject |
| --- | ---: | ---: | --- |
| `face_vs_house` | 89.13% | 3.42% | Subject 1, 93.98% |
| `house_vs_chair` | 82.89% | 6.65% | Subject 5, 90.40% |
| `face_vs_cat` | 71.09% | 10.25% | Subject 6, 82.87% |

The strongest and most stable result is `face_vs_house`, which is expected because faces and houses produce relatively separable ventral temporal activation patterns.

## Output Structure

Only the following output paths are needed for the SVM upload:

```text
outputs_subject_specific_advanced/
|-- figures/
|   |-- svm/
|   |-- svm_weight_maps/
|-- results/
|   |-- svm/
|   |-- svm_weight_maps/
|-- tables/
|   |-- all_results_svm.csv
|   |-- summary_results_svm_by_subject_task.csv
|   |-- summary_results_svm_by_task.csv
|   |-- subject_summary.csv
|   |-- skipped_subjects.csv
```

SVM output counts in the saved run:

- `results/svm/`: 231 text reports, including per-fold and pooled reports
- `figures/svm/`: 213 confusion matrix PNG files
- `results/svm_weight_maps/`: 142 SVM weight-map files and class-description files
- `figures/svm_weight_maps/`: 71 SVM weight-map PNG figures

The `svm_weight_maps` outputs are generated for the primary `face_vs_house` task.

## Important Output Files

- `outputs_subject_specific_advanced/tables/all_results_svm.csv`: every SVM fold result.
- `outputs_subject_specific_advanced/tables/summary_results_svm_by_subject_task.csv`: mean performance for each subject and task.
- `outputs_subject_specific_advanced/tables/summary_results_svm_by_task.csv`: final task-level SVM summary.
- `outputs_subject_specific_advanced/results/svm/`: detailed classification reports for each subject, fold, and task.
- `outputs_subject_specific_advanced/figures/svm/`: confusion matrices for each subject, fold, and task.
- `outputs_subject_specific_advanced/results/svm_weight_maps/`: NIfTI SVM coefficient maps for `face_vs_house`.
- `outputs_subject_specific_advanced/figures/svm_weight_maps/`: PNG visualizations of the SVM coefficient maps.

## Files to Upload

For an SVM-only upload, include:

```text
advanced_subject_specific_haxby_experiments.py
requirements_advanced.txt
README.md
outputs_subject_specific_advanced/figures/svm/
outputs_subject_specific_advanced/figures/svm_weight_maps/
outputs_subject_specific_advanced/results/svm/
outputs_subject_specific_advanced/results/svm_weight_maps/
outputs_subject_specific_advanced/tables/all_results_svm.csv
outputs_subject_specific_advanced/tables/summary_results_svm_by_subject_task.csv
outputs_subject_specific_advanced/tables/summary_results_svm_by_task.csv
outputs_subject_specific_advanced/tables/subject_summary.csv
outputs_subject_specific_advanced/tables/skipped_subjects.csv
```

## How to Run

Create and activate a Python environment, then install the dependencies:

```bash
pip install -r requirements_advanced.txt
```

The included script is configured to run the SVM experiment by default:

```python
RUN_SVM = True
RUN_CNN = False
```

Then run:

```bash
python advanced_subject_specific_haxby_experiments.py
```

The script writes outputs to `outputs_subject_specific_advanced/`.

## Notes

This project applies analysis-level preprocessing to already prepared Haxby NIfTI images. It performs masking, smoothing, detrending, temporal standardization, high-pass filtering, feature selection, and SVM classification. It does not perform full raw fMRI preprocessing such as slice-timing correction, motion correction, anatomical coregistration, susceptibility correction, or full spatial normalization.

The saved results are intended as a compact subject-specific SVM decoding report, not as a cross-subject generalization study.
