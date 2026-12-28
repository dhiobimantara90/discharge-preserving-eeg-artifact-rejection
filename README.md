# Discharge-preserving channel-level EEG artifact rejection

This repository contains the experiment code for the following manuscript:

> Bimantara D. D., Sunaryono D., Amaliah B. *Preserving epileptiform discharges in channel-level EEG artifact
> rejection: joint training on heterogeneous labels versus separate detectors.* Submitted to Biomedical Signal
> Processing and Control.

The detector scores each one-second segment of each bipolar channel ("channel unit"). It is trained jointly on two
corpora with different label vocabularies: the TUH EEG Artifact Corpus (TUAR) and the TUH EEG Events Corpus (TUEV).
Two further corpora serve as external tests: the PhysioMotion Artifact dataset for artifact detection and vEpiSet for
the rejection of epileptiform discharges. Epileptiform activity serves as a negative for the artifact output and as a
positive for a pathology output. A pathology-aware score then combines the two outputs as
`s_w = p_ANY * (1 - p_PATH)^w`.

The alternative is a detector pair: a detector trained on TUAR alone and a separate discharge detector trained on TUEV,
combined with the same formula. The results do not show an advantage of the joint detector over the pair (see
[Detector pair](#detector-pair-steps-19-and-20)).

The repository holds the code of the experiments (data preparation, training, evaluation, and statistics), the
patient-level partitions, and the aggregated result files behind the reported numbers. It contains no EEG data and no
trained models.

## Data

| Corpus | Version | Access |
|---|---|---|
| TUH EEG Artifact Corpus (TUAR) | v3.0.1 | On request from the Neural Engineering Data Consortium (NEDC), Temple University, after a signed data use agreement |
| TUH EEG Events Corpus (TUEV) | v2.0.0 | NEDC, same agreement |
| PhysioMotion Artifact (external test) | OpenNeuro ds006386, v1.0.1 | Open access |
| vEpiSet (external test only) | Figshare doi:10.6084/m9.figshare.28069568, v2 | Open access; `20_vepiset_cache.py` reads the MAT files of the Figshare archive |

The TUH corpora may not be redistributed. Please request them from the NEDC
(https://isip.piconepress.com/projects/nedc/html/tuh_eeg/) and cite the corpora you use:

- **TUAR:** G. Buckwalter et al., "Recent Advances in the TUH EEG Corpus: Improving the Interrater Agreement for
  Artifacts and Epileptiform Events," IEEE SPMB, 2021, doi:10.1109/SPMB52430.2021.9672302; A. Hamid et al., "The
  Temple University Artifact Corpus: An Annotated Corpus of EEG Artifacts," IEEE SPMB, 2020,
  doi:10.1109/SPMB50085.2020.9353647.
- **TUEV:** A. Harati et al., "Improved EEG Event Classification Using Differential Energy," IEEE SPMB, 2015,
  doi:10.1109/SPMB.2015.7405421.
- **TUH EEG Corpus (parent of both):** I. Obeid and J. Picone, "The Temple University Hospital EEG Data Corpus,"
  Frontiers in Neuroscience 10:196, 2016, doi:10.3389/fnins.2016.00196.
- **PhysioMotion Artifact:** J. Yu and A. He, OpenNeuro ds006386, version 1.0.1,
  doi:10.18112/openneuro.ds006386.v1.0.1.
- **vEpiSet:** N. Lin et al., "An EEG dataset for interictal epileptiform discharge with spatial distribution
  information," Scientific Data 12:229, 2025, doi:10.1038/s41597-025-04572-1.

The scripts expect the following layout, with this repository as one folder
next to the data:

```
<ROOT>/
  edf/                     TUAR v3.0.1 (EDF files and the *.csv / *_seiz.csv annotations)
  TUEV/Train/...           TUEV v2.0.0 training set (EDF + .rec)
  TUEV/Eval/...            TUEV v2.0.0 evaluation set (EDF + .rec)
  <this repository>/       scripts
```

PhysioMotion is read from `<ROOT>/../../../ds006386` by default. You can set the environment variable
`PHYSIOMOTION_DIR` to point to another location.

## Environment

Python 3.11.9 with the packages in `requirements.txt` (PyTorch 2.5.1 with CUDA 12.1 was used). All training ran on
one NVIDIA GeForce RTX 3060 GPU under Windows 11.

```
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

## Patient-level partitions

`splits/splits_5fold.csv` lists every recording with its corpus, patient or subject, and its role in each of the five
folds (`train`, `val`, `test`, `unused`, `excluded`). The same table is produced by `partition.py` with seed 42.

- **TUAR:** patients are assigned to five folds; one in seven training patients forms the validation set.
- **TUEV:** the official evaluation partition is the test set, and 15% of the training patients form the validation
  set. Three training files whose patient identifier also occurs in TUAR are unused. The numbers of the evaluation
  files do not identify patients, so the column `patient` gives the cluster of linked files (same class and number, or
  identical signal) that replaces the patient in the bootstrap.
- **PhysioMotion:** external test corpus, all 30 subjects are test data in every fold.

### Shared and repeated recordings

TUAR and TUEV contain some of the same recordings under different identifiers, and TUEV contains some recordings twice.
`38_shared_recordings.py` finds them by signal matching (`results/shared_recordings.csv`), and the recordings are left
out of the test sets (role `excluded`), so that no test recording occurs in the training data:

- **TUEV test set:** the second file of each repeated pair and all files linked to a TUAR recording (24 of 159 files;
  135 files in 120 clusters remain).
- **TUAR test sets:** the 11 patients with a recording in the TUEV training partition.

The training and validation sets are not changed. The signal search does not detect different recordings of the same
patient. `partition.py` needs `results/shared_recordings.csv`, which is part of this repository, so script 38 has to be
run only to repeat the search.

## Pipeline

Run the scripts from the repository folder in this order.

| Step | Script | Output |
|---|---|---|
| 1 | `01_inventory.py` | inventory of TUAR, TUEV, and PhysioMotion (`results/inventory.txt`) |
| 2 | `02_build_cache.py` | 20 TCP derivations at 250 Hz with channel labels (`cache/{tuar,tuev,pm}.h5`) |
| 3 | `03_energy_baselines.py` | training-free energy baselines (`results/energy_baselines.csv`) |
| 4 | `04_train_detector.py` | trained detectors and test predictions (`runs/<config>_fold<k>_run<r>/`) |
| 5 | `05_train_lightgbm.py` | LightGBM comparator (`runs_lgbm/`) |
| 5b | `38_shared_recordings.py` (optional), `39_apply_exclusions.py runs runs_lgbm` | shared and repeated recordings (`results/shared_recordings.csv`); test predictions without these recordings (the full predictions are kept as `test_<corpus>_all.npz`) |
| 6 | `06_pathology_aware_score.py` | pathology-aware score with `w` chosen on validation data |
| 7 | `07_summary_fold1.py`, `08_summary_cv.py`, `09_patient_level_tests.py`, `10_w_rules.py`, `11_event_rejection.py`, `12_summary_architectures.py` | channel-level and event-level summaries and tests |
| 8 | `13_tradeoff_w.py`, `14_event_bootstrap.py`, `15_validation_threshold.py`, `16_joint_vs_energy.py`, `17_hierarchical_bootstrap.py`, `18_specificity.py`, `19_validation_recall.py` | trade-off over `w`, patient and hierarchical bootstrap, validation threshold, comparison with the energy baseline, specificity, validation recall |
| 9 | `20_vepiset_cache.py`, `21_vepiset_external.py` | external test on vEpiSet (`cache/vepi.h5`, `results/vepiset_*`) |
| 10 | `22_partial_label_ablation.py`, `23_overlap_counts.py`, `24_overlap_sensitivity_tuar.py`, `25_per_class_ci.py`, `26_seed_variation.py` | ablation of the partial-label term, overlap rules, per-class intervals, variation between training runs |
| 11 | `27_peh2022_train.py`, `28_peh2022_tuev.py`, `29_peh2022_vepiset.py` | published detector of Peh et al. (2022), re-implemented and trained on TUAR (`runs_peh/`), and its comparison with the joint detectors on TUEV and vEpiSet (`results/peh_*`) |
| 12 | `30_inference_time.py` | inference time of the five deep learning networks (`results/inference_time.csv`) |
| 13 | `31_physiomotion_external.py` | external test on PhysioMotion (`results/physiomotion_external*`); run after step 11 to include the published detector |
| 14 | `32_label_dose_train.py`, `33_label_dose_analysis.py`, `34_label_dose_statistics.py` | label-dose experiment: joint CNN trained with the discharge labels of 0, 10, 25, or 50% of the TUEV training patients with discharges (`runs/dose*`, `results/label_dose_*`); run `39_apply_exclusions.py runs` after the training |
| 15 | `35_threshold_calibration.py` | threshold set on the labeled artifacts of 1 to 15 PhysioMotion subjects (`results/threshold_calibration*`) |
| 16 | `36_discharge_detector_train.py`, `37_downstream_detection.py` | separate discharge detector trained on TUEV and its sensitivity on vEpiSet after artifact rejection (`runs_discharge/`, `results/downstream_detection*`) |
| 17 | `40_result_details.py` | joint detectors with the plain score, sensitivity per artifact type of TUEV, equal weight per file cluster, focal against generalized discharges (`results/result_details.csv`); no training |
| 18 | `41_discussion_checks.py` | loss on PhysioMotion after each step of the method, rejection against amplitude on vEpiSet, plain and chosen score at equal volume, threshold on separate TUEV recordings (`results/discussion_checks.csv`); no training |
| 19 | `42_detector_pair_predictions.py D`, then `val` | outputs of the discharge detector on all test and validation units, and validation outputs of the TUAR-only networks on TUEV (`pair_cache/`); needs steps 4, 9, and 16; no training |
| 20 | `43_detector_pair.py`, `43_detector_pair.py --w 0.25`, `44_detector_pair_weights.py` | detector pair against joint training with the selected `w` and with a fixed `w` (`results/detector_pair*`, `results/discharge_loss_per_patient*`) |
| 21 | `45_event_linking.py` | sensitivity of the TUEV events to the linking limit, and the annotations behind the rule (`results/event_linking_*`) |
| 22 | `46_robustness_checks.py` | joint detectors against the energy baseline on vEpiSet, and `w` selected without validation patients that share a recording with the training data (`results/vepiset_joint_vs_energy.csv`, `results/w_without_shared_recordings.csv`) |

`common.py` holds the label harmonization and shared functions, and `partition.py` the partitions and the event rule.

### Events of TUEV

TUEV gives an onset per derivation but does not number the discharges. `partition.link_onsets` links the units of one
recording into one event when successive onsets lie at most 0.2 s apart, which gives 848 events in the test set.
`results/event_linking_limits.csv` holds the results for limits of 0 to 0.4 s.

Training on a GPU is not bit-reproducible, so that retrained networks give close but not identical values. The files in
`results/` come from the training runs reported in the manuscript.

### Training runs (step 4)

Each configuration is set by the training corpora (`--train`), the use of pathology (`--path neg` or `none`), the
architecture (`--arch cnn|main|eegnet|shallow|conformer`; `cnn` is the reference architecture of the manuscript and
`main`, the default, the CNN-transformer network), the fold, and the run. Run `r` uses the random seed 42 + 1000 r (run 1: 1042). `--partial mask` trains without the
partial-label term (untyped TUEV artifacts keep masked family targets).

```
# detector trained on TUAR only, and the joint detector, for each architecture and fold
python 04_train_detector.py --train tuar --path none --arch cnn --fold 1 --run 1
python 04_train_detector.py --train tuar,tuev --path neg --arch cnn --fold 1 --run 1

# training-corpus ablation of the CNN (folds 1 to 5, run 1, as in Table 4)
python 04_train_detector.py --train tuar --path neg --arch cnn --fold 1 --run 1
python 04_train_detector.py --train tuar,tuev --path none --arch cnn --fold 1 --run 1

# ablation of the partial-label term (folds 1 to 5, run 1)
python 04_train_detector.py --train tuar,tuev --path neg --partial mask --arch cnn --fold 1 --run 1

# further training runs of the reference CNN (folds 1 to 5, runs 2 and 3)
python 04_train_detector.py --train tuar,tuev --path neg --arch cnn --fold 1 --run 2
python 04_train_detector.py --train tuar --path none --arch cnn --fold 1 --run 2

# LightGBM comparator
python 05_train_lightgbm.py --train tuar --path none --fold 1
python 05_train_lightgbm.py --train tuar,tuev --path neg --fold 1
```

`--smoke` runs a short check of one configuration.

### Published comparator (step 11)

`27_peh2022_train.py` is a re-implementation of the channel-level CNN-transformer of W. Y. Peh, Y. Yao, and J. Dauwels
(EMBC 2022, doi:10.1109/EMBC48229.2022.9871916), not the original code of these authors. The header of the script lists the settings taken from the publication
and the choices that the publication does not state. The script needs the CNN runs of step 4 and
`results/architectures_per_fold.csv` of step 7.

```
python 27_peh2022_train.py --fold 1      # folds 1 to 5
python 28_peh2022_tuev.py                # after all five folds
python 29_peh2022_vepiset.py             # after all five folds and step 9
```

### Additional experiments (steps 14 to 16)

```
# label dose: doses 0, 0.1, 0.25, 0.5 for folds 1 to 5; dose 1.0 is the joint CNN of step 4
python 32_label_dose_train.py --train tuar,tuev --path neg --arch cnn --fold 1 --run 1 --dose 0.1
python 39_apply_exclusions.py runs             # after all dose models are trained
python 33_label_dose_analysis.py 1             # one call per fold, 1 to 5; needs steps 4 and 9
python 34_label_dose_statistics.py 1,2,3,4,5

python 35_threshold_calibration.py             # needs steps 4, 7, and 13

python 36_discharge_detector_train.py          # needs step 9
python 37_downstream_detection.py
python 40_result_details.py
python 41_discussion_checks.py
```

Artifact rejection lowered the sensitivity of the discharge detector with every artifact detector. The joint detectors
lost less than the TUAR-only detectors but more than random rejection of the same volume
(`results/downstream_detection.txt`). The event lists of step 14 (`label_dose_events_fold*.csv.gz`) and the scores of
step 16 are written when the scripts run and are not part of the repository.

### Detector pair (steps 19 and 20)

```
python 42_detector_pair_predictions.py D
python 42_detector_pair_predictions.py val
python 43_detector_pair.py                     # w chosen on validation data (rule fixed before the results)
python 43_detector_pair.py --w 0.25            # the same w in every fold (sensitivity analysis added afterwards)
python 44_detector_pair_weights.py             # both designs at w = 0, 0.25, 0.5, 1, 2
```

With `w` chosen on validation data, the pair rejected more TUEV events than the joint detector in four of five
architectures. With `w = 0.25` in every fold, the pair was equal or better on most measures.

## Result files and the manuscript

`results/` holds the aggregated results of the reported experiments. The numbers of the manuscript are taken from
these files.

| Manuscript item | Result file | Script |
|---|---|---|
| Table 2, Fig. 5 (channel level per architecture); Tables S1, S5 | `architectures_per_fold.csv`, `architectures_summary.txt` | `12_summary_architectures.py` |
| Table 3, Fig. 6 (event level, patient bootstrap) | `event_bootstrap.csv` | `14_event_bootstrap.py` |
| Supplementary Section S2 (official TUEV evaluation partition, before the removal of recordings) | `event_bootstrap_official_partition.csv` | `14_event_bootstrap.py` without step 5b |
| Table 3 (hierarchical bootstrap), Table S2 (other sensitivities) | `event_hierarchical_alpha.csv` | `17_hierarchical_bootstrap.py` |
| Table S2 (validation threshold), Table S3 (per discharge class) | `validation_threshold*.csv`, `event_per_class.csv` | `15_validation_threshold.py` |
| Table S3 (clusters and 95% CIs per discharge class) | `event_per_class_ci.csv` | `25_per_class_ci.py` |
| Table 4 (training-corpus ablation), choice of `w` | `pathology_aware_score_per_run.csv` | `06_pathology_aware_score.py` |
| Table 4 and Section 3.5 (partial-label ablation); Supplementary Section S2 | `partial_label_ablation*.csv` | `22_partial_label_ablation.py` |
| Table 5 (vEpiSet), Table S7, Section 3.7 and Supplementary Section S3 | `vepiset_external.csv`, `vepiset_per_fold.csv`, `vepiset_per_region.csv`, `vepiset_events.*` | `21_vepiset_external.py` |
| Fig. 7 and Section 3.4 (trade-off over `w`, fixed `w`) | `tradeoff_w.csv` | `13_tradeoff_w.py` |
| Section 3.6 (joint detectors against the energy baseline) | `joint_vs_energy_channel.csv`, `architectures_per_fold.csv` | `16_joint_vs_energy.py`, `12_summary_architectures.py` |
| Table S4 (specificity on clean EEG) | `specificity_per_fold.csv` | `18_specificity.py` |
| Section 2.4 and Supplementary Section S1 (shared and repeated recordings) | `shared_recordings.csv`, `splits/splits_5fold.csv` | `38_shared_recordings.py`, `partition.py` |
| Supplementary Section S1 (units affected by the overlap rules) | `overlap_rules.csv` | `23_overlap_counts.py` |
| Supplementary Section S2 (level of artifact sensitivity) | `validation_recall_f1.csv` | `19_validation_recall.py` |
| Supplementary Section S2 (variation between training runs) | `seed_variation*.csv` | `26_seed_variation.py` |
| Table 5 (PhysioMotion), Table S6, Section 3.7 and Supplementary Section S3 | `physiomotion_external*.csv` | `31_physiomotion_external.py` |
| Section 3.6, Table S8, Supplementary Section S4 (published detector on TUEV) | `peh_tuev.csv`, `peh_fold*_run1.csv` | `28_peh2022_tuev.py`, `27_peh2022_train.py` |
| Section 3.7, Table S9, Supplementary Section S4 (published detector on vEpiSet) | `peh_vepiset.csv` | `29_peh2022_vepiset.py` |
| Table S10, Sections 3.5 and 3.7 (label dose) | `label_dose_fold*.csv`, `label_dose_statistics.*` | `33_label_dose_analysis.py`, `34_label_dose_statistics.py` |
| Table S11, Section 3.7 (threshold calibration) | `threshold_calibration*.csv` | `35_threshold_calibration.py` |
| Table S12, Section 3.7 (downstream detection) | `downstream_detection*` | `37_downstream_detection.py` |
| Table S13, Sections 3.3, 3.4, and 3.7, Supplementary Section S6 (score contribution and further analyses) | `result_details.csv` | `40_result_details.py` |
| Discussion, Supplementary Section S6 (amplitude, PhysioMotion, equal volume, threshold on TUEV) | `discussion_checks.csv` | `41_discussion_checks.py` |
| Table 6, Table S14, Section 3.8 (detector pair) | `detector_pair.csv`, `detector_pair_per_fold.csv`, `detector_pair_w0.25.csv`, `detector_pair_per_fold_w0.25.csv` | `43_detector_pair.py` |
| Table S15 (both designs at the same `w`) | `detector_pair_weights.csv` | `44_detector_pair_weights.py` |
| Section 3.7, Supplementary Section S6 (patients without a remaining discharge) | `discharge_loss_per_patient.csv` | `43_detector_pair.py` |
| Supplementary Section S1 (events of TUEV) | `event_linking_limits.csv`, `event_linking_annotations.csv` | `45_event_linking.py` |
| Supplementary Section S1 (`w` without shared recordings) | `w_without_shared_recordings.csv` | `46_robustness_checks.py` |
| Supplementary Section S6 (energy baseline on vEpiSet) | `vepiset_joint_vs_energy.csv` | `46_robustness_checks.py` |
| Supplementary Section S1 (inference time) | `inference_time.csv` | `30_inference_time.py` |

The remaining files (`summary_fold1.*`, `cv_per_fold.csv`, `cv_summary.txt`, `cv_test.csv`, `patient_level_tests*.*`, `cv_w_*.csv`,
`event_rejection.*`, `pathology_aware_score_summary.*`, `inventory.txt`) are intermediate summaries and checks of steps 1
to 7. `summary_fold1.*` is taken from the logs of the training scripts, and `energy_baselines.*` and `inventory.txt` cover the
complete corpora, so these files include the recordings that are left out of the reported test sets. `overlap_sensitivity_tuar.*` is a further check
of the overlap rule that the manuscript does not report. The parameter count of the CNN in `inference_time.csv` includes
2560 values of a derivation embedding that the CNN does not use.

## License

MIT License (see `LICENSE`).
