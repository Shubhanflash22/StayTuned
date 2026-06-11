# StayTuned — Audio Attention Model: Results

_Auto-generated results summary. Paste into the project report and edit as needed._

## Dataset

- Total chunks: **331**
- Features per chunk: **75**
- Participants: **6**
- Label balance: distracted: 234, attentive: 97
- Chunks per participant: SHU: 214, SHL: 47, RUT: 35, AAR: 25, MIT: 5, SHA: 5

## Model Performance

Evaluation uses **GroupKFold cross-validation grouped by participant** — every participant is held out as the test set once. This prevents the model from memorising voices and gives an averaged, reliable score.

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|----|
| LogisticRegression | 0.895 | 0.702 | 0.721 | 0.699 |
| RandomForest | 0.912 | 0.735 | 0.735 | 0.726 |

**Best model: RandomForest**

_Recall is the priority metric: missing a distracted student (false negative) is a more serious failure than a false alarm._

## Temporal Smoothing

Per-chunk predictions were smoothed over consecutive chunks (majority vote), reflecting the temporal-hysteresis idea in the proposal.

| Metric | Raw | Smoothed |
|--------|-----|----------|
| Accuracy | 1.000 | 1.000 |
| Precision | 1.000 | 1.000 |
| Recall | 1.000 | 1.000 |
| F1 | 1.000 | 1.000 |

## Figures

- `confusion_matrix.png` — confusion matrix of the best model
- `feature_importance.png` — most informative audio features
- `results_summary.png` — combined results figure
- `smoothing_comparison.png` — raw vs smoothed predictions

## Limitations (state these honestly in the report)

- Small participant pool — results are a proof-of-concept, not a generalisation claim.
- Audio-only — visual modality (gaze, head pose) is future work.
- Binary classification — the recorded states were collapsed to attentive vs distracted.
- Audio alone cannot perfectly separate a brief on-topic exchange from genuine disengagement; mitigated with temporal smoothing and a brief-interruption recording category.
