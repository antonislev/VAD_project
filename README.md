# Voice Activity Detection — k-NN vs MLP

Frame-level VAD system that segments audio into **speech (foreground)** and **non-speech (background)** regions. Compares **k-NN** and a **two-layer MLP** on real CHiME dinner-party recordings.

University coursework, Spring 2025–2026. Implemented in MATLAB R2026a.

## Pipeline

1. **Features** — 25 ms / 10 ms framing → 13 MFCCs + log-energy + ZCR + spectral centroid + rolloff (17-D vector)
2. **Training** — LibriVox speech + MUSAN noise (~342k frames, balanced); optional data augmentation by mixing speech with noise at random SNR (0–20 dB)
3. **Classifiers** — k-NN (k=3) and MLP [64, 32] with ReLU
4. **Post-processing** — median filter (110 ms) + minimum-duration constraint
5. **Evaluation** — frame-level metrics against CHiME JSON ground truth, optimised for macro-F1

## Results (CHiME `S01_U04.CH4`, 2h 39min)

| Model | macro-F1 | F1_fg | F1_bg | Inference |
|---|---|---|---|---|
| **k-NN (augmented)** | **0.596** | 0.78 | 0.41 | ~6 min |
| MLP [64, 32] | 0.567 | 0.76 | 0.38 | <1 s |

## Repository layout

```
src/                              MATLAB source files
  extractFeatures.m               hand-rolled MFCC + spectral features
  buildTrainingSet.m              training set assembly
  buildAugmentedTrainingSet.m     with SNR-mixed augmentation
  trainClassifiers.m              k-NN + MLP training + validation
  applyToTest.m                   inference on the test file
  postProcess.m                   median filter + min-duration smoothing
  evaluateAndExport.m             JSON ground truth + CSV output
  tuneAndEvaluate.m               threshold + post-processing sweep
  runStep*.m                      top-level driver scripts
results/
  segments_knn_FINAL.csv
  segments_mlp_FINAL.csv
```

## How to run

```matlab
% From the src/ folder, in order:
runStep3        % build training set
runStep4        % train k-NN + MLP
runStep5        % apply to test file
runStep6        % post-process
runStep7        % evaluate vs ground truth + write CSVs
runStep7b       % tune threshold + post-processing
```

Edit the data paths at the top of each `runStep*.m` to point to your local copies of the training (LibriVox/MUSAN) and test (CHiME) audio.

## Requirements

- MATLAB R2024a or later
- Signal Processing Toolbox
- Statistics and Machine Learning Toolbox (for `fitcknn`, `fitcnet`)

## Output format

CSV file with one row per segment:

```
Audiofile,start,end,class
S01_U04.CH4,0.000,2.200,background
S01_U04.CH4,2.200,4.000,foreground
```

## Datasets

- **Train speech** — LibriVox + US-gov speech (openslr.org)
- **Train noise** — MUSAN (free-sound + sound-bible subsets)
- **Test** — CHiME-5/6, session S01, microphone U04 channel 4

Datasets are not redistributed in this repo.