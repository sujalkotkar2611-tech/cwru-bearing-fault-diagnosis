# Bearing Fault Diagnosis on CWRU: What Random Splits Hide

**Status:** learning project. Built with AI assistance; all experiments were run on my own machine.
I am still working through the theory, so the "What I found" section is deliberately limited to what the numbers show.

## Summary

- I classified bearing condition (Normal / Inner Race / Ball / Outer Race) from motor vibration signals in the
  CWRU benchmark (12 kHz drive-end sensor, 40 recordings, 4,643 windows of 2,048 samples).
- A **random window split gives 100% accuracy** for three of the four feature sets. That only shows the model
  memorized recordings.
- When the model must handle a **fault size it has never seen**, average accuracy falls to **38% to 55%**
  (random guessing is 25%) and it differs a lot from fold to fold.
- Features built from bearing physics (envelope-spectrum peaks at the defect frequencies) made the model work on
  unseen 0.007" faults (99.7% accuracy, against 60.8% for generic statistics). They did not fix the other two sizes.

## Data and set-up

- Source: Case Western Reserve University Bearing Data Center. Files used: Normal (97 to 100) and the 12 kHz drive-end
  faults: Inner Race, Ball and Outer Race at 0.007", 0.014" and 0.021", with 4 motor loads each.
- Each recording is cut into windows of 2,048 samples (about 0.17 s) with 50% overlap. Normal files (recorded at
  48 kHz) are reduced to 12 kHz.
- Not used: the 48 kHz fault files and the 0.028" files (a different bearing).
- Label check (`check_labels.py`): each recording is compared with the physics of its claimed fault. Inner Race (12/12)
  and Outer Race 0.007" and 0.021" (8/8) agree. **Outer Race 0.014" (files 197 to 200) shows no defect peaks in any
  frequency band tried** (`check_band.py`), which matches the published finding that most of these records cannot be
  diagnosed (Smith and Randall, 2015).

## Features (4 sets)

| Set | Columns | Idea |
|---|---|---|
| basic | 16 | wave-shape statistics (RMS, kurtosis, crest factor...) and energy share in 8 frequency bands |
| physics | 22 | basic + envelope-spectrum peaks at BPFO, BPFI and BSF (and their second harmonics) |
| scale-free | 19 | physics without RMS, peak and peak-to-peak (to remove "how big" information) |
| defect-only | 6 | only the envelope-peak columns |

## Validation

1. **Random windows (25% held out):** windows from the same recording appear in both train and test. Misleading.
2. **Cross-load:** train on three motor loads, test on the fourth (4 folds).
3. **Leave-one-severity-out:** train on two fault sizes, test on the third (3 folds).

## Results (Random Forest, accuracy)

| Test | basic | physics | scale-free | defect-only |
|---|---|---|---|---|
| 1. Random windows | 100.0% | 100.0% | 100.0% | 87.5% |
| 2. Cross-load | 99.3 ± 1.2% | 99.8 ± 0.3% | 99.6 ± 0.7% | 82.1 ± 7.7% |
| 3. Leave-one-severity-out | 38.0 ± 17.9% | 54.8 ± 32.1% | 41.0 ± 17.5% | 52.1 ± 15.5% |

Test 3, accuracy for each held-out fault size (basic, physics and scale-free sets):

| Held out | basic | physics | scale-free |
|---|---|---|---|
| 0.007" | 60.8% | 99.7% | 64.1% |
| 0.014" | 36.2% | 38.1% | 37.2% |
| 0.021" | 17.1% | 26.5% | 21.7% |

Recall per class with the physics set: at 0.007" Normal 100%, Inner 99%, Ball 100%, Outer 100%. At 0.014": Normal 100%,
Inner 0%, Ball 99%, Outer 0%. At 0.021": Normal 100%, Inner 0%, Ball 61%, Outer 0%.
With the basic set at 0.007", Outer Race recall is 0%.

![Accuracy by test type](images/chart_protocol_comparison.png)

Bars for test 3 are averages over three folds. For the physics set the folds range from 26.5% to 99.7%.

![Envelope spectra per class with defect frequencies](images/envelope_examples.png)

![Confusion matrix, unseen fault size](images/confusion_cross_severity.png)

## What I found

1. **Random splits are meaningless on this dataset.** 100% on random windows, while unseen fault sizes give
   38% to 55% on average.
2. **Cross-load is a weak test.** Motor load changes shaft speed by only about 4% in CWRU, so 99% there does not show
   robustness.
3. **Physics features matter.** On unseen 0.007" faults, Outer Race recall rose from 0% (basic features) to 100%
   (physics features).
4. **The defect-only set memorizes less.** Its score on random windows (87.5%) is close to its cross-load score
   (82.1%), while the other sets score 99% to 100% on both. Its average on unseen fault sizes (52.1%) is similar to the
   physics set (54.8%), with a smaller spread between folds.
5. **The model only works reliably on unseen 0.007" faults.** At 0.014" and 0.021", Inner and Outer Race recall is about
   0% for the basic, physics and scale-free sets. This fits the published finding that records of the larger sizes are
   hard to diagnose.
6. **Ball acts as a "don't know" class.** At 0.014", Ball recall is 92% to 99% while Inner and Outer are near 0%: the
   model labels unseen faults as Ball. High Ball recall is therefore not evidence of skill.

## Limits

- One laboratory rig and one bearing type. No claim about real factories.
- Each CWRU fault size is a separately installed bearing, so "unseen fault size" also means "unseen installation".
- Only 4 Normal recordings. Each held-out Normal test set is a single recording.
- **I tried four feature sets and looked at the held-out results while choosing what to try next.** The defect-only set
  was added after seeing test-fold results. Treat the numbers as exploration, not as a final unbiased estimate. All four
  sets are reported, including the failures.
- Results vary a lot between folds (see the ± values). Three folds are not enough for strong claims.

## Repository contents

| File | Purpose |
|---|---|
| `step1_build_dataset.py` | reads the .mat files, cuts windows, writes `recordings_table.csv` |
| `check_labels.py`, `check_band.py` | check the file labels against bearing physics |
| `step2_run_experiments.py` | features, the three validation tests, charts, results table |
| `cwru_utils.py` | shared functions (windowing, FFT, envelope, features) |
| `app.py` | Streamlit demo: upload a .mat file, see waveform, spectra and predicted class |
| `results/results_table.csv` | results of the run described above |
| `images/` | charts produced by step 2 |
| `PROBLEM_STATEMENT.md` | problem definition and known dataset issues |

## Reproduce

1. Download the CWRU files from the Case Western Reserve University Bearing Data Center and put them in a folder named `data`.
2. Run:

```
pip install -r requirements.txt
python step1_build_dataset.py --data_dir data
python check_labels.py
python step2_run_experiments.py
streamlit run app.py
```

## Reference

Smith, W. A. and Randall, R. B. (2015). Rolling element bearing diagnostics using the Case Western Reserve
University data: A benchmark study. *Mechanical Systems and Signal Processing*, 64-65, 100-131.
