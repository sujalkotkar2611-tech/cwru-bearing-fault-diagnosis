# CWRU Bearing Project: Problem Statement

## 1. The real-world problem (in simple words)

Every electric motor has bearings. A bearing is a ring with small steel balls that lets the
shaft spin smoothly. Bearings wear out. If a damaged bearing is not found in time, the motor
can fail suddenly. In a factory, a wind turbine, an EV or a train, that means stopped
production, repair cost, and sometimes danger.

A damaged bearing makes the motor **shake in a special pattern**. A small sensor
(accelerometer) records this shaking. The goal of **predictive maintenance** is to look at
this signal and say early: *"This bearing is damaged, and the damage is on the outer ring / inner ring / ball."*

## 2. The task

Given a short piece of vibration signal, predict one of 4 classes:

| Class | Meaning |
|---|---|
| Normal | healthy bearing |
| Inner Race | damage on the inner ring |
| Ball | damage on a rolling ball |
| Outer Race | damage on the outer ring |

**Data:** the Case Western Reserve University (CWRU) bearing dataset. Each `.mat` file is one
test run of a motor with a known fault, fault size (0.007, 0.014 or 0.021 inch) and motor load
(0 to 3 HP). We use the drive-end sensor at 12,000 samples per second.

## 3. The problem with most CWRU projects (and why yours will be different)

Most projects do this:
1. Cut every recording into thousands of small windows.
2. Split the windows **randomly** into train and test.
3. Train a CNN and report "99.8% accuracy".

Windows from the same recording look almost the same. A random split puts neighbours of
each test window into the training set, so the model **memorizes the recording instead of
learning the fault**. The 99% looks great and proves very little. Anyone who knows this
dataset will see it immediately.

## 4. What we do instead

**Question we really want to answer:** *Does the model still work on a motor condition it has never seen?*

We test it three ways:

| Test | What it means |
|---|---|
| 1. Random windows | The usual easy test. We show it only to prove how misleading it is. |
| 2. Cross-load | Train on 3 loads (for example 0, 1, 2 HP), test on the 4th (3 HP). Repeat 4 times. |
| 3. Leave-one-severity-out | Train on two fault sizes, test on the third (3 folds). Each fold is reported separately. |

**Two feature sets:**
- **Basic:** simple wave-shape numbers (RMS, peak, kurtosis, crest factor...) and energy in frequency bands.
- **Physics:** Basic + the **envelope spectrum** peaks at the bearing's defect frequencies
  (BPFO for outer race, BPFI for inner race, BSF for ball). These frequencies are calculated
  from the motor speed (RPM) and the bearing geometry. This is where your EE background helps you.

**Optional deep-learning model:** a small 1D-CNN on the raw signal, tested the same three ways.
A deep model is not automatically better. If it does worse than the simple model on unseen
conditions, that is a valid finding. Report it.

## 4b. Known problems of this dataset (read before you trust any number)

From the benchmark study by Smith and Randall (2015, *Mechanical Systems and Signal Processing*), which
analysed every CWRU record with standard bearing-diagnosis methods:

- **Motor "load" is almost meaningless.** There is no gearbox turning torque into bearing load. Load only
  changes the shaft speed by about 4%. So the cross-load test is a *weak* test. A 99% there does not
  prove the model is robust.
- **Each fault size is a different physical bearing installation.** The bearing was taken out and a new one
  installed for each fault size. The authors found that how easy a record is to diagnose depends more on the
  *assembly* (probably mechanical looseness) than on the fault size. So the leave-one-severity-out test
  changes the fault size *and* the assembly at the same time.
- **Some records cannot be diagnosed even by experts.** For example, most outer-race 0.014" records
  (files 197 to 200) were not diagnosable by any of their methods, and ball faults are the hardest class.
  Our own label check agrees: files 197 to 200 look almost like healthy data.
- **Many reported "99%" results are measuring the memorizing of recordings, not the finding of faults.**

This does not make the project useless. It makes the *honest evaluation* the main result.

## 5. Deliverables

1. `recordings_table.csv` showing every file, its label, size and load (checked against the RPM).
2. `results_table.csv`: protocol x model accuracy and macro-F1. **This table is the project.**
3. `envelope_examples.png`: envelope spectrum per class with the theoretical BPFO/BPFI/BSF lines.
4. `confusion_cross_load.png`: which classes get confused when the load is unseen.
5. A Streamlit app: upload a `.mat` file, see the wave, FFT, envelope and the predicted fault.
6. A README with your results, limits, and what you learned.

## 6. Success criteria (decide before you run)

- You report all three tests, including the ones where the model does badly.
- You explain, in your own words, why test 1 is higher than tests 2 and 3.
- You can point to the plot where the envelope peak sits on the defect frequency line.
- You state limits clearly (below).

## 7. Limits you must write in your README

- This is **one test rig in a lab**. Real machines have different noise, speeds, and bearings.
- The model is only tested on this bearing type (SKF 6205 drive end).
- Faults here are made artificially (small holes cut by a machine), which is cleaner than real wear.
- Each fault size is a separate bearing installation, so "unseen fault size" also means "unseen assembly".
- No claim about real factories. Say "on the CWRU benchmark", never "in industry".

## 8. Questions you must be able to answer in an interview

1. Why is a random window split misleading?
2. What is the envelope spectrum and why does it help for bearings?
3. How are BPFO, BPFI and BSF calculated, and why do they depend on RPM?
4. Which class is the hardest to detect, and why? (Look at your confusion matrix.)
5. What happened when the model saw an unseen load or an unseen fault size?
6. Did the CNN beat the simple model? If not, what does that tell you?

## 9. Resume bullets (fill in AFTER you run it, with your real numbers)

- Built a bearing fault classifier on the CWRU benchmark (**N** recordings, **N** windows, 4 classes)
  validated with cross-load and leave-one-severity-out splits instead of random windows; accuracy
  **A1%** (random split) vs **A2%** (unseen load) vs **A3%** (unseen fault size), showing how
  random splits overstate performance. Found that some records (for example OR 0.014", files 197-200)
  look like healthy data in envelope analysis, consistent with published benchmark findings.
- Engineered envelope-spectrum features at BPFO/BPFI/BSF defect frequencies from shaft speed;
  improved unseen-load accuracy from **B1%** to **B2%** over basic time/FFT features.
- (If you run it) Compared against a 1D-CNN (PyTorch): **C%** on unseen load.
- Deployed a Streamlit app that shows the waveform, FFT and envelope spectrum and predicts the fault.

Do not copy these numbers. Use only what your own run prints.
