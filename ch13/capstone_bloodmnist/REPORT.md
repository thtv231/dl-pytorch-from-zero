# BloodMNIST capstone: a 3-rung ladder, 3 seeds, every gain with its interval

Data: BloodMNIST (medmnist 3.0.2), 28x28 RGB, licence CC BY 4.0, source https://zenodo.org/records/10519652.
Official split: 11,959 train, 1,712 validation, 3,421 test, 8 classes.
Majority-class baseline (always "neutrophil"): 19.47 % on test.
Normalisation statistics come from the train images only. Identical images across parts: {'train/val': 3, 'train/test': 5, 'val/test': 1}.
The test set is evaluated once per run, at the end; no setting was chosen on it.

## Ladder (test accuracy, 3 seeds, 95 % interval)

- **logistic**: 76.11 % ± 0.22 (95 % CI [75.89, 76.33], n=3); 8 epochs, 0.52 s per epoch, 18,824 parameters.
- **mlp**: 85.70 % ± 0.66 (95 % CI [85.04, 86.36], n=3); 8 epochs, 3.30 s per epoch, 1,338,120 parameters.
- **cnn**: 93.21 % ± 1.07 (95 % CI [92.14, 94.28], n=3); 4 epochs, 27.43 s per epoch, 72,824 parameters.

Paired differences, seed by seed (same seed, same data order):

- mlp - logistic: +9.59 points (95 % CI [+8.99, +10.18], n=3): REAL gain.
- cnn - mlp: +7.51 points (95 % CI [+6.08, +8.94], n=3): REAL gain.

## Ablation on the best rung (SmallCNN)

Change: augmentation: random flip + rotation by k*90 degrees. Everything else equal; seeds 0, 1, 2.

- without: 93.21 % ± 1.07 (95 % CI [92.14, 94.28], n=3)
- with: 92.80 % ± 0.40 (95 % CI [92.40, 93.20], n=3)
- paired difference: -0.41 points (95 % CI [-1.46, +0.65], n=3): not distinguishable from 0.

Verdict: We cannot tell: the paired interval contains 0, so with 3 seeds the effect is not distinguishable from 0.

## Time budget (the CPU, torch 2.15.0+cpu, python 3.12.10)

Seconds per epoch: logistic 0.52, mlp 3.30, cnn 27.43.
Training the ladder with 3 seeds took 7.0 min; 5 seeds would take 11.7 min.

## Limits

- Only 3 seeds (the rubric wants 5): t = 4.303 instead of 2.776, so the intervals are wide.
- Test noise floor: at 90 % accuracy on 3,421 test images, one accuracy has a half-width of about 1.0 point.
- Rungs have different budgets (logistic 8 epochs, mlp 8 epochs, cnn 4 epochs); we compare only the steps of the ladder.
- Rungs 4 to 6 (ResNetMini and beyond) were not run in this notebook.
- Optimiser adamw, lr 0.001, batch 128, not tuned.

## Reproduce

`pip install medmnist==3.0.2`, torch 2.15.0+cpu, torchwheel from this repo; run `ch13.ipynb`
top to bottom (this run: the CPU). Seeds [0, 1, 2]. Files: `results.json` (every per-seed number), `table.md`.

## Self-score against the rubric

| item | max | ours | why |
|---|---|---|---|
| Data card | 10 | 10 | source, licence, size, classes, 4 samples, majority baseline |
| Leak-free split | 15 | 13 | official split, train-only statistics, test once; a few identical images across parts are reported, not removed |
| Baseline ladder | 15 | 11 | 3 of 6 rungs, same data, budget per rung stated |
| CIs and paired differences | 20 | 12 | intervals and paired steps, but 3 seeds, not 5 |
| Ablation table | 10 | 7 | one change, paired, verdict in words; one row, not a table |
| Time budget | 10 | 6 | seconds per epoch and total minutes; no breakdown of where the time goes |
| Reproducibility | 10 | 6 | seeds and versions printed; no saved checkpoint |
| Report clarity | 10 | 8 | every claim has its interval, generated from results.json |
| **total** | 100 | **73** | |
