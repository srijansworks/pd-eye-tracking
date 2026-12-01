# Wrist models (research prototype)

`wrist_single.pkl` (one band, either wrist) and `wrist_both.pkl` (a band on each wrist), written by
`python -m pdml.wrist_model train --data ../data/pads`. Used by `pdml.wrist_model predict` and `pdml.visit`.

- **Task:** Parkinson's vs healthy controls, from wrist accelerometer + gyroscope features per PADS task group.
- **Training data:** PADS, the Parkinson's Disease Smartwatch dataset (Varghese et al., npj Parkinson's Disease 2024;
  doi 10.13026/m0w9-zx22), 355 people (276 PD, 79 healthy), Apple Watch Series 4 on both wrists, one clinic.
- **Models:** `single` = gradient boosting on 110 one-wrist features (one wrist picked at random per person);
  `both` = regularised logistic regression on 310 two-wrist features (mean, tremor side, left/right asymmetry).
- **Cross-validated AUC on PADS** (repeated 5-fold, `ml/results/pads_wrist*.json`): single 0.85 [0.81-0.89],
  both 0.88 [0.84-0.92]. These are PADS numbers, NOT accuracy on our M5StickS3 band.
- **On band-like data** (`pdml.device_study`, real PADS patients made to look like M5StickS3 data): AUC 0.81-0.88, but
  about 1 in 10 people's score crosses 0.5 versus their clean data. Treat the probability as uncertain, not as a cut-off.
- **Our band:** recordings must follow `pdml.wrist_protocol` (the PADS tasks). A different sensor, strap and noise
  level mean the output probability is not calibrated for our device until we collect our own data.
- **Out-of-range guard:** features more than 5 SD from the PADS training mean are clipped and listed
  (`out_of_range_features`). If more than 5% are out of range, `usable` is false. The probability is then left
  out of the combined score, because the recording is unlike anyone in PADS (9.6% of PADS people have any
  feature past 5 SD; the median is 3 of 310). Only the `both` (logistic) model; trees can't extrapolate.
- **Licence:** derived from PADS, so CC BY-NC-SA 4.0: non-commercial, share-alike, credit the paper and DOI.
  A product would need a model trained on our own consented data.
- **Pickle files:** load only these files, which we wrote ourselves. They were saved with scikit-learn 1.9.1; after
  upgrading scikit-learn, retrain with the command above.
- **Not a medical device.** Says how much a wrist recording resembles PADS Parkinson's participants; not a diagnosis.
