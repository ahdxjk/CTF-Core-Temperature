# Omius results and Table 5 correction

## What changed

Two entries in the Omius column of Table 5 were assigned to the wrong model rows. The dagger note suggesting that these runs were missing is also incorrect. The [original aggregate file](https://github.com/ahdxjk/CTF-Core-Temperature/blob/bafc9e498302e4e1e42a936ae17a5d3b39ea2a9b/experiments/omius_sparse_tcn/reference_summary.csv) already contained the verified values. This update restores that file unchanged.

| Model | Table 5 MAE (°C) | Verified MAE (°C) | CSV key |
|---|---:|---:|---|
| Full-history GRU | 1.071 | 0.931 | GRUFull |
| Full-history TCN | 1.061 | 1.061 | TCN |
| Full-history TCN with five-minute thinning | 0.931 | 1.071 | TCN_Sparse5 |

On Omius, the sparse-trained TCN had a slightly higher MAE than the standard TCN. MSCA-Net remained the lowest-MAE method listed for this cohort (0.849 °C). The correction leaves the other two cohort columns unchanged.

## Evaluation

Each model uses forehead skin temperature and heart rate. Ten participants each contributed one active headband trial (OH) and one sham trial (SH). Each trial had eight matched endpoints at minutes 0, 10, 20, 30, 40, 50, 60 and 70. The five-minute thinning policy applies to source training. It does not define the Omius evaluation interval.

Predictions were averaged across two seeds and five source folds before scoring. For each participant, errors were computed as predicted minus measured rectal temperature. MAE, RMSE and bias were calculated within each participant and then averaged across the ten participants. The combined RMSE uses all 16 errors per participant before averaging across participants.

## Verification

Run this command from the repository root with Python 3.12 and the standard library.

```bash
python experiments/omius_sparse_tcn/verify_omius.py
```

This checks the [nine aggregate rows](reference_summary.csv), model and condition keys, sample counts and the frozen values. It does not run inference or establish model identity.

With authorized local access to the archived predictions, the following command also recomputes all 27 metrics from the individual predictions.

```bash
python experiments/omius_sparse_tcn/verify_omius.py /path/to/predictions_omius.csv
```

The separate local checkpoint audit loaded all 30 saved model states and reran inference on inputs reconstructed from the workbook. The maximum absolute difference from the archived predictions for any individual run was below 0.000005 °C. The audit did not retrain the models. Individual records and weights are not included in this update.
