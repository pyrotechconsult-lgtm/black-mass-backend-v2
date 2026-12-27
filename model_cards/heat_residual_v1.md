# Model card: heat_residual_v1

| | |
|---|---|
| Trained with | Physics revision `bms-fp-2.0.0` |
| Purpose | Predict furnace heat loss that the physics model misses, in kW |
| Method | Ridge regression, six inputs, λ = 10 |
| Data | **Synthetic only**: 20 virtual-plant campaigns plus 3 held-out NCA campaigns |
| Split | Whole campaigns in order: 13 train, 3 calibration, 4 test |
| Inputs | Bath temperature, power density, charge cover, R index, ln viscosity, gas flux |
| Bound | ±15% of active power, times a trust factor from 0 to 1 |
| Families | NMC, NCA, LCO |
| Expires | 2027-12-27 |
| Approval | **Not approved for plant use** |
| Rollback | `hybrid=false` gives physics only |

## Error of a 10 min bath-temperature forecast, °C

| Set | Persistence MAE | Physics MAE | Hybrid MAE | Hybrid P95 | 90% interval coverage |
|---|---|---|---|---|---|
| Train | 5.34 | 5.11 | 1.26 | 2.78 | 87% |
| Calibration | 5.14 | 6.37 | 0.86 | 2.55 | 90% |
| Test | 4.61 | 5.05 | 1.67 | 4.04 | 74% |
| Held-out NCA | 5.01 | 5.16 | 2.25 | 5.50 | 66% |

A gradient-boosted model scored 2.07 °C on the test set, so the simpler model was kept.

## Known weaknesses

- The virtual plant contains the very discrepancy the model learns. The gain shows that the wiring works. It says nothing about plant accuracy.
- The 90% intervals are too narrow outside the calibration set: 74% on test and 66% on NCA. Do not read them as 90% intervals.
- The hidden loss is a smooth function of the inputs. Real loss will not be.

The JSON file is the artifact. It is loaded only if its SHA-256 matches. Out-of-domain, expired, unsupported and missing-feature cases set the correction to zero and return the reason.
