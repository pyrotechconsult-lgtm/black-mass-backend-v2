# Worked case: one predictive-control decision

Synthetic, uncalibrated. Reproduce with `python scripts/worked_example.py`. Prices are illustrative, INR.

**Time 0.67 h.** Estimator before the solve: slag 1487.7 °C (± 4.9), heat-loss factor 1.094, feed-carbon factor 1.026. True plant slag 1492.7 °C, not known to the controller.

Settings before: 1125 kW, O2 117.4 Nm3/h, flux 94 kg/h, feed 1000 kg/h dry.

## Candidate set

43 sequences x 3 uncertainty cases, six blocks of 10 min. Best eight shown; 7 listed as excluded.

| Rank | Power now, kW | Power later, kW | O2, Nm3/h | Flux, kg/h | End T, °C | Objective |
|---|---|---|---|---|---|---|
| 1 | 1,150 | 1,050 | 117.4 | 77.0 | 1,498.0 | -42.863 |
| 2 | 1,150 | 1,050 | 131.5 | 77.0 | 1,499.6 | -42.772 |
| 3 | 1,150 | 1,050 | 117.4 | 93.5 | 1,495.0 | -42.628 |
| 4 | 1,150 | 1,050 | 131.5 | 93.5 | 1,496.6 | -42.603 |
| 5 | 1,100 | 1,100 | 117.4 | 93.5 | 1,507.1 | -42.591 |
| 6 | 1,062 | 1,062 | 117.4 | 93.5 | 1,496.3 | -42.544 |
| 7 | 1,150 | 1,050 | 103.3 | 77.0 | 1,495.7 | -42.540 |
| 8 | 1,188 | 1,088 | 117.4 | 93.5 | 1,505.8 | -42.533 |

Excluded moves and the limit that removed them:

| Power now, kW | Power later, kW | Limit | Margin |
|---|---|---|---|
| 1,000 | 900 | alloy superheat | -2.5 |
| 1,125 | 875 | alloy superheat | -3.5 |
| 1,100 | 850 | alloy superheat | -10.1 |
| 1,062 | 812 | alloy superheat | -20.2 |
| 1,188 | 1,438 | T_max | -7.4 |

## Objective contributions, next hour

| Term | Hold | Chosen |
|---|---|---|
| Energy, kWh | 1,125.00 | 1,075.00 |
| Interval cost, INR | 245,898.10 | 245,360.87 |
| Interval value, INR | 511,475.04 | 511,352.75 |
| Tracking | 0.53 | 0.37 |
| Movement | 0.00 | 0.07 |
| Terminal | 1.25 | 0.67 |
| Energy weight | 0.09 | 0.09 |
| Soft slack | 0.00 | 0.00 |
| **Objective J** | -41.618 | -42.863 |

First action: **1150 kW, O2 117.4 Nm3/h, flux 77.0 kg/h**. Later moves are forecasts and are re-solved at the next cycle.

## Predicted and realised, 10 min later

| Quantity | Predicted | Next estimate | Realised in the plant |
|---|---|---|---|
| Slag temperature, °C | 1,500.4 | 1,500.8 | 1,504.5 |

## Campaign ledger after 3 h, kg

| Element | In | Alloy taps | Slag taps | Gas and dust | Stock change | Residual |
|---|---|---|---|---|---|---|
| Ni | 678.00 | 0.00 | 4.44 | 6.08 | 667.49 | -2e-13 |
| Co | 228.00 | 0.00 | 2.07 | 2.04 | 223.89 | -6e-13 |
| Cu | 84.00 | 0.00 | 0.47 | 0.75 | 82.78 | -7e-13 |
| Mn | 216.00 | 0.00 | 134.25 | 1.94 | 79.82 | -7e-13 |
| Li | 141.00 | 0.00 | 80.89 | 7.03 | 53.08 | 1e-13 |
| Fe | 27.00 | 0.00 | 1.54 | 0.24 | 25.22 | -6e-14 |
| C | 712.43 | 0.00 | 0.00 | 658.60 | 53.82 | -5e-13 |
| P | 10.50 | 0.00 | 1.19 | 0.12 | 9.19 | -5e-14 |
| F | 48.00 | 0.00 | 22.90 | 8.17 | 16.92 | 3e-13 |

Energy 3,396 kWh, 1,121 kWh/t dry over 3.03 t. The alloy pool had not reached its 4 h tap, so all alloy is stock change and none is claimed as tapped.

## Failed case: no proposal

Same furnace after 1 h with the target set to 1,300 °C, which puts the ceiling at 1410 °C, below what the bath can reach in time.

Status **INFEASIBLE**, first move **None**, reasons: EMPTY_FEASIBLE_SET, binding: T_max. 43 candidates were tried and none met every hard limit in all uncertainty cases. The controller returns null and reuses nothing.
