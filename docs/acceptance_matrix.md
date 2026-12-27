# Acceptance matrix

Release 2.0.0, model `bms-fp-2.0.0`. "Tested" means executed in this release with the stated evidence. "Awaiting site data" cannot be closed by software work.

| ID | Requirement | Implemented | Tested | Awaiting site data | Deferred |
|---|---|---|---|---|---|
| A01 | Assay basis, blending, invalid totals | Yes | Pass, automated | Real assays and their uncertainty | |
| A02 | Reaction balance, inert blank, carbon-limited extent | Yes, 61 reactions | Pass, A·ν below 1e-12 | | |
| A03 | Two-phase partition, 2/3 to metal | Yes | Pass | Measured partition data | Licensed thermochemical database |
| A04 | Lithium routes, 5.4 kg and 54% | Yes | Pass, zero revenue with routes off | Leach and purification yields | |
| A05 | Heel accounting, zero Ni residual | Yes | Pass | Calibrated heel measurement | |
| A06 | 0.1 kg/h, 100 kWh, 20 K, no double heat | Yes | Pass | | |
| A07 | Recycle, taps, duplicates, late assay, restart | Yes. Slag recycle is exercised in one validation case only | Pass. Restart agrees within 0.5 °C | Event history from a plant | Automatic recycle loop in campaigns |
| A08 | Closure and step halving | Yes | Pass. Mass 2e-14 and heat 2e-14 relative over 8 h. 30 s against 15 s steps agree within 6 °C | | |
| A09 | ML disabled, expired, out of domain, unsupported | Yes | Pass, each returns a reason | Plant campaigns to train on | |
| A10 | Predictive control sequence, tariff change, empty set | Yes | Pass, null proposal on empty set, validator rejects bad sequences | Approved limits, identified time constants | |
| A11 | Cooling anomaly, stale data, link loss, solver timeout | Yes | Pass, advice withheld and cleared | Site mode map and alarm list | |
| A12 | Cost audit, ₹9,600/t | Yes | Pass | Contracts and prices | Capital and fixed cost model |
| A13 | API, restart, browser, isolation, mobile, WebGL loss | Yes | Pass. API tests and 26 browser checks in Chrome | | Other browsers, load test |
| A14 | Clean install from the ZIP files | Yes | Pass on Linux. See the test evidence | | Windows run, CI run on GitHub, Render deployment |

## Beyond the fixture tests

| Item | Implemented | Tested | Awaiting site data | Deferred |
|---|---|---|---|---|
| Comparison with published trials | Yes, 18 cases, both revisions scored alike | Yes. One case is blind for revision 2, see validation results | A site campaign held back before tuning | |
| Literature evidence, gaps and references | Yes, 22 sources | Yes, every parameter points to a listed source | | Full-text check of the sources read as abstracts |
| Pretreatment inputs | Yes | Pass, balance per kg charged, applied once, costs charged | Yield and cost of the site route | Change of oxide state during lithium recovery |
| EU recovery targets | Yes | Pass on fixed examples | Losses in dismantling and shredding | India rule, needs the whole battery balance |
| Two-patent slag window and alloy split warning | Yes | Pass | Slow-cooled alloy samples | Two-alloy furnace model. Legal opinion |
| Estimator and reconciliation | Yes | Against the virtual plant | Real sensors, delays and drift | |
| Historian connection | Read-only seam, off by default | Disabled state only | Tag list and OT approval | Site reader |
| User accounts | API keys with viewer and operator roles | Yes | | OIDC, object-level rights, audit retention |
| Shadow mode and signed advisory release | No | No | Needed | Yes |

## Changes to a test, disclosed

No tolerance was changed for this release. All 68 tests of version 1 pass unchanged on version 2, and 11 were added. The nickel band for patent Example 5 had been widened from 3.0 to 3.5 wt% in version 1 and is still 3.5.

The held-out cases were left out of the fit, but their results were visible while the model was being built, so that comparison is not blind. Only case L1 is.
