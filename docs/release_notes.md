# Release notes 2.0.0

Release 1.0.0 stays valid as it was delivered. Version 2 is a separate pair of repositories, `black-mass-backend-v2` and `black-mass-frontend-v2`, so both can be kept and run side by side.

## Why there is a version 2

A literature study was done after 1.0.0 was finished. It brought new published trials that the first version had never seen. Those trials were run through version 1 first, as a blind test. The test showed where the model held and where it failed, and version 2 repairs what the data could support.

## What the blind test of version 1 showed

| Published trial | Version 1 result |
|---|---|
| 500 kg black mass heat, US 12,438,209 | Good on alloy mass (121 against 119 kg), Ni (71.0 against 69.1 wt%), Co (23.5 against 23.2) and Cu (3.45 against 3.3). Failed on Mn in alloy (0.08 against 3.4) and P in slag |
| Six trials with lime at 1,700 and 1,800 °C, EMC 2021 | Failed on lithium. Li to slag was 17.8% against 43.9% at 1,700 °C and 5.0% against 40.1% at 1,800 °C |
| Six MgO tests, US 12,438,209 | Curve held, mean error 1.6 wt% |

## What changed

| Area | Change |
|---|---|
| Lithium | Lime now raises lithium loss. Hot-spot, carbon-coverage and LiF terms refitted |
| Constants | Nineteen refitted on nine cases. Eight cases left out of the fit |
| Droplets | A small part of the alloy never settles from the slag |
| Phosphorus | Part of it now stays in slag as phosphate. Set by hand on one heat |
| Pretreatment | New inputs for early lithium recovery and graphite removal, with their costs |
| Compliance | Recovery is compared with the EU targets for 2027 and 2031 |
| Slag window | Two patents are checked, not one |
| Bath | Oxygen-potential ladder, and a warning when the alloy may split into two layers |
| Evidence | New view with published values, gaps, measurements to make first and 22 linked references |
| Studies | Three new scenarios (closed roof, early lithium recovery, half the graphite removed). Lithium loss is now part of the uncertainty study |

## Did it get better?

Mean absolute error with the same accounting for both versions.

| Quantity | Fitted, v1 to v2 | Held out, v1 to v2 |
|---|---|---|
| Li to slag at 1,600 °C, points | 6.8 to 2.2 | 11.6 to 4.3 |
| Li to slag at 1,700 to 1,800 °C, points | 21.4 to 8.8 | 25.5 to 2.5 |
| Major slag oxides, wt% | 3.3 to 2.4 | 5.9 to 4.9 |
| Ni, Co, Cu in alloy, wt% | 0.54 to 0.57 | 1.9 to 1.5 |
| Mn to slag, points | 13.0 to 12.9 | 21.2 to 21.2 |

## Blind test of version 2

A pilot trial published in 2026 (Lucas et al., 128.5 kg black mass in a 300 L gas-fired converter) was found after the constants were fixed. It was not used to change them.

- Lithium kept in slag: 88% predicted, 69% measured. **Version 2 is still too optimistic on lithium near 1,500 °C.**
- Mn to alloy: 0.3% predicted, 45% measured, with the bath held at an assumed 10⁻⁹ atm. At about 10⁻¹² to 10⁻¹³ atm the same constants give 3.0 to 4.5 wt% Mn in alloy against 5.2 measured. Mn cannot be predicted without the oxygen potential of the bath.
- Ni, Co and Cu in alloy: 42, 31 and 22 wt% against 34, 27 and 24. Most of the gap is the missing Mn and Fe.

## Not ready

It is **not** ready to advise a real furnace. That needs a calibrated site model, approved limits, a hazard review, shadow operation and signed release.

## Known weaknesses

- Lithium recovery is probably overstated. With 69% of the lithium in slag, saleable lithium falls from 66% to 50% and the illustrative margin by about ₹27,000/t.
- Mn to slag in the laboratory trials did not improve.
- Phosphorus rests on one heat.
- Some laboratory charges still give up to 28% too little slag.
- Predictive control wore more lining in the virtual plant than the baselines (8.6 kg against 4.0 and 5.5 kg).
- Intervals of the learned correction are too narrow.
- Jobs live in memory and are lost on restart.
- Default prices are illustrative and drive every rupee figure.

## Handover

| Topic | State |
|---|---|
| Last passing checkpoint | 79 backend tests, 5 frontend unit tests, 26 browser checks |
| Fitted constants | `KIN` in `twin/engine.py`, fitted by `python -m validation.identify` |
| After any change to physics | Bump `MODEL_REVISION`, then run `validation.run`, `learning.train` and `scripts/make_fixtures.py`, then the tests |
| First site task | Mass and energy audit over at least one campaign, with taps, assays, power, cooling duty and dust assays time-aligned |

## Compatibility

Frontend 2.0.x with backend 2.0.x on API `v1`..
