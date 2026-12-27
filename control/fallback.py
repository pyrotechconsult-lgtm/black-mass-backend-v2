"""Mandatory guards evaluated before any solve.  A failed guard withholds advice."""
from __future__ import annotations

FAULT_REASON = {
    "analyzer_loss": "GAS_ANALYSER_LOST", "cooling_anomaly": "COOLING_ANOMALY", "stale_critical": "BATH_TEMPERATURE_STALE", "comms_loss": "HISTORIAN_HEARTBEAT_LOST",
    "gas_train_outage": "GAS_TRAIN_OUT_OF_SERVICE", "high_moisture": "CHARGE_MOISTURE_NOT_RELEASED",
}
TEXT = {
    "GAS_ANALYSER_LOST": "Off-gas analyser lost: carbon balance is unobservable. Verify analyser and sample line.",
    "COOLING_ANOMALY": "Cooling anomaly: follow the plant cooling procedure. No advice while the condition stands.",
    "BATH_TEMPERATURE_STALE": "Bath temperature is stale. Take a fresh dip measurement.",
    "HISTORIAN_HEARTBEAT_LOST": "Data link lost. Previous proposals are cleared.",
    "GAS_TRAIN_OUT_OF_SERVICE": "Gas train unavailable: charging advice is inhibited.",
    "CHARGE_MOISTURE_NOT_RELEASED": "Charge moisture above the release limit: do not charge until dried and released.",
    "CHEMISTRY_OUT_OF_SCOPE": "Feed chemistry is outside the qualified model scope. Screening forecasts only.",
    "FEED_BLOCKED": "Feed failed admissibility screening.", "ESTIMATOR_GATE": "Estimator innovation above its gate: check instruments before using advice.",
    "TAP_TRANSIENT": "Tap in progress or within two minutes: advice resumes afterwards.", "SOLVER_DEADLINE": "Optimiser missed its deadline. No stale move is reused.",
    "EMPTY_FEASIBLE_SET": "No candidate satisfies every hard limit under all scenarios.", "VALIDATOR_REJECT": "Independent validator rejected the sequence.",
}


def guards(c, flags, t_h=None, innovation=None):
    out = []
    if c["fault"] in FAULT_REASON:
        out.append(FAULT_REASON[c["fault"]])
    if any(x["level"] == "block" and x["code"] != "PHOSPHORUS" for x in flags):
        out.append("FEED_BLOCKED")
    if c["chem"] in ("LFP", "LMO"):
        out.append("CHEMISTRY_OUT_OF_SCOPE")
    if innovation is not None and abs(innovation) > 6.0:
        out.append("ESTIMATOR_GATE")
    return list(dict.fromkeys(out))


def explain(codes):
    return [dict(code=c.split(":")[0], text=TEXT.get(c, c)) for c in codes]
