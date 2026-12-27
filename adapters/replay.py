"""Offline historian replay in availability order.  Raw payloads stay untouched."""
from __future__ import annotations
import csv
import datetime as dt
import math

UNITS = {"degC": ("degC", 1, 0), "K": ("degC", 1, -273.15), "kW": ("kW", 1, 0), "MW": ("kW", 1000, 0), "kg/h": ("kg/h", 1, 0), "t/h": ("kg/h", 1000, 0), "Pa_g": ("Pa_g", 1, 0), "kPa_g": ("Pa_g", 1000, 0), "pct_dry": ("pct_dry", 1, 0),
         "Nm3/h": ("Nm3/h", 1, 0), "wt_pct": ("wt_pct", 1, 0), "kg": ("kg", 1, 0), "bool": ("bool", 1, 0), "kWh": ("kWh", 1, 0), "kg/s": ("kg/s", 1, 0)}


class TagError(ValueError):
    pass


def _t(x):
    try:
        t = dt.datetime.fromisoformat(x.replace("Z", "+00:00"))
    except ValueError as e:
        raise TagError(str(e))
    if t.tzinfo is None:
        raise TagError(f"ambiguous local time: {x}")
    return t.astimezone(dt.timezone.utc)


def parse(row):
    raw = dict(row); v = float(row["value"])
    if not math.isfinite(v):
        raise TagError(f"{row['tag_id']}: non-finite value")
    if row["unit"] not in UNITS:
        raise TagError(f"{row['tag_id']}: unit '{row['unit']}' is not whitelisted")
    u, k, o = UNITS[row["unit"]]; a, b = _t(row["event_time"]), _t(row["available_time"])
    if b < a:
        raise TagError(f"{row['tag_id']}: available before it happened")
    return dict(tag_id=row["tag_id"], event_time=a, available_time=b, unit=u, value=v * k + o, uncertainty=float(row.get("uncertainty") or 0), quality=row.get("quality", "good"), sequence=int(row["sequence"]), source=row.get("source", ""), sample_id=row.get("sample_id") or None, raw=raw)


def load(path):
    seen, out = {}, []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            e = parse(r); k = (e["tag_id"], e["sequence"])
            if k in seen:
                if seen[k]["raw"] != e["raw"]:
                    raise TagError(f"conflicting duplicate {k}")
                continue
            seen[k] = e; out.append(e)
    return out


def stream(events):
    yield from sorted(events, key=lambda e: (e["available_time"], e["sequence"]))


def as_known_at(events, t):
    """Exactly what the operator could have seen at time t."""
    return [e for e in events if e["available_time"] <= t]
