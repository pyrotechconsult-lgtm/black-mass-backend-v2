"""Transactional persistence: runs, idempotent events, advice and acknowledgements in SQLite."""
from __future__ import annotations
import io
import json
import sqlite3
import threading
import time
from pathlib import Path
import numpy as np
from twin.engine import State


def dump_state(s: State) -> bytes:
    d = {}
    for k in State.__slots__:
        v = getattr(s, k)
        if isinstance(v, np.ndarray):
            d["a_" + k] = v
        elif isinstance(v, (int, float)):
            d["f_" + k] = np.array(float(v))
    for k, v in (s.last or {}).items():
        if isinstance(v, dict):
            for a, b in v.items():
                d[f"w_{k}|{a}"] = np.asarray(b)
        else:
            d["l_" + k] = np.asarray(v)
    b = io.BytesIO(); np.savez_compressed(b, **d); return b.getvalue()


def load_state(raw: bytes) -> State:
    z = np.load(io.BytesIO(raw), allow_pickle=False); s = State(); s.last = {}; s.events = []
    for k in z.files:
        t, n = k.split("_", 1)
        if t == "a":
            setattr(s, n, z[k])
        elif t == "f":
            setattr(s, n, float(z[k]))
        elif t == "l":
            s.last[n] = z[k] if z[k].ndim else float(z[k])
        else:
            a, b = n.split("|"); s.last.setdefault(a, {})[b] = z[k]
    return s


class Store:
    def __init__(self, path):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False); self.db.row_factory = sqlite3.Row; self.lock = threading.RLock()
        self.db.executescript((Path(__file__).resolve().parent.parent / "migrations" / "001_init.sql").read_text())

    def create(self, rid, cfg, set_, state, snap):
        with self.lock, self.db:
            self.db.execute("INSERT INTO runs(id,created,revision,cfg,setpoints,state,series) VALUES(?,?,0,?,?,?,?)", (rid, time.time(), json.dumps(cfg), json.dumps(set_), dump_state(state), json.dumps([snap] if snap else [])))

    def get(self, rid):
        with self.lock:
            return self.db.execute("SELECT * FROM runs WHERE id=?", (rid,)).fetchone()

    def update(self, rid, expected, set_, state, series):
        """Compare-and-swap on the revision; returns the new revision or None on conflict."""
        with self.lock, self.db:
            c = self.db.execute("UPDATE runs SET revision=revision+1,setpoints=?,state=?,series=? WHERE id=? AND revision=?", (json.dumps(set_), dump_state(state), json.dumps(series), rid, expected))
            return expected + 1 if c.rowcount == 1 else None

    def add_event(self, rid, kind, eid, t_ev, t_av, payload):
        """'new' | 'duplicate' | 'conflict'"""
        body = json.dumps(payload, sort_keys=True)
        with self.lock, self.db:
            r = self.db.execute("SELECT kind,payload,t_event FROM events WHERE run_id=? AND event_id=?", (rid, eid)).fetchone()
            if r:
                return "duplicate" if (r["kind"], r["payload"], r["t_event"]) == (kind, body, t_ev) else "conflict"
            self.db.execute("INSERT INTO events(run_id,event_id,kind,t_event,t_available,payload,recorded) VALUES(?,?,?,?,?,?,?)", (rid, eid, kind, t_ev, t_av, body, time.time()))
            return "new"

    def events(self, rid, after=0):
        with self.lock:
            return [dict(seq=r["seq"], event_id=r["event_id"], type=r["kind"], event_time_h=r["t_event"], available_time_h=r["t_available"], payload=json.loads(r["payload"]), recorded=r["recorded"]) for r in self.db.execute("SELECT * FROM events WHERE run_id=? AND seq>? ORDER BY seq", (rid, after))]
