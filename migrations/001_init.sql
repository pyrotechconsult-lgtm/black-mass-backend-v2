CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, created REAL NOT NULL, revision INTEGER NOT NULL, cfg TEXT NOT NULL, setpoints TEXT NOT NULL, state BLOB NOT NULL, series TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES runs(id), event_id TEXT NOT NULL, kind TEXT NOT NULL, t_event REAL, t_available REAL, payload TEXT NOT NULL, recorded REAL NOT NULL, UNIQUE(run_id, event_id));
CREATE INDEX IF NOT EXISTS ix_events_run ON events(run_id, seq);
