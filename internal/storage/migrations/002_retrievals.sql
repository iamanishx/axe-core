CREATE TABLE IF NOT EXISTS retrievals (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    source TEXT NOT NULL,
    content TEXT NOT NULL,
    score REAL NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_retrievals_session ON retrievals(session_id);
