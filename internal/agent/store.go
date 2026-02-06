package agent

import (
	"database/sql"
	"encoding/json"
	"time"

	"github.com/google/uuid"
)

type Store struct {
	db *sql.DB
}

func NewStore(db *sql.DB) *Store {
	return &Store{db: db}
}

func (s *Store) Migrate() error {
	_, err := s.db.Exec(`
		CREATE TABLE IF NOT EXISTS tool_calls (
			id TEXT PRIMARY KEY,
			session_id TEXT NOT NULL,
			tool_call_id TEXT NOT NULL,
			tool_name TEXT NOT NULL,
			args_json TEXT,
			status TEXT NOT NULL DEFAULT 'proposed',
			approved INTEGER,
			output_json TEXT,
			error_text TEXT,
			created_at TEXT NOT NULL
		);
		CREATE INDEX IF NOT EXISTS idx_tool_calls_session ON tool_calls(session_id);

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
	`)
	return err
}

func (s *Store) LogToolProposal(sessionID string, proposal ToolProposal) {
	if s == nil || s.db == nil {
		return
	}
	args, _ := json.Marshal(proposal.Args)
	s.db.Exec(
		`INSERT INTO tool_calls (id, session_id, tool_call_id, tool_name, args_json, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)`,
		uuid.NewString(), sessionID, proposal.ID, proposal.Name, string(args), "proposed", time.Now().UTC().Format(time.RFC3339),
	)
}

func (s *Store) LogToolDecision(sessionID, callID string, approved bool, err error) {
	if s == nil || s.db == nil {
		return
	}
	status := "approved"
	if !approved {
		status = "denied"
	}
	var errText string
	if err != nil {
		errText = err.Error()
	}
	approvedInt := 0
	if approved {
		approvedInt = 1
	}
	s.db.Exec(
		`UPDATE tool_calls SET status = ?, approved = ?, error_text = ? WHERE tool_call_id = ? AND session_id = ?`,
		status, approvedInt, errText, callID, sessionID,
	)
}

func (s *Store) LogToolResult(sessionID, callID, name string, output map[string]any, err error) {
	if s == nil || s.db == nil {
		return
	}
	out, _ := json.Marshal(output)
	var errText string
	if err != nil {
		errText = err.Error()
	}
	s.db.Exec(
		`UPDATE tool_calls SET status = ?, output_json = ?, error_text = ? WHERE tool_call_id = ? AND session_id = ?`,
		"executed", string(out), errText, callID, sessionID,
	)
}

func (s *Store) LogRetrieval(sessionID string, chunks []Chunk) {
	if s == nil || s.db == nil {
		return
	}
	now := time.Now().UTC().Format(time.RFC3339)
	for _, c := range chunks {
		s.db.Exec(
			`INSERT INTO retrievals (id, session_id, chunk_id, source, content, score, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)`,
			uuid.NewString(), sessionID, c.ID, c.Source, c.Content, c.Score, now,
		)
	}
}
