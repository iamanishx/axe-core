package agent

import (
	"context"
	"database/sql"
	"math"
	"sort"
	"strings"
)

type Chunk struct {
	ID      string
	Source  string
	Content string
	Score   float64
}

type Retriever interface {
	Retrieve(ctx context.Context, query string, k int) ([]Chunk, error)
}

type RAG struct {
	retriever Retriever
	topK      int
}

func NewRAG(retriever Retriever, topK int) *RAG {
	if topK <= 0 {
		topK = 5
	}
	return &RAG{retriever: retriever, topK: topK}
}

func (r *RAG) Augment(ctx context.Context, query string) ([]Chunk, error) {
	if r == nil || r.retriever == nil {
		return nil, nil
	}
	return r.retriever.Retrieve(ctx, query, r.topK)
}

func FormatChunksAsContext(chunks []Chunk) string {
	if len(chunks) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("Use the following sources if relevant:\n\n")
	for i, c := range chunks {
		b.WriteString("---\n")
		b.WriteString("Source: ")
		b.WriteString(c.Source)
		b.WriteString("\n")
		b.WriteString(c.Content)
		if i < len(chunks)-1 {
			b.WriteString("\n")
		}
	}
	return b.String()
}

type SQLiteRetriever struct {
	db *sql.DB
}

func NewSQLiteRetriever(db *sql.DB) *SQLiteRetriever {
	return &SQLiteRetriever{db: db}
}

func (s *SQLiteRetriever) Retrieve(ctx context.Context, query string, k int) ([]Chunk, error) {
	rows, err := s.db.QueryContext(ctx,
		`SELECT id, source, content, score FROM chunks ORDER BY score DESC LIMIT ?`, k)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var chunks []Chunk
	for rows.Next() {
		var c Chunk
		if err := rows.Scan(&c.ID, &c.Source, &c.Content, &c.Score); err != nil {
			return nil, err
		}
		chunks = append(chunks, c)
	}
	return chunks, rows.Err()
}

type Embedder interface {
	Embed(ctx context.Context, text string) ([]float64, error)
}

type EmbeddingRetriever struct {
	db       *sql.DB
	embedder Embedder
}

func NewEmbeddingRetriever(db *sql.DB, embedder Embedder) *EmbeddingRetriever {
	return &EmbeddingRetriever{db: db, embedder: embedder}
}

func (e *EmbeddingRetriever) Retrieve(ctx context.Context, query string, k int) ([]Chunk, error) {
	queryVec, err := e.embedder.Embed(ctx, query)
	if err != nil {
		return nil, err
	}

	rows, err := e.db.QueryContext(ctx, `SELECT id, source, content, embedding FROM documents`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	type scored struct {
		chunk Chunk
	}
	var all []scored
	for rows.Next() {
		var id, source, content, raw string
		if err := rows.Scan(&id, &source, &content, &raw); err != nil {
			return nil, err
		}
		docVec := parseFloats(raw)
		score := cosine(queryVec, docVec)
		all = append(all, scored{chunk: Chunk{ID: id, Source: source, Content: content, Score: score}})
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}

	sort.Slice(all, func(i, j int) bool { return all[i].chunk.Score > all[j].chunk.Score })

	n := k
	if n > len(all) {
		n = len(all)
	}
	result := make([]Chunk, n)
	for i := range n {
		result[i] = all[i].chunk
	}
	return result, nil
}

func cosine(a, b []float64) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		dot += a[i] * b[i]
		na += a[i] * a[i]
		nb += b[i] * b[i]
	}
	d := math.Sqrt(na) * math.Sqrt(nb)
	if d == 0 {
		return 0
	}
	return dot / d
}

func parseFloats(raw string) []float64 {
	raw = strings.TrimSpace(raw)
	raw = strings.Trim(raw, "[]")
	if raw == "" {
		return nil
	}
	parts := strings.Split(raw, ",")
	out := make([]float64, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		var f float64
		n, _ := strings.CutPrefix(p, "-")
		_ = n
		var v float64
		for i, c := range p {
			if c == '.' {
				frac := 0.0
				div := 1.0
				for _, fc := range p[i+1:] {
					if fc >= '0' && fc <= '9' {
						frac = frac*10 + float64(fc-'0')
						div *= 10
					}
				}
				v += frac / div
				break
			}
			if c >= '0' && c <= '9' {
				v = v*10 + float64(c-'0')
			}
		}
		if len(p) > 0 && p[0] == '-' {
			v = -v
		}
		f = v
		out = append(out, f)
	}
	return out
}
