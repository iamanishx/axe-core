package agent

import (
	"google.golang.org/adk/session"
	"google.golang.org/genai"
)

type EventType string

const (
	EventToken        EventType = "token"
	EventToolProposed EventType = "tool_proposed"
	EventToolApproved EventType = "tool_approved"
	EventToolDenied   EventType = "tool_denied"
	EventToolResult   EventType = "tool_result"
	EventRAGSources   EventType = "rag_sources"
	EventError        EventType = "error"
	EventDone         EventType = "done"
)

type ToolProposal struct {
	ID   string
	Name string
	Args map[string]any
}

type ToolOutput struct {
	ID     string
	Name   string
	Output map[string]any
	Err    error
}

type RAGChunk struct {
	ID      string
	Source  string
	Content string
	Score   float64
}

type Event struct {
	Type     EventType
	Text     string
	Proposal *ToolProposal
	Result   *ToolOutput
	Sources  []RAGChunk
	Raw      *session.Event
	Err      error
}

type StreamHandler func(Event)

func emitToken(emit StreamHandler, text string) {
	emit(Event{Type: EventToken, Text: text})
}

func emitToolProposed(emit StreamHandler, fc *genai.FunctionCall) {
	emit(Event{
		Type: EventToolProposed,
		Proposal: &ToolProposal{
			ID:   fc.ID,
			Name: fc.Name,
			Args: fc.Args,
		},
	})
}

func emitToolApproved(emit StreamHandler, id, name string) {
	emit(Event{
		Type:     EventToolApproved,
		Proposal: &ToolProposal{ID: id, Name: name},
	})
}

func emitToolDenied(emit StreamHandler, id, name string) {
	emit(Event{
		Type:     EventToolDenied,
		Proposal: &ToolProposal{ID: id, Name: name},
	})
}

func emitToolResult(emit StreamHandler, id, name string, output map[string]any, err error) {
	emit(Event{
		Type:   EventToolResult,
		Result: &ToolOutput{ID: id, Name: name, Output: output, Err: err},
	})
}

func emitRAGSources(emit StreamHandler, chunks []RAGChunk) {
	emit(Event{Type: EventRAGSources, Sources: chunks})
}

func emitError(emit StreamHandler, err error) {
	emit(Event{Type: EventError, Err: err})
}

func emitDone(emit StreamHandler) {
	emit(Event{Type: EventDone})
}
