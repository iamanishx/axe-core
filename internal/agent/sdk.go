package agent

import (
	"context"
	"fmt"
	"strings"

	"google.golang.org/genai"

	adkagent "google.golang.org/adk/agent"
	"google.golang.org/adk/agent/llmagent"
	"google.golang.org/adk/model"
	"google.golang.org/adk/runner"
	"google.golang.org/adk/session"
	adktool "google.golang.org/adk/tool"
)

type SDK struct {
	runner *runner.Runner
	rag    *RAG
	store  *Store
	gate   *ToolGate
}

func NewSDK(r *runner.Runner, rag *RAG, store *Store, gate *ToolGate) *SDK {
	return &SDK{runner: r, rag: rag, store: store, gate: gate}
}

func (s *SDK) Run(ctx context.Context, userID, sessionID string, text string, emit StreamHandler) error {
	if s.runner == nil {
		return fmt.Errorf("runner is nil")
	}

	chunks, err := s.rag.Augment(ctx, text)
	if err != nil {
		emitError(emit, fmt.Errorf("rag augment: %w", err))
	}

	if len(chunks) > 0 {
		ragChunks := make([]RAGChunk, len(chunks))
		for i, c := range chunks {
			ragChunks[i] = RAGChunk{ID: c.ID, Source: c.Source, Content: c.Content, Score: c.Score}
		}
		emitRAGSources(emit, ragChunks)

		if s.store != nil {
			s.store.LogRetrieval(sessionID, chunks)
		}
	}

	var parts []*genai.Part
	if ctx := FormatChunksAsContext(chunks); ctx != "" {
		parts = append(parts, genai.NewPartFromText(ctx+"\n\n"))
	}
	parts = append(parts, genai.NewPartFromText(text))

	msg := &genai.Content{
		Role:  "user",
		Parts: parts,
	}

	cfg := adkagent.RunConfig{
		StreamingMode: adkagent.StreamingModeSSE,
	}

	for ev, err := range s.runner.Run(ctx, userID, sessionID, msg, cfg) {
		if err != nil {
			emitError(emit, err)
			continue
		}
		if ev == nil {
			continue
		}

		s.processEvent(ev, emit)
	}

	emitDone(emit)
	return nil
}

func (s *SDK) processEvent(ev *session.Event, emit StreamHandler) {
	if ev.LLMResponse.Partial {
		if ev.Content != nil {
			for _, p := range ev.Content.Parts {
				if p.Text != "" && !p.Thought {
					emitToken(emit, p.Text)
				}
			}
		}
		return
	}

	if ev.Content != nil {
		for _, p := range ev.Content.Parts {
			if p.FunctionCall != nil {
				emitToolProposed(emit, p.FunctionCall)
			}
			if p.FunctionResponse != nil {
				emitToolResult(emit, p.FunctionResponse.ID, p.FunctionResponse.Name, p.FunctionResponse.Response, nil)
			}
			if p.Text != "" && !p.Thought {
				emitToken(emit, p.Text)
			}
		}
	}

	emit(Event{Type: EventToken, Raw: ev})
}

type BuildConfig struct {
	AppName     string
	Model       model.LLM
	Instruction string
	Tools       []adktool.Tool
	Policy      ApprovalPolicy
	Approver    Approver
	RAG         *RAG
	Store       *Store
	Emit        StreamHandler
}

func Build(cfg BuildConfig) (*SDK, error) {
	if cfg.Emit == nil {
		cfg.Emit = func(Event) {}
	}

	gate := NewToolGate(cfg.Policy, cfg.Approver, cfg.Emit, cfg.Store)

	beforeTool := []llmagent.BeforeToolCallback{gate.BeforeToolCallback}
	afterTool := []llmagent.AfterToolCallback{gate.AfterToolCallback}

	var instruction string
	if cfg.Instruction != "" {
		instruction = cfg.Instruction
	}

	var ragContext string
	if cfg.RAG != nil {
		ragContext = "\nYou have access to a retrieval system. Relevant context will be prepended to user messages."
	}

	systemInstruction := strings.TrimSpace(instruction + ragContext)

	root, err := llmagent.New(llmagent.Config{
		Name:                cfg.AppName + "_agent",
		Model:               cfg.Model,
		Instruction:         systemInstruction,
		Tools:               cfg.Tools,
		BeforeToolCallbacks: beforeTool,
		AfterToolCallbacks:  afterTool,
	})
	if err != nil {
		return nil, fmt.Errorf("create agent: %w", err)
	}

	sessionService := session.InMemoryService()

	r, err := runner.New(runner.Config{
		AppName:        cfg.AppName,
		Agent:          root,
		SessionService: sessionService,
	})
	if err != nil {
		return nil, fmt.Errorf("create runner: %w", err)
	}

	return NewSDK(r, cfg.RAG, cfg.Store, gate), nil
}

func (s *SDK) CreateSession(ctx context.Context, appName, userID string) (string, error) {
	return "", fmt.Errorf("use session service directly to create sessions")
}
