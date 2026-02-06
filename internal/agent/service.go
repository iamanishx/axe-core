package agent

import (
	"context"
	"database/sql"
	"fmt"

	"google.golang.org/adk/model"
	adktool "google.golang.org/adk/tool"
)

type ServiceConfig struct {
	AppName     string
	Model       model.LLM
	Instruction string
	Tools       []adktool.Tool
	Policy      ApprovalPolicy
	Approver    Approver
	Retriever   Retriever
	TopK        int
	DB          *sql.DB
}

type Service struct {
	sdk   *SDK
	store *Store
	emit  StreamHandler
}

func NewService(cfg ServiceConfig, emit StreamHandler) (*Service, error) {
	var store *Store
	if cfg.DB != nil {
		store = NewStore(cfg.DB)
		if err := store.Migrate(); err != nil {
			return nil, fmt.Errorf("migrate store: %w", err)
		}
	}

	var rag *RAG
	if cfg.Retriever != nil {
		rag = NewRAG(cfg.Retriever, cfg.TopK)
	}

	sdk, err := Build(BuildConfig{
		AppName:     cfg.AppName,
		Model:       cfg.Model,
		Instruction: cfg.Instruction,
		Tools:       cfg.Tools,
		Policy:      cfg.Policy,
		Approver:    cfg.Approver,
		RAG:         rag,
		Store:       store,
		Emit:        emit,
	})
	if err != nil {
		return nil, err
	}

	return &Service{sdk: sdk, store: store, emit: emit}, nil
}

func (s *Service) Run(ctx context.Context, userID, sessionID, text string) error {
	return s.sdk.Run(ctx, userID, sessionID, text, s.emit)
}

func (s *Service) SDK() *SDK {
	return s.sdk
}

func (s *Service) Store() *Store {
	return s.store
}
