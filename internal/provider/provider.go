package provider

import (
	"context"
	"fmt"

	"google.golang.org/genai"

	"google.golang.org/adk/model"
	"google.golang.org/adk/model/gemini"
)

type ID string

const (
	GeminiID   ID = "gemini"
	VertexAIID ID = "vertexai"
)

type Provider struct {
	ProviderID ID
	Name       string
	LLM        model.LLM
}

type Registry struct {
	providers map[ID]*Provider
}

func NewRegistry() *Registry {
	return &Registry{providers: make(map[ID]*Provider)}
}

func (r *Registry) Register(p *Provider) {
	r.providers[p.ProviderID] = p
}

func (r *Registry) Get(id ID) (*Provider, bool) {
	p, ok := r.providers[id]
	return p, ok
}

func (r *Registry) All() map[ID]*Provider {
	return r.providers
}

func NewGemini(ctx context.Context, apiKey, modelName string) (*Provider, error) {
	cfg := &genai.ClientConfig{
		APIKey:  apiKey,
		Backend: genai.BackendGeminiAPI,
	}
	llm, err := gemini.NewModel(ctx, modelName, cfg)
	if err != nil {
		return nil, fmt.Errorf("gemini model: %w", err)
	}
	return &Provider{ProviderID: GeminiID, Name: "Gemini", LLM: llm}, nil
}

func NewVertexAI(ctx context.Context, project, location, modelName string) (*Provider, error) {
	cfg := &genai.ClientConfig{
		Project:  project,
		Location: location,
		Backend:  genai.BackendVertexAI,
	}
	llm, err := gemini.NewModel(ctx, modelName, cfg)
	if err != nil {
		return nil, fmt.Errorf("vertexai model: %w", err)
	}
	return &Provider{ProviderID: VertexAIID, Name: "VertexAI", LLM: llm}, nil
}
