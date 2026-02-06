package provider

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"iter"
	"net/http"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/model"
)

type LiteLLMConfig struct {
	BaseURL string
	APIKey  string
	ModelID string
	Headers map[string]string
}

type litellmModel struct {
	cfg    LiteLLMConfig
	client *http.Client
}

func NewLiteLLM(cfg LiteLLMConfig) model.LLM {
	return &litellmModel{cfg: cfg, client: &http.Client{}}
}

func OpenRouter(apiKey, modelID string) model.LLM {
	return NewLiteLLM(LiteLLMConfig{
		BaseURL: "https://openrouter.ai/api/v1",
		APIKey:  apiKey,
		ModelID: modelID,
	})
}

func DeepInfra(apiKey, modelID string) model.LLM {
	return NewLiteLLM(LiteLLMConfig{
		BaseURL: "https://api.deepinfra.com/v1/openai",
		APIKey:  apiKey,
		ModelID: modelID,
	})
}

func Together(apiKey, modelID string) model.LLM {
	return NewLiteLLM(LiteLLMConfig{
		BaseURL: "https://api.together.xyz/v1",
		APIKey:  apiKey,
		ModelID: modelID,
	})
}

func Groq(apiKey, modelID string) model.LLM {
	return NewLiteLLM(LiteLLMConfig{
		BaseURL: "https://api.groq.com/openai/v1",
		APIKey:  apiKey,
		ModelID: modelID,
	})
}

func Fireworks(apiKey, modelID string) model.LLM {
	return NewLiteLLM(LiteLLMConfig{
		BaseURL: "https://api.fireworks.ai/inference/v1",
		APIKey:  apiKey,
		ModelID: modelID,
	})
}

func LiteLLMProxy(baseURL, apiKey, modelID string) model.LLM {
	return NewLiteLLM(LiteLLMConfig{
		BaseURL: baseURL,
		APIKey:  apiKey,
		ModelID: modelID,
	})
}

func (m *litellmModel) Name() string {
	return m.cfg.ModelID
}

func (m *litellmModel) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		body := m.buildRequest(req, stream)
		data, err := json.Marshal(body)
		if err != nil {
			yield(nil, fmt.Errorf("marshal: %w", err))
			return
		}

		httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, m.cfg.BaseURL+"/chat/completions", bytes.NewReader(data))
		if err != nil {
			yield(nil, fmt.Errorf("request: %w", err))
			return
		}
		m.setHeaders(httpReq)

		resp, err := m.client.Do(httpReq)
		if err != nil {
			yield(nil, fmt.Errorf("http: %w", err))
			return
		}
		defer resp.Body.Close()

		if resp.StatusCode != http.StatusOK {
			b, _ := io.ReadAll(resp.Body)
			yield(nil, fmt.Errorf("status %d: %s", resp.StatusCode, string(b)))
			return
		}

		if stream {
			m.handleStream(resp.Body, yield)
		} else {
			m.handleNonStream(resp.Body, yield)
		}
	}
}

type chatReq struct {
	Model       string    `json:"model"`
	Messages    []chatMsg `json:"messages"`
	Stream      bool      `json:"stream"`
	Temperature *float32  `json:"temperature,omitempty"`
	MaxTokens   *int32    `json:"max_tokens,omitempty"`
	Tools       []any     `json:"tools,omitempty"`
}

type chatMsg struct {
	Role       string `json:"role"`
	Content    string `json:"content,omitempty"`
	ToolCalls  []tcr  `json:"tool_calls,omitempty"`
	ToolCallID string `json:"tool_call_id,omitempty"`
	Name       string `json:"name,omitempty"`
}

type tcr struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function tcfn   `json:"function"`
}

type tcfn struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type chatResp struct {
	Choices []chatChoice `json:"choices"`
	Usage   *usageResp   `json:"usage,omitempty"`
}

type chatChoice struct {
	Index        int     `json:"index"`
	Message      respMsg `json:"message"`
	Delta        respMsg `json:"delta"`
	FinishReason string  `json:"finish_reason"`
}

type respMsg struct {
	Role      string `json:"role"`
	Content   string `json:"content"`
	ToolCalls []tcr  `json:"tool_calls,omitempty"`
}

type usageResp struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

func (m *litellmModel) buildRequest(req *model.LLMRequest, stream bool) chatReq {
	var msgs []chatMsg

	if req.Config != nil && req.Config.SystemInstruction != nil {
		for _, p := range req.Config.SystemInstruction.Parts {
			if p.Text != "" {
				msgs = append(msgs, chatMsg{Role: "system", Content: p.Text})
			}
		}
	}

	for _, c := range req.Contents {
		role := mapRole(c.Role)
		for _, p := range c.Parts {
			if p.Text != "" {
				msgs = append(msgs, chatMsg{Role: role, Content: p.Text})
			}
			if p.FunctionCall != nil {
				args, _ := json.Marshal(p.FunctionCall.Args)
				msgs = append(msgs, chatMsg{
					Role: "assistant",
					ToolCalls: []tcr{{
						ID:       p.FunctionCall.ID,
						Type:     "function",
						Function: tcfn{Name: p.FunctionCall.Name, Arguments: string(args)},
					}},
				})
			}
			if p.FunctionResponse != nil {
				resp, _ := json.Marshal(p.FunctionResponse.Response)
				msgs = append(msgs, chatMsg{
					Role:       "tool",
					Content:    string(resp),
					ToolCallID: p.FunctionResponse.ID,
					Name:       p.FunctionResponse.Name,
				})
			}
		}
	}

	var tools []any
	if req.Config != nil {
		for _, t := range req.Config.Tools {
			for _, fd := range t.FunctionDeclarations {
				tools = append(tools, map[string]any{
					"type": "function",
					"function": map[string]any{
						"name":        fd.Name,
						"description": fd.Description,
						"parameters":  fd.ParametersJsonSchema,
					},
				})
			}
		}
	}

	cr := chatReq{
		Model:    m.cfg.ModelID,
		Messages: msgs,
		Stream:   stream,
		Tools:    tools,
	}

	if req.Config != nil {
		cr.Temperature = req.Config.Temperature
	}

	return cr
}

func (m *litellmModel) setHeaders(req *http.Request) {
	req.Header.Set("Content-Type", "application/json")
	if m.cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+m.cfg.APIKey)
	}
	for k, v := range m.cfg.Headers {
		req.Header.Set(k, v)
	}
}

func (m *litellmModel) handleNonStream(body io.Reader, yield func(*model.LLMResponse, error) bool) {
	var resp chatResp
	if err := json.NewDecoder(body).Decode(&resp); err != nil {
		yield(nil, fmt.Errorf("decode: %w", err))
		return
	}
	yield(m.toLLMResponse(resp), nil)
}

func (m *litellmModel) handleStream(body io.Reader, yield func(*model.LLMResponse, error) bool) {
	scanner := bufio.NewScanner(body)
	var accumulated strings.Builder

	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := strings.TrimPrefix(line, "data: ")
		if payload == "[DONE]" {
			yield(&model.LLMResponse{
				Content:      genai.NewContentFromText(accumulated.String(), genai.RoleModel),
				TurnComplete: true,
			}, nil)
			return
		}

		var chunk chatResp
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			continue
		}

		for _, choice := range chunk.Choices {
			if choice.Delta.Content != "" {
				accumulated.WriteString(choice.Delta.Content)
				if !yield(&model.LLMResponse{
					Content: genai.NewContentFromText(choice.Delta.Content, genai.RoleModel),
					Partial: true,
				}, nil) {
					return
				}
			}

			for _, tc := range choice.Delta.ToolCalls {
				var args map[string]any
				if tc.Function.Arguments != "" {
					json.Unmarshal([]byte(tc.Function.Arguments), &args)
				}
				if !yield(&model.LLMResponse{
					Content: &genai.Content{
						Role: genai.RoleModel,
						Parts: []*genai.Part{{
							FunctionCall: &genai.FunctionCall{
								ID:   tc.ID,
								Name: tc.Function.Name,
								Args: args,
							},
						}},
					},
				}, nil) {
					return
				}
			}

			if choice.FinishReason == "stop" || choice.FinishReason == "end_turn" {
				yield(&model.LLMResponse{
					Content:      genai.NewContentFromText(accumulated.String(), genai.RoleModel),
					TurnComplete: true,
				}, nil)
				return
			}

			if choice.FinishReason == "tool_calls" {
				yield(&model.LLMResponse{TurnComplete: true}, nil)
				return
			}
		}
	}

	if err := scanner.Err(); err != nil {
		yield(nil, fmt.Errorf("stream: %w", err))
	}
}

func (m *litellmModel) toLLMResponse(resp chatResp) *model.LLMResponse {
	if len(resp.Choices) == 0 {
		return &model.LLMResponse{TurnComplete: true}
	}

	choice := resp.Choices[0]

	if len(choice.Message.ToolCalls) > 0 {
		parts := make([]*genai.Part, 0, len(choice.Message.ToolCalls))
		for _, tc := range choice.Message.ToolCalls {
			var args map[string]any
			if tc.Function.Arguments != "" {
				json.Unmarshal([]byte(tc.Function.Arguments), &args)
			}
			parts = append(parts, &genai.Part{
				FunctionCall: &genai.FunctionCall{
					ID:   tc.ID,
					Name: tc.Function.Name,
					Args: args,
				},
			})
		}
		return &model.LLMResponse{
			Content:      &genai.Content{Parts: parts, Role: genai.RoleModel},
			TurnComplete: true,
		}
	}

	return &model.LLMResponse{
		Content:      genai.NewContentFromText(choice.Message.Content, genai.RoleModel),
		TurnComplete: true,
	}
}

func mapRole(role string) string {
	switch role {
	case "model":
		return "assistant"
	case "user":
		return "user"
	case "system":
		return "system"
	default:
		return "user"
	}
}
