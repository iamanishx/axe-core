# Axe Core - ADK Orchestration Layer

## Overview

Thin Go orchestration layer around Google ADK (`google.golang.org/adk`) that mirrors OpenCode's `LLM.stream()` architecture:

- Single streaming entrypoint (`SDK.Run`)
- Typed event surface for UI (`EventToken`, `EventToolProposed`, etc.)
- Synchronous human-in-the-loop tool approval via ADK `BeforeToolCallback`
- RAG context augmentation before model execution
- SQLite persistence for tool traces and retrieval logs
- Native Gemini support via `model/gemini` + LiteLLM adapter for non-native providers

## Structure

```
axe-core/
  go.mod
  go.sum
  agents.md
  internal/
    agent/
      event.go       # Typed event definitions + emit helpers
      tools.go       # ToolGate (BeforeToolCallback/AfterToolCallback), approval policies, approvers
      rag.go         # Retriever interface, RAG augment, SQLite/embedding retrievers
      store.go       # SQLite logging for tool proposals/decisions/results + retrievals
      sdk.go         # SDK orchestrator wrapping runner.Run with streaming + RAG + events
      service.go     # Service wiring layer that builds SDK from config
    provider/
      provider.go    # Provider registry, native Gemini + VertexAI via model/gemini
      litellm.go     # model.LLM adapter for OpenAI-compatible endpoints (OpenRouter, DeepInfra, etc.)
    storage/
      migrations/
        001_tool_calls.sql
        002_retrievals.sql
```

## ADK Integration

### Native Providers (via ADK model/gemini)

- Gemini API: `provider.NewGemini(ctx, apiKey, "gemini-2.5-flash")`
- Vertex AI: `provider.NewVertexAI(ctx, project, location, "gemini-2.5-flash")`

### Non-Native Providers (via LiteLLM adapter implementing model.LLM)

- OpenRouter: `provider.OpenRouter(apiKey, "anthropic/claude-sonnet-4-20250514")`
- DeepInfra: `provider.DeepInfra(apiKey, "meta-llama/Llama-3.3-70B-Instruct")`
- Together: `provider.Together(apiKey, "meta-llama/Llama-3.3-70B-Instruct-Turbo")`
- Groq: `provider.Groq(apiKey, "llama-3.3-70b-versatile")`
- Fireworks: `provider.Fireworks(apiKey, "accounts/fireworks/models/llama-v3p3-70b-instruct")`
- LiteLLM Proxy: `provider.LiteLLMProxy(baseURL, apiKey, modelID)`

The LiteLLM adapter implements `model.LLM.GenerateContent(ctx, req, stream) iter.Seq2[*model.LLMResponse, error]` — the exact ADK interface. It translates `genai.Content` to OpenAI chat format, handles SSE streaming, and maps tool calls back to `genai.FunctionCall` parts.

### Streaming

`SDK.Run` uses `runner.Run` with `StreamingMode: StreamingModeSSE`. ADK internally handles the `model.LLM.GenerateContent` stream, tool execution, and session persistence. Our layer intercepts `session.Event` from the runner iterator and maps them to typed `Event` structs for UI consumption.

### Tool Approval (HITL)

Uses ADK's native `BeforeToolCallback` and `AfterToolCallback` on `llmagent.Config`:

1. `ToolGate.BeforeToolCallback` checks `ApprovalPolicy.RequiresApproval(toolName)`
2. If approval required: emits `EventToolProposed`, calls `Approver.Approve(ctx, proposal)` synchronously
3. Approved -> emits `EventToolApproved`, returns `(nil, nil)` to let ADK execute
4. Denied -> emits `EventToolDenied`, returns `{"error": "tool denied"}` to skip execution
5. `ToolGate.AfterToolCallback` emits `EventToolResult` and logs to SQLite

ADK also supports native `RequireConfirmation` on `functiontool.Config` and `ctx.RequestConfirmation()` / `ctx.ToolConfirmation()` for built-in HITL.

### RAG Pipeline

1. Before `runner.Run`, call `RAG.Augment(ctx, query)` to retrieve top-k chunks
2. Format chunks as system context and prepend to user message parts
3. Log retrieval traces to SQLite via `Store.LogRetrieval`
4. Emit `EventRAGSources` to UI for sources panel

### Event Types

| Event           | When                               |
| --------------- | ---------------------------------- |
| `token`         | Text delta from streaming response |
| `tool_proposed` | Model proposed a function call     |
| `tool_approved` | User approved tool execution       |
| `tool_denied`   | User denied tool execution         |
| `tool_result`   | Tool execution completed           |
| `rag_sources`   | Retrieved chunks for context       |
| `error`         | Any error in pipeline              |
| `done`          | Stream complete                    |

### SQLite Schema

**tool_calls**: `id, session_id, tool_call_id, tool_name, args_json, status, approved, output_json, error_text, created_at`

**retrievals**: `id, session_id, chunk_id, source, content, score, created_at`

## Usage

```go
import (
    "github.com/anthropics/axe-core/internal/agent"
    "github.com/anthropics/axe-core/internal/provider"
)

p, _ := provider.NewGemini(ctx, os.Getenv("GEMINI_API_KEY"), "gemini-2.5-flash")

svc, _ := agent.NewService(agent.ServiceConfig{
    AppName:     "myapp",
    Model:       p.LLM,
    Instruction: "You are a helpful assistant.",
    Tools:       myTools,
    Policy:      agent.AllRequireApproval{},
    Approver:    agent.NewChannelApprover(),
    DB:          db,
}, func(ev agent.Event) {
    switch ev.Type {
    case agent.EventToken:
        fmt.Print(ev.Text)
    case agent.EventToolProposed:
        fmt.Printf("Tool proposed: %s\n", ev.Proposal.Name)
    case agent.EventDone:
        fmt.Println("\nDone")
    }
})

svc.Run(ctx, "user1", "session1", "Hello, what can you do?")
```

## Reference Links

- ADK Go: https://github.com/google/adk-go
- ADK Go quickstart: https://google.github.io/adk-docs/get-started/go/
- ADK streaming: https://google.github.io/adk-docs/streaming/
- ADK MCP tools: https://google.github.io/adk-docs/tools-custom/mcp-tools/
- ADK API docs: https://pkg.go.dev/google.golang.org/adk
