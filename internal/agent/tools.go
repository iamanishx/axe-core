package agent

import (
	"context"
	"errors"
	"sync"

	"google.golang.org/adk/agent"
	adktool "google.golang.org/adk/tool"
)

var (
	ErrToolDenied  = errors.New("tool execution denied by user")
	ErrUnknownTool = errors.New("unknown tool")
)

type ApprovalPolicy interface {
	RequiresApproval(name string) bool
}

type Approver interface {
	Approve(ctx context.Context, proposal ToolProposal) (bool, error)
}

type ToolGate struct {
	mu       sync.Mutex
	policy   ApprovalPolicy
	approver Approver
	emit     StreamHandler
	store    *Store
}

func NewToolGate(policy ApprovalPolicy, approver Approver, emit StreamHandler, store *Store) *ToolGate {
	return &ToolGate{
		policy:   policy,
		approver: approver,
		emit:     emit,
		store:    store,
	}
}

func (g *ToolGate) BeforeToolCallback(ctx adktool.Context, t adktool.Tool, args map[string]any) (map[string]any, error) {
	if g.policy == nil || !g.policy.RequiresApproval(t.Name()) {
		return nil, nil
	}

	g.mu.Lock()
	defer g.mu.Unlock()

	proposal := ToolProposal{
		ID:   ctx.FunctionCallID(),
		Name: t.Name(),
		Args: args,
	}

	if g.store != nil {
		g.store.LogToolProposal(ctx.SessionID(), proposal)
	}

	emitToolProposed(g.emit, nil)
	g.emit(Event{
		Type:     EventToolProposed,
		Proposal: &proposal,
	})

	ok, err := g.approver.Approve(ctx, proposal)
	if err != nil {
		if g.store != nil {
			g.store.LogToolDecision(ctx.SessionID(), proposal.ID, false, err)
		}
		return nil, err
	}

	if !ok {
		if g.store != nil {
			g.store.LogToolDecision(ctx.SessionID(), proposal.ID, false, nil)
		}
		emitToolDenied(g.emit, proposal.ID, proposal.Name)
		return map[string]any{"error": ErrToolDenied.Error()}, nil
	}

	if g.store != nil {
		g.store.LogToolDecision(ctx.SessionID(), proposal.ID, true, nil)
	}
	emitToolApproved(g.emit, proposal.ID, proposal.Name)
	return nil, nil
}

func (g *ToolGate) AfterToolCallback(ctx adktool.Context, t adktool.Tool, args, result map[string]any, err error) (map[string]any, error) {
	if g.store != nil {
		g.store.LogToolResult(ctx.SessionID(), ctx.FunctionCallID(), t.Name(), result, err)
	}
	emitToolResult(g.emit, ctx.FunctionCallID(), t.Name(), result, err)
	return nil, nil
}

type AlwaysApprove struct{}

func (AlwaysApprove) RequiresApproval(string) bool { return false }

type AllRequireApproval struct{}

func (AllRequireApproval) RequiresApproval(string) bool { return true }

type NamedApprovalPolicy struct {
	Names map[string]bool
}

func (p NamedApprovalPolicy) RequiresApproval(name string) bool {
	return p.Names[name]
}

type AutoApprover struct{}

func (AutoApprover) Approve(_ context.Context, _ ToolProposal) (bool, error) {
	return true, nil
}

type ChannelApprover struct {
	Ask    chan ToolProposal
	Answer chan bool
}

func NewChannelApprover() *ChannelApprover {
	return &ChannelApprover{
		Ask:    make(chan ToolProposal, 1),
		Answer: make(chan bool, 1),
	}
}

func (c *ChannelApprover) Approve(ctx context.Context, proposal ToolProposal) (bool, error) {
	select {
	case c.Ask <- proposal:
	case <-ctx.Done():
		return false, ctx.Err()
	}
	select {
	case ok := <-c.Answer:
		return ok, nil
	case <-ctx.Done():
		return false, ctx.Err()
	}
}

var _ agent.BeforeAgentCallback = nil
