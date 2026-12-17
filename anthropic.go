package tabby

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"
)

type anthropicMessageReq struct {
	Model         string            `json:"model"`
	System        json.RawMessage   `json:"system"`
	Messages      []anthropicMsg    `json:"messages"`
	Tools         []anthropicTool   `json:"tools"`
	MaxTokens     int               `json:"max_tokens"`
	Stream        bool              `json:"stream"`
	Temperature   *float64          `json:"temperature"`
	TopP          *float64          `json:"top_p"`
	TopK          *int              `json:"top_k"`
	StopSequences []string          `json:"stop_sequences"`
	Thinking      *anthropicThink   `json:"thinking"`
}

type anthropicThink struct {
	Type string `json:"type"`
}

type anthropicMsg struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type anthropicBlock struct {
	Type      string          `json:"type"`
	Text      string          `json:"text"`
	Thinking  string          `json:"thinking"`
	ID        string          `json:"id"`
	Name      string          `json:"name"`
	Input     json.RawMessage `json:"input"`
	ToolUseID string          `json:"tool_use_id"`
	Content   json.RawMessage `json:"content"`
	Source    *struct {
		Type      string `json:"type"`
		MediaType string `json:"media_type"`
		Data      string `json:"data"`
	} `json:"source"`
}

type anthropicTool struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	InputSchema any    `json:"input_schema"`
}

func (s *Server) handleAnthropicMessages(w http.ResponseWriter, r *http.Request) {
	var req anthropicMessageReq
	if err := decodeJSONBody(r, &req); err != nil {
		writeAnthropicError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	if len(req.Messages) == 0 {
		writeAnthropicError(w, http.StatusBadRequest, "invalid_request_error", "messages must not be empty")
		return
	}

	loaded, err := s.ensureLoadedForRequest(r.Context(), req.Model)
	if err != nil {
		writeAnthropicError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}

	rawMsgs, rawTools, err := translateAnthropicPayload(req)
	if err != nil {
		writeAnthropicError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}

	var enableThink *bool
	if req.Thinking != nil {
		b := strings.EqualFold(req.Thinking.Type, "enabled") || strings.EqualFold(req.Thinking.Type, "adaptive")
		enableThink = &b
	}

	prompt, images, err := s.renderPrompt(rawMsgs, rawTools, true, false, enableThink)
	if err != nil {
		writeAnthropicError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}

	maxTok := req.MaxTokens
	if maxTok <= 0 {
		maxTok = 1024
	}
	enqReq := EnqueueRequest{
		Prompt:    prompt,
		MaxTokens: maxTok,
		Sampling: map[string]any{
			"temperature":   valOr(req.Temperature, 0.7),
			"top_p":         valOr(req.TopP, 0.95),
			"top_k":         valOr(req.TopK, 0),
			"add_bos_token": false,
		},
		Stop:   req.StopSequences,
		Images: images,
	}

	msgID := fmt.Sprintf("msg_%d", time.Now().UnixNano())
	if !req.Stream {
		out, err := s.executeGeneration(r.Context(), enqReq, true, generationCallbacks{})
		if err != nil {
			writeAnthropicError(w, http.StatusInternalServerError, "api_error", err.Error())
			return
		}
		blocks := buildAnthropicResponseBlocks(out)
		writeJSON(w, http.StatusOK, map[string]any{
			"id":            msgID,
			"type":          "message",
			"role":          "assistant",
			"model":         loaded.ModelName,
			"content":       blocks,
			"stop_reason":   mapAnthropicStopReason(out.FinishReason),
			"stop_sequence": nil,
			"usage": map[string]any{
				"input_tokens":               out.PromptTokens,
				"output_tokens":              out.CompletionTokens,
				"cache_read_input_tokens":    out.CachedTokens,
				"cache_creation_input_tokens": 0,
			},
		})
		return
	}

	flusher, ok := prepareSSE(w)
	if !ok {
		writeAnthropicError(w, http.StatusInternalServerError, "api_error", "streaming unsupported")
		return
	}

	if err := writeAnthropicSSE(w, flusher, "message_start", map[string]any{
		"type": "message_start",
		"message": map[string]any{
			"id":            msgID,
			"type":          "message",
			"role":          "assistant",
			"model":         loaded.ModelName,
			"content":       []any{},
			"stop_reason":   nil,
			"stop_sequence": nil,
			"usage":         map[string]any{"input_tokens": 0, "output_tokens": 0},
		},
	}); err != nil {
		return
	}

	blockIdx := 0
	openKind := "" // "", "thinking", "text", "tool"
	toolToBlock := make(map[int]int)
	closeOpenTextOrThink := func() error {
		if openKind == "thinking" || openKind == "text" {
			err := writeAnthropicSSE(w, flusher, "content_block_stop", map[string]any{
				"type":  "content_block_stop",
				"index": blockIdx,
			})
			blockIdx++
			openKind = ""
			return err
		}
		return nil
	}

	out, err := s.executeGeneration(r.Context(), enqReq, true, generationCallbacks{
		onStreamEvent: func(pev StreamEvent) error {
			switch pev.Kind {
			case EvReasoningDelta:
				if openKind != "thinking" {
					if err := closeOpenTextOrThink(); err != nil {
						return err
					}
					openKind = "thinking"
					if err := writeAnthropicSSE(w, flusher, "content_block_start", map[string]any{
						"type":          "content_block_start",
						"index":         blockIdx,
						"content_block": map[string]any{"type": "thinking", "thinking": ""},
					}); err != nil {
						return err
					}
				}
				return writeAnthropicSSE(w, flusher, "content_block_delta", map[string]any{
					"type":  "content_block_delta",
					"index": blockIdx,
					"delta": map[string]any{"type": "thinking_delta", "thinking": pev.Text},
				})

			case EvTextDelta:
				if openKind != "text" {
					if err := closeOpenTextOrThink(); err != nil {
						return err
					}
					openKind = "text"
					if err := writeAnthropicSSE(w, flusher, "content_block_start", map[string]any{
						"type":          "content_block_start",
						"index":         blockIdx,
						"content_block": map[string]any{"type": "text", "text": ""},
					}); err != nil {
						return err
					}
				}
				return writeAnthropicSSE(w, flusher, "content_block_delta", map[string]any{
					"type":  "content_block_delta",
					"index": blockIdx,
					"delta": map[string]any{"type": "text_delta", "text": pev.Text},
				})

			case EvToolStart:
				if err := closeOpenTextOrThink(); err != nil {
					return err
				}
				cur := blockIdx
				toolToBlock[pev.Index] = cur
				blockIdx++
				return writeAnthropicSSE(w, flusher, "content_block_start", map[string]any{
					"type":  "content_block_start",
					"index": cur,
					"content_block": map[string]any{
						"type":  "tool_use",
						"id":    pev.ID,
						"name":  pev.Name,
						"input": map[string]any{},
					},
				})

			case EvToolArgDelta:
				cur, ok := toolToBlock[pev.Index]
				if !ok {
					return nil
				}
				return writeAnthropicSSE(w, flusher, "content_block_delta", map[string]any{
					"type":  "content_block_delta",
					"index": cur,
					"delta": map[string]any{"type": "input_json_delta", "partial_json": pev.Text},
				})

			case EvToolEnd:
				cur, ok := toolToBlock[pev.Index]
				if !ok {
					return nil
				}
				return writeAnthropicSSE(w, flusher, "content_block_stop", map[string]any{
					"type":  "content_block_stop",
					"index": cur,
				})
			}
			return nil
		},
	})
	if err != nil {
		if wErr := writeAnthropicSSE(w, flusher, "error", map[string]any{
			"type":  "error",
			"error": map[string]any{"type": "api_error", "message": err.Error()},
		}); wErr != nil {
			return
		}
		return
	}

	if err := closeOpenTextOrThink(); err != nil {
		return
	}
	if err := writeAnthropicSSE(w, flusher, "message_delta", map[string]any{
		"type": "message_delta",
		"delta": map[string]any{
			"stop_reason":   mapAnthropicStopReason(out.FinishReason),
			"stop_sequence": nil,
		},
		"usage": map[string]any{
			"output_tokens": out.CompletionTokens,
		},
	}); err != nil {
		return
	}
	if err := writeAnthropicSSE(w, flusher, "message_stop", map[string]any{"type": "message_stop"}); err != nil {
		return
	}
}

func translateAnthropicPayload(req anthropicMessageReq) (json.RawMessage, json.RawMessage, error) {
	var outMsgs []map[string]any
	if sys := extractAnthropicSystem(req.System); sys != "" {
		outMsgs = append(outMsgs, map[string]any{
			"role":    "system",
			"content": sys,
		})
	}

	for _, msg := range req.Messages {
		var strContent string
		if err := json.Unmarshal(msg.Content, &strContent); err == nil {
			outMsgs = append(outMsgs, map[string]any{
				"role":    msg.Role,
				"content": strContent,
			})
			continue
		}

		var blocks []anthropicBlock
		if err := json.Unmarshal(msg.Content, &blocks); err != nil {
			return nil, nil, fmt.Errorf("invalid anthropic message content: %w", err)
		}

		var parts []map[string]any
		var textParts []string
		var reasoningParts []string
		var toolCalls []map[string]any
		hasImage := false

		for _, blk := range blocks {
			switch blk.Type {
			case "text":
				textParts = append(textParts, blk.Text)
				parts = append(parts, map[string]any{"type": "text", "text": blk.Text})
			case "thinking":
				reasoningParts = append(reasoningParts, blk.Thinking)
			case "image":
				if blk.Source != nil && blk.Source.Data != "" {
					mediaType := blk.Source.MediaType
					if mediaType == "" {
						mediaType = "image/png"
					}
					dataURL := fmt.Sprintf("data:%s;base64,%s", mediaType, blk.Source.Data)
					parts = append(parts, map[string]any{
						"type":      "image_url",
						"image_url": map[string]any{"url": dataURL},
					})
					hasImage = true
				}
			case "tool_use":
				argsStr := "{}"
				if len(blk.Input) > 0 {
					argsStr = string(blk.Input)
				}
				toolCalls = append(toolCalls, map[string]any{
					"id":   blk.ID,
					"type": "function",
					"function": map[string]any{
						"name":      blk.Name,
						"arguments": argsStr,
					},
				})
			case "tool_result":
				resultText := extractAnthropicToolResult(blk.Content)
				outMsgs = append(outMsgs, map[string]any{
					"role":         "tool",
					"tool_call_id": blk.ToolUseID,
					"content":      resultText,
				})
			}
		}

		if len(textParts) > 0 || len(reasoningParts) > 0 || len(toolCalls) > 0 || hasImage {
			m := map[string]any{"role": msg.Role}
			if hasImage {
				m["content"] = parts
			} else {
				m["content"] = strings.Join(textParts, "")
			}
			if len(reasoningParts) > 0 {
				m["reasoning_content"] = strings.Join(reasoningParts, "")
			}
			if len(toolCalls) > 0 {
				m["tool_calls"] = toolCalls
			}
			outMsgs = append(outMsgs, m)
		}
	}

	rawMsgs, err := json.Marshal(outMsgs)
	if err != nil {
		return nil, nil, err
	}

	var rawTools json.RawMessage
	if len(req.Tools) > 0 {
		oaiTools := make([]map[string]any, len(req.Tools))
		for i, t := range req.Tools {
			oaiTools[i] = map[string]any{
				"type": "function",
				"function": map[string]any{
					"name":        t.Name,
					"description": t.Description,
					"parameters":  t.InputSchema,
				},
			}
		}
		rawTools, err = json.Marshal(oaiTools)
		if err != nil {
			return nil, nil, err
		}
	}
	return rawMsgs, rawTools, nil
}

func extractAnthropicSystem(raw json.RawMessage) string {
	if len(raw) == 0 || string(raw) == "null" {
		return ""
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s
	}
	var blocks []anthropicBlock
	if err := json.Unmarshal(raw, &blocks); err == nil {
		var parts []string
		for _, b := range blocks {
			if b.Type == "text" && b.Text != "" {
				parts = append(parts, b.Text)
			}
		}
		return strings.Join(parts, "\n")
	}
	return ""
}

func extractAnthropicToolResult(raw json.RawMessage) string {
	if len(raw) == 0 || string(raw) == "null" {
		return ""
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s
	}
	var blocks []anthropicBlock
	if err := json.Unmarshal(raw, &blocks); err == nil {
		var parts []string
		for _, b := range blocks {
			if b.Type == "text" {
				parts = append(parts, b.Text)
			}
		}
		return strings.Join(parts, "\n")
	}
	return string(raw)
}

func buildAnthropicResponseBlocks(out generationOutcome) []map[string]any {
	var blocks []map[string]any
	if out.Reasoning != "" {
		blocks = append(blocks, map[string]any{
			"type":     "thinking",
			"thinking": out.Reasoning,
		})
	}
	if out.Content != "" || len(out.ToolCalls) == 0 && out.Reasoning == "" {
		blocks = append(blocks, map[string]any{
			"type": "text",
			"text": out.Content,
		})
	}
	for _, tc := range out.ToolCalls {
		var inputObj any
		if err := json.Unmarshal([]byte(tc.Arguments.String()), &inputObj); err != nil {
			inputObj = map[string]any{}
		}
		blocks = append(blocks, map[string]any{
			"type":  "tool_use",
			"id":    tc.ID,
			"name":  tc.Name,
			"input": inputObj,
		})
	}
	return blocks
}

func mapAnthropicStopReason(finish string) string {
	switch finish {
	case "tool_calls":
		return "tool_use"
	case "length":
		return "max_tokens"
	default:
		return "end_turn"
	}
}

func writeAnthropicSSE(w http.ResponseWriter, flusher http.Flusher, event string, payload any) error {
	b, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, b); err != nil {
		return err
	}
	flusher.Flush()
	return nil
}

func writeAnthropicError(w http.ResponseWriter, status int, errType, msg string) {
	writeJSON(w, status, map[string]any{
		"type": "error",
		"error": map[string]any{
			"type":    errType,
			"message": msg,
		},
	})
}
