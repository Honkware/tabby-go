package tabby

import (
	"encoding/json"
	"strings"
	"testing"
)

type parsedResult struct {
	text      strings.Builder
	reasoning strings.Builder
	calls     map[int]struct {
		id   string
		name string
		args strings.Builder
	}
	ended map[int]bool
}

func runStreamChunked(t *testing.T, input string, startsInThinking bool, chunkSize int) parsedResult {
	t.Helper()
	p := NewToolStreamParser(startsInThinking)
	res := parsedResult{
		calls: make(map[int]struct {
			id   string
			name string
			args strings.Builder
		}),
		ended: make(map[int]bool),
	}
	apply := func(evs []StreamEvent) {
		for _, ev := range evs {
			switch ev.Kind {
			case EvTextDelta:
				res.text.WriteString(ev.Text)
			case EvReasoningDelta:
				res.reasoning.WriteString(ev.Text)
			case EvToolStart:
				c := res.calls[ev.Index]
				c.id = ev.ID
				c.name = ev.Name
				res.calls[ev.Index] = c
			case EvToolArgDelta:
				c := res.calls[ev.Index]
				c.args.WriteString(ev.Text)
				res.calls[ev.Index] = c
			case EvToolEnd:
				res.ended[ev.Index] = true
			}
		}
	}
	for i := 0; i < len(input); i += chunkSize {
		end := i + chunkSize
		if end > len(input) {
			end = len(input)
		}
		apply(p.Push(input[i:end]))
	}
	apply(p.Finish())
	return res
}

func TestStreamParserAllToolAndThinkingFamilies(t *testing.T) {
	cases := []struct {
		name             string
		input            string
		startsInThinking bool
		wantReason       string
		wantText         string
		wantToolName     string
		wantArgKey       string
	}{
		{
			name:         "qwen3_json",
			input:        "<think>step1</think>Answer:<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Austin\"}}\n</tool_call>",
			wantReason:   "step1",
			wantText:     "Answer:",
			wantToolName: "get_weather",
			wantArgKey:   "city",
		},
		{
			name:             "qwen4_xml_open_thinking",
			input:            "hmm</think><tool_call>\n<function=search>\n<parameter=query>\ngo modules\n</parameter>\n</function>\n</tool_call>",
			startsInThinking: true,
			wantReason:       "hmm",
			wantToolName:     "search",
			wantArgKey:       "query",
		},
		{
			name:         "glm_args",
			input:        "<tool_call>lookup<arg_key>id</arg_key><arg_value>42</arg_value></tool_call>",
			wantToolName: "lookup",
			wantArgKey:   "id",
		},
		{
			name:         "deepseek_dsml",
			input:        "<\uff5cDSML\uff5cfunction_calls><\uff5cDSML\uff5cinvoke name=\"calc\"><\uff5cDSML\uff5cparameter name=\"expr\">1+1</\uff5cDSML\uff5cparameter></\uff5cDSML\uff5cinvoke></\uff5cDSML\uff5cfunction_calls>",
			wantToolName: "calc",
			wantArgKey:   "expr",
		},
		{
			name:         "gemma4_channel_and_call",
			input:        "<|channel>thought\ncheck<channel|><|call:ping{host:<|\"|>example.com<|\"|>,port:443}|>",
			wantReason:   "check",
			wantToolName: "ping",
			wantArgKey:   "host",
		},
		{
			name:         "mistral_tool_calls",
			input:        `[TOOL_CALLS][{"name":"weather","arguments":{"city":"Tokyo"}}]`,
			wantToolName: "weather",
			wantArgKey:   "city",
		},
		{
			name:         "llama3_python_tag",
			input:        `<|python_tag|>{"name": "eval", "parameters": {"code": "2+2"}}<|eom_id|>`,
			wantToolName: "eval",
			wantArgKey:   "code",
		},
		{
			name:         "kimi_section",
			input:        `<|tool_calls_section_begin|><|tool_call_begin|>functions.fetch:0<|tool_call_argument_begin|>{"url":"https://x.dev"}<|tool_call_end|><|tool_calls_section_end|>`,
			wantToolName: "fetch",
			wantArgKey:   "url",
		},
	}

	for _, tc := range cases {
		for _, step := range []int{1, 3, 17} {
			res := runStreamChunked(t, tc.input, tc.startsInThinking, step)
			if res.reasoning.String() != tc.wantReason {
				t.Fatalf("%s chunk=%d reasoning=%q want=%q", tc.name, step, res.reasoning.String(), tc.wantReason)
			}
			if res.text.String() != tc.wantText {
				t.Fatalf("%s chunk=%d text=%q want=%q", tc.name, step, res.text.String(), tc.wantText)
			}
			if len(res.calls) != 1 || !res.ended[0] {
				t.Fatalf("%s chunk=%d calls=%+v ended=%+v", tc.name, step, res.calls, res.ended)
			}
			call := res.calls[0]
			if call.name != tc.wantToolName {
				t.Fatalf("%s chunk=%d name=%q want=%q", tc.name, step, call.name, tc.wantToolName)
			}
			var decoded map[string]any
			if err := json.Unmarshal([]byte(call.args.String()), &decoded); err != nil {
				t.Fatalf("%s chunk=%d invalid args json %q: %v", tc.name, step, call.args.String(), err)
			}
			if _, ok := decoded[tc.wantArgKey]; !ok {
				t.Fatalf("%s chunk=%d missing key %q in %v", tc.name, step, tc.wantArgKey, decoded)
			}
		}
	}
}
