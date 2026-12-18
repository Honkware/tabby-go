package tabby

import (
	"encoding/json"
	"fmt"
	"strings"
	"unicode/utf8"
)

// StreamEventKind identifies a parsed incremental response event.
type StreamEventKind uint8

const (
	EvTextDelta StreamEventKind = iota
	EvReasoningDelta
	EvToolStart
	EvToolArgDelta
	EvToolEnd
)

// StreamEvent is one normalized emission from [ToolStreamParser].
type StreamEvent struct {
	Kind  StreamEventKind
	Text  string
	Index int
	ID    string
	Name  string
}

type parserMode uint8

const (
	modeText parserMode = iota
	modeThink
	modeToolCall
	modeToolJSON
	modeXMLFunc
	modeXMLParam
	modeGLMFunc
	modeGLMKey
	modeGLMWaitVal
	modeGLMVal
	modeDSMLCalls
	modeDSMLInvoke
	modeDSMLParam
	modeGemmaCall
	modePythonTag
	modeKimiSection
	modeKimiCallID
	modeKimiCallArgs
)

type gemmaState struct {
	containers []byte
	inGemmaStr bool
	inJSONStr  bool
	escaped    bool
	expectKey  bool
	keyBuf     string
	valBuf     string
}

type activeCall struct {
	index             int
	wrapped           bool
	paramCount        int
	typedJSON         bool
	stripLeadingNL    bool
	stripTrailingNL   bool
	pendingCR         bool
	pendingTrailingNL string
	bufferedVal       string
}

// ToolStreamParser incrementally extracts reasoning and tool-call events
// across Qwen3/4, DeepSeek V3/DSML, GLM-4.5, Gemma 4, Llama 3, Mistral, and Kimi.
type ToolStreamParser struct {
	mode            parserMode
	wrappedToolJSON bool
	xmlWrapped      bool
	thinkCloseTag   string
	buf             string
	nextIndex       int
	active          *activeCall
	pendingKey      string
	gemma           *gemmaState
}

// NewToolStreamParser initializes a parser in text or open-thinking mode.
func NewToolStreamParser(startsInThinking bool) *ToolStreamParser {
	m := modeText
	closeTag := "</think>"
	if startsInThinking {
		m = modeThink
		closeTag = "</think>"
	}
	return &ToolStreamParser{
		mode:          m,
		thinkCloseTag: closeTag,
	}
}

// InThinking reports whether the parser is currently inside a reasoning block.
func (p *ToolStreamParser) InThinking() bool {
	return p.mode == modeThink
}

// Push feeds a decoded token/text chunk and returns all newly completed events.
func (p *ToolStreamParser) Push(chunk string) []StreamEvent {
	p.buf += chunk
	var events []StreamEvent
	for p.step(&events) {
	}
	return events
}

// Finish flushes any buffered tail at end-of-stream and closes open tool calls.
func (p *ToolStreamParser) Finish() []StreamEvent {
	var events []StreamEvent
	switch p.mode {
	case modeText:
		if p.buf != "" {
			events = append(events, StreamEvent{Kind: EvTextDelta, Text: p.buf})
			p.buf = ""
		}
	case modeThink:
		if p.buf != "" {
			events = append(events, StreamEvent{Kind: EvReasoningDelta, Text: p.buf})
			p.buf = ""
		}
	case modeToolJSON, modePythonTag:
		trimmed := strings.TrimSpace(stripStrayThinkTags(p.buf))
		p.buf = ""
		if trimmed != "" {
			p.emitJSONPayload(trimmed, &events)
		}
	case modeXMLParam, modeGLMVal, modeDSMLParam:
		tail := p.buf
		p.buf = ""
		p.emitParamFragment(tail, &events)
		p.closeParam(false, &events)
		p.closeCall(&events)
	case modeXMLFunc, modeGLMFunc, modeGLMKey, modeGLMWaitVal, modeDSMLInvoke, modeKimiCallID, modeKimiCallArgs:
		p.buf = ""
		p.pendingKey = ""
		p.closeCall(&events)
	case modeGemmaCall:
		if p.gemma != nil && (p.gemma.inGemmaStr || p.gemma.inJSONStr) {
			p.emitArgDelta(escapeJSONInner(p.buf)+`"`, &events)
		} else {
			p.flushGemmaScalar(&events)
		}
		p.buf = ""
		p.gemma = nil
		p.closeCall(&events)
	default:
		p.buf = ""
	}
	p.mode = modeText
	return events
}

func (p *ToolStreamParser) step(events *[]StreamEvent) bool {
	switch p.mode {
	case modeText:
		return p.stepText(events)
	case modeThink:
		return p.stepThink(events)
	case modeToolCall:
		return p.stepToolCall(events)
	case modeToolJSON:
		return p.stepToolJSON(events)
	case modeXMLFunc:
		return p.stepXMLFunc(events)
	case modeXMLParam:
		return p.stepDelimitedParam([]string{"</parameter>"}, modeXMLFunc, events)
	case modeGLMFunc:
		return p.stepGLMFunc(events)
	case modeGLMKey:
		return p.stepGLMKey()
	case modeGLMWaitVal:
		return p.stepGLMWaitVal(events)
	case modeGLMVal:
		return p.stepDelimitedParam([]string{"</arg_value>"}, modeGLMFunc, events)
	case modeDSMLCalls:
		return p.stepDSMLCalls(events)
	case modeDSMLInvoke:
		return p.stepDSMLInvoke(events)
	case modeDSMLParam:
		return p.stepDelimitedParam([]string{"</\uff5cDSML\uff5cparameter>", "</|DSML|parameter>"}, modeDSMLInvoke, events)
	case modeGemmaCall:
		return p.stepGemma(events)
	case modePythonTag:
		return p.stepPythonTag(events)
	case modeKimiSection:
		return p.stepKimiSection(events)
	case modeKimiCallID:
		return p.stepKimiCallID(events)
	case modeKimiCallArgs:
		return p.stepKimiCallArgs(events)
	}
	return false
}

var thinkOpenTags = [][2]string{
	{"<think>", "</think>"},
	{"<thought>", "</thought>"},
	{"<|thought|>", "<|/thought|>"},
	{"<|channel>thought\n", "<channel|>"},
}

var strayThinkTags = []string{
	"<think>", "</think>",
	"<thought>", "</thought>",
	"<|thought|>", "<|/thought|>",
	"<|channel>thought\n", "<channel|>",
}

var textHoldbackPatterns = []string{
	"<think>", "</think>",
	"<thought>", "</thought>",
	"<|thought|>", "<|/thought|>",
	"<|channel>thought\n", "<channel|>",
	"<tool_call>", "<function=", "<|call:",
	"<\uff5cDSML\uff5cfunction_calls>", "<|DSML|function_calls>",
	"[TOOL_CALLS]", "<|python_tag|>", "<|tool_calls_section_begin|>",
}

func (p *ToolStreamParser) stepText(events *[]StreamEvent) bool {
	if strings.IndexByte(p.buf, '<') < 0 && strings.IndexByte(p.buf, '[') < 0 {
		*events = append(*events, StreamEvent{Kind: EvTextDelta, Text: p.buf})
		p.buf = ""
		return false
	}
	bestIdx := -1
	bestLen := 0
	nextMode := modeText
	nextClose := ""
	needExtra := ""

	consider := func(pat string, m parserMode, closeTag, extra string) {
		idx := strings.Index(p.buf, pat)
		if idx >= 0 && (bestIdx < 0 || idx < bestIdx) {
			bestIdx = idx
			bestLen = len(pat)
			nextMode = m
			nextClose = closeTag
			needExtra = extra
		}
	}

	for _, pair := range thinkOpenTags {
		consider(pair[0], modeThink, pair[1], "")
		consider(pair[1], modeText, "", "")
	}
	consider("<tool_call>", modeToolCall, "", "")
	consider("<function=", modeXMLFunc, "", "xml")
	consider("<|call:", modeGemmaCall, "", "gemma")
	consider("<\uff5cDSML\uff5cfunction_calls>", modeDSMLCalls, "", "")
	consider("<|DSML|function_calls>", modeDSMLCalls, "", "")
	consider("[TOOL_CALLS]", modeToolJSON, "", "barejson")
	consider("<|python_tag|>", modePythonTag, "", "")
	consider("<|tool_calls_section_begin|>", modeKimiSection, "", "")

	if bestIdx >= 0 {
		if bestIdx > 0 {
			*events = append(*events, StreamEvent{Kind: EvTextDelta, Text: p.buf[:bestIdx]})
			p.buf = p.buf[bestIdx:]
			return true
		}
		if needExtra == "xml" {
			gt := strings.IndexByte(p.buf[bestLen:], '>')
			if gt < 0 {
				return false
			}
			name := strings.TrimSpace(p.buf[bestLen : bestLen+gt])
			p.buf = p.buf[bestLen+gt+1:]
			p.xmlWrapped = false
			p.beginCall("", name, false, true, events)
			p.mode = modeXMLFunc
			return true
		}
		if needExtra == "gemma" {
			brace := strings.IndexByte(p.buf[bestLen:], '{')
			if brace < 0 {
				return false
			}
			name := strings.TrimSpace(p.buf[bestLen : bestLen+brace])
			p.buf = p.buf[bestLen+brace+1:]
			p.beginCall("", name, false, false, events)
			p.gemma = &gemmaState{expectKey: true}
			p.mode = modeGemmaCall
			return true
		}
		p.buf = p.buf[bestLen:]
		p.wrappedToolJSON = needExtra != "barejson"
		p.mode = nextMode
		if nextClose != "" {
			p.thinkCloseTag = nextClose
		}
		return true
	}

	hold := holdbackSuffixLen(p.buf, textHoldbackPatterns)
	safe := len(p.buf) - hold
	if safe > 0 {
		*events = append(*events, StreamEvent{Kind: EvTextDelta, Text: p.buf[:safe]})
		p.buf = p.buf[safe:]
	}
	return false
}

func (p *ToolStreamParser) stepThink(events *[]StreamEvent) bool {
	if strings.IndexByte(p.buf, '<') < 0 && (p.thinkCloseTag == "" || p.thinkCloseTag[0] == '<') {
		*events = append(*events, StreamEvent{Kind: EvReasoningDelta, Text: p.buf})
		p.buf = ""
		return false
	}
	bestIdx := -1
	bestLen := 0
	for _, pat := range []string{p.thinkCloseTag, "</think>", "</thought>", "<|/thought|>", "<channel|>"} {
		if pat == "" {
			continue
		}
		if idx := strings.Index(p.buf, pat); idx >= 0 && (bestIdx < 0 || idx < bestIdx) {
			bestIdx = idx
			bestLen = len(pat)
		}
	}
	if bestIdx >= 0 {
		if bestIdx > 0 {
			*events = append(*events, StreamEvent{Kind: EvReasoningDelta, Text: p.buf[:bestIdx]})
		}
		p.buf = p.buf[bestIdx+bestLen:]
		p.mode = modeText
		return true
	}
	hold := holdbackSuffixLen(p.buf, []string{"</think>", "</thought>", "<|/thought|>", "<channel|>"})
	safe := len(p.buf) - hold
	if safe > 0 {
		*events = append(*events, StreamEvent{Kind: EvReasoningDelta, Text: p.buf[:safe]})
		p.buf = p.buf[safe:]
	}
	return false
}

func (p *ToolStreamParser) stepToolCall(events *[]StreamEvent) bool {
	trimmed := strings.TrimLeft(p.buf, " \t\r\n")
	if trimmed == "" {
		return false
	}
	p.buf = trimmed

	if strings.HasPrefix(p.buf, "</tool_call>") {
		p.buf = p.buf[len("</tool_call>"):]
		p.mode = modeText
		return true
	}
	if p.buf[0] == '{' || p.buf[0] == '[' {
		p.wrappedToolJSON = true
		p.mode = modeToolJSON
		return true
	}
	if strings.HasPrefix(p.buf, "<function=") {
		gt := strings.IndexByte(p.buf[len("<function="):], '>')
		if gt < 0 {
			return false
		}
		name := strings.TrimSpace(p.buf[len("<function=") : len("<function=")+gt])
		p.buf = p.buf[len("<function=")+gt+1:]
		p.xmlWrapped = true
		p.beginCall("", name, false, true, events)
		p.mode = modeXMLFunc
		return true
	}
	if strings.HasPrefix("<function=", p.buf) || strings.HasPrefix("</tool_call>", p.buf) {
		return false
	}

	// GLM format: function name immediately followed by <arg_key> or </tool_call>.
	keyIdx := strings.Index(p.buf, "<arg_key>")
	closeIdx := strings.Index(p.buf, "</tool_call>")
	if keyIdx >= 0 && (closeIdx < 0 || keyIdx < closeIdx) {
		name := strings.TrimSpace(p.buf[:keyIdx])
		p.buf = p.buf[keyIdx+len("<arg_key>"):]
		p.beginCall("", name, true, false, events)
		p.mode = modeGLMKey
		return true
	}
	if closeIdx >= 0 {
		name := strings.TrimSpace(p.buf[:closeIdx])
		p.buf = p.buf[closeIdx+len("</tool_call>"):]
		if name != "" {
			p.beginCall("", name, true, false, events)
			p.closeCall(events)
		}
		p.mode = modeText
		return true
	}
	return false
}

func (p *ToolStreamParser) stepToolJSON(events *[]StreamEvent) bool {
	if endIdx := strings.Index(p.buf, "</tool_call>"); endIdx >= 0 {
		raw := strings.TrimSpace(stripStrayThinkTags(p.buf[:endIdx]))
		p.buf = p.buf[endIdx+len("</tool_call>"):]
		if raw != "" {
			p.emitJSONPayload(raw, events)
		}
		p.wrappedToolJSON = false
		p.mode = modeText
		return true
	}
	trimmed := strings.TrimLeft(p.buf, " \t\r\n")
	if p.wrappedToolJSON {
		if trimmed == "" || strings.HasPrefix("</tool_call>", trimmed) {
			return false
		}
		if endPos, ok := scanBalancedJSONEnd(trimmed); ok {
			raw := trimmed[:endPos]
			p.buf = trimmed[endPos:]
			p.emitJSONPayload(raw, events)
			return true
		}
		return false
	}
	if endPos, ok := scanBalancedJSONEnd(trimmed); ok {
		raw := trimmed[:endPos]
		p.buf = trimmed[endPos:]
		p.emitJSONPayload(raw, events)
		p.mode = modeText
		return true
	}
	return false
}

func (p *ToolStreamParser) stepPythonTag(events *[]StreamEvent) bool {
	for _, stopTag := range []string{"<|eom_id|>", "<|eot_id|>"} {
		if idx := strings.Index(p.buf, stopTag); idx >= 0 {
			raw := strings.TrimSpace(p.buf[:idx])
			p.buf = p.buf[idx+len(stopTag):]
			if raw != "" {
				p.emitJSONPayload(raw, events)
			}
			p.mode = modeText
			return true
		}
	}
	trimmed := strings.TrimLeft(p.buf, " \t\r\n;")
	if endPos, ok := scanBalancedJSONEnd(trimmed); ok {
		raw := trimmed[:endPos]
		p.buf = trimmed[endPos:]
		p.emitJSONPayload(raw, events)
		return true
	}
	if trimmed == "" || trimmed[0] == '{' || trimmed[0] == '[' ||
		strings.HasPrefix("<|eom_id|>", trimmed) || strings.HasPrefix("<|eot_id|>", trimmed) {
		return false
	}
	p.mode = modeText
	return true
}

func (p *ToolStreamParser) stepXMLFunc(events *[]StreamEvent) bool {
	trimmed := strings.TrimLeft(p.buf, " \t\r\n")
	if trimmed == "" {
		return false
	}
	p.buf = trimmed
	if strings.HasPrefix(p.buf, "</function>") {
		p.buf = p.buf[len("</function>"):]
		p.closeCall(events)
		if p.xmlWrapped {
			p.mode = modeToolCall
		} else {
			p.mode = modeText
		}
		return true
	}
	if strings.HasPrefix(p.buf, "</tool_call>") {
		p.buf = p.buf[len("</tool_call>"):]
		p.closeCall(events)
		p.mode = modeText
		return true
	}
	if strings.HasPrefix(p.buf, "<parameter=") {
		gt := strings.IndexByte(p.buf[len("<parameter="):], '>')
		if gt < 0 {
			return false
		}
		key := strings.TrimSpace(p.buf[len("<parameter=") : len("<parameter=")+gt])
		p.buf = p.buf[len("<parameter=")+gt+1:]
		p.startParam(key, events)
		p.mode = modeXMLParam
		return true
	}
	return false
}

func (p *ToolStreamParser) stepGLMFunc(events *[]StreamEvent) bool {
	trimmed := strings.TrimLeft(p.buf, " \t\r\n")
	if trimmed == "" {
		return false
	}
	p.buf = trimmed
	if strings.HasPrefix(p.buf, "</tool_call>") {
		p.buf = p.buf[len("</tool_call>"):]
		p.closeCall(events)
		p.mode = modeText
		return true
	}
	if strings.HasPrefix(p.buf, "<arg_key>") {
		p.buf = p.buf[len("<arg_key>"):]
		p.mode = modeGLMKey
		return true
	}
	return false
}

func (p *ToolStreamParser) stepGLMKey() bool {
	end := strings.Index(p.buf, "</arg_key>")
	if end < 0 {
		return false
	}
	p.pendingKey = strings.TrimSpace(p.buf[:end])
	p.buf = p.buf[end+len("</arg_key>"):]
	p.mode = modeGLMWaitVal
	return true
}

func (p *ToolStreamParser) stepGLMWaitVal(events *[]StreamEvent) bool {
	trimmed := strings.TrimLeft(p.buf, " \t\r\n")
	if trimmed == "" {
		return false
	}
	p.buf = trimmed
	if strings.HasPrefix(p.buf, "<arg_value>") {
		p.buf = p.buf[len("<arg_value>"):]
		p.startParam(p.pendingKey, events)
		p.pendingKey = ""
		p.mode = modeGLMVal
		return true
	}
	return false
}

func (p *ToolStreamParser) stepDSMLCalls(events *[]StreamEvent) bool {
	trimmed := strings.TrimLeft(p.buf, " \t\r\n")
	if trimmed == "" {
		return false
	}
	p.buf = trimmed
	for _, pat := range []string{"</\uff5cDSML\uff5cfunction_calls>", "</|DSML|function_calls>"} {
		if strings.HasPrefix(p.buf, pat) {
			p.buf = p.buf[len(pat):]
			p.mode = modeText
			return true
		}
	}
	for _, openPat := range []string{"<\uff5cDSML\uff5cinvoke", "<|DSML|invoke"} {
		if strings.HasPrefix(p.buf, openPat) {
			gt := strings.IndexByte(p.buf[len(openPat):], '>')
			if gt < 0 {
				return false
			}
			attrText := p.buf[len(openPat) : len(openPat)+gt]
			p.buf = p.buf[len(openPat)+gt+1:]
			p.beginCall("", extractXMLAttr(attrText, "name"), false, false, events)
			p.mode = modeDSMLInvoke
			return true
		}
	}
	return false
}

func (p *ToolStreamParser) stepDSMLInvoke(events *[]StreamEvent) bool {
	trimmed := strings.TrimLeft(p.buf, " \t\r\n")
	if trimmed == "" {
		return false
	}
	p.buf = trimmed
	for _, closePat := range []string{"</\uff5cDSML\uff5cinvoke>", "</|DSML|invoke>"} {
		if strings.HasPrefix(p.buf, closePat) {
			p.buf = p.buf[len(closePat):]
			p.closeCall(events)
			p.mode = modeDSMLCalls
			return true
		}
	}
	for _, openPat := range []string{"<\uff5cDSML\uff5cparameter", "<|DSML|parameter"} {
		if strings.HasPrefix(p.buf, openPat) {
			gt := strings.IndexByte(p.buf[len(openPat):], '>')
			if gt < 0 {
				return false
			}
			attrText := p.buf[len(openPat) : len(openPat)+gt]
			p.buf = p.buf[len(openPat)+gt+1:]
			key := extractXMLAttr(attrText, "name")
			p.startParam(key, events)
			p.mode = modeDSMLParam
			return true
		}
	}
	return false
}

func (p *ToolStreamParser) stepDelimitedParam(closeTags []string, backMode parserMode, events *[]StreamEvent) bool {
	bestIdx := -1
	bestLen := 0
	for _, pat := range closeTags {
		if idx := strings.Index(p.buf, pat); idx >= 0 && (bestIdx < 0 || idx < bestIdx) {
			bestIdx = idx
			bestLen = len(pat)
		}
	}
	if bestIdx >= 0 {
		frag := p.buf[:bestIdx]
		p.buf = p.buf[bestIdx+bestLen:]
		p.emitParamFragment(frag, events)
		p.closeParam(true, events)
		p.mode = backMode
		return true
	}
	hold := holdbackSuffixLen(p.buf, closeTags)
	safe := len(p.buf) - hold
	if safe > 0 {
		frag := p.buf[:safe]
		p.buf = p.buf[safe:]
		p.emitParamFragment(frag, events)
	}
	return false
}

func (p *ToolStreamParser) stepKimiSection(events *[]StreamEvent) bool {
	trimmed := strings.TrimLeft(p.buf, " \t\r\n")
	if trimmed == "" {
		return false
	}
	p.buf = trimmed
	if strings.HasPrefix(p.buf, "<|tool_calls_section_end|>") {
		p.buf = p.buf[len("<|tool_calls_section_end|>"):]
		p.mode = modeText
		return true
	}
	if strings.HasPrefix(p.buf, "<|tool_call_begin|>") {
		p.buf = p.buf[len("<|tool_call_begin|>"):]
		p.mode = modeKimiCallID
		return true
	}
	return false
}

func (p *ToolStreamParser) stepKimiCallID(events *[]StreamEvent) bool {
	idx := strings.Index(p.buf, "<|tool_call_argument_begin|>")
	if idx < 0 {
		return false
	}
	rawID := strings.TrimSpace(p.buf[:idx])
	p.buf = p.buf[idx+len("<|tool_call_argument_begin|>"):]
	name := kimiToolNameFromID(rawID)
	p.beginCall(rawID, name, false, false, events)
	p.mode = modeKimiCallArgs
	return true
}

func (p *ToolStreamParser) stepKimiCallArgs(events *[]StreamEvent) bool {
	idx := strings.Index(p.buf, "<|tool_call_end|>")
	if idx < 0 {
		return false
	}
	argsJSON := strings.TrimSpace(p.buf[:idx])
	p.buf = p.buf[idx+len("<|tool_call_end|>"):]
	if argsJSON == "" {
		argsJSON = "{}"
	}
	p.emitArgDelta(argsJSON, events)
	if p.active != nil {
		*events = append(*events, StreamEvent{Kind: EvToolEnd, Index: p.active.index})
		p.active = nil
	}
	p.mode = modeKimiSection
	return true
}

func kimiToolNameFromID(rawID string) string {
	name := rawID
	if dot := strings.IndexByte(name, '.'); dot >= 0 {
		name = name[dot+1:]
	}
	if colon := strings.LastIndexByte(name, ':'); colon >= 0 {
		name = name[:colon]
	}
	return strings.TrimSpace(name)
}

func (p *ToolStreamParser) stepGemma(events *[]StreamEvent) bool {
	if p.gemma == nil || p.buf == "" {
		return false
	}
	g := p.gemma

	for len(p.buf) > 0 {
		if g.inGemmaStr {
			if idx := strings.Index(p.buf, "<|\"|>"); idx >= 0 {
				if idx > 0 {
					p.emitArgDelta(escapeJSONInner(p.buf[:idx]), events)
				}
				p.emitArgDelta(`"`, events)
				p.buf = p.buf[idx+len("<|\"|>"):]
				g.inGemmaStr = false
				continue
			}
			hold := holdbackSuffixLen(p.buf, []string{"<|\"|>"})
			safe := len(p.buf) - hold
			if safe > 0 {
				p.emitArgDelta(escapeJSONInner(p.buf[:safe]), events)
				p.buf = p.buf[safe:]
			}
			return false
		}

		if g.inJSONStr {
			emitUntil := len(p.buf)
			closed := false
			for i := 0; i < len(p.buf); i++ {
				ch := p.buf[i]
				if g.escaped {
					g.escaped = false
					continue
				}
				if ch == '\\' {
					g.escaped = true
					continue
				}
				if ch == '"' {
					emitUntil = i + 1
					closed = true
					g.inJSONStr = false
					break
				}
			}
			if emitUntil > 0 {
				p.emitArgDelta(p.buf[:emitUntil], events)
				p.buf = p.buf[emitUntil:]
			}
			if !closed {
				return false
			}
			continue
		}

		if strings.HasPrefix(p.buf, "}|>") && len(g.containers) == 0 {
			p.flushGemmaScalar(events)
			p.buf = p.buf[len("}|>"):]
			p.gemma = nil
			p.closeCall(events)
			p.mode = modeText
			return true
		}
		if len(p.buf) <= 3 && strings.HasPrefix("}|>", p.buf) && len(g.containers) == 0 {
			return false
		}
		if strings.HasPrefix(p.buf, "<|\"|>") {
			g.valBuf = ""
			p.emitArgDelta(`"`, events)
			p.buf = p.buf[len("<|\"|>"):]
			g.inGemmaStr = true
			continue
		}
		if len(p.buf) < len("<|\"|>") && strings.HasPrefix("<|\"|>", p.buf) {
			return false
		}

		r, size := utf8.DecodeRuneInString(p.buf)
		p.buf = p.buf[size:]

		if g.expectKey && len(g.containers) == 0 {
			if r == ':' {
				key := strings.TrimSpace(g.keyBuf)
				g.keyBuf = ""
				g.expectKey = false
				p.emitJSONKeyPrefix(key, events)
			} else if r == ',' {
				g.keyBuf = ""
			} else {
				g.keyBuf += string(r)
			}
			continue
		}

		switch r {
		case '"':
			g.valBuf = ""
			g.inJSONStr = true
			p.emitArgDelta(`"`, events)
		case '{', '[':
			p.flushGemmaScalar(events)
			g.containers = append(g.containers, byte(r))
			p.emitArgDelta(string(r), events)
		case '}', ']':
			p.flushGemmaScalar(events)
			if len(g.containers) > 0 {
				g.containers = g.containers[:len(g.containers)-1]
			}
			p.emitArgDelta(string(r), events)
		case ',':
			p.flushGemmaScalar(events)
			if len(g.containers) == 0 {
				g.expectKey = true
			} else {
				p.emitArgDelta(",", events)
			}
		case ':':
			p.flushGemmaScalar(events)
			p.emitArgDelta(":", events)
		default:
			if r == ' ' || r == '\t' || r == '\n' || r == '\r' {
				continue
			}
			g.valBuf += string(r)
		}
	}
	return false
}

func (p *ToolStreamParser) flushGemmaScalar(events *[]StreamEvent) {
	if p.gemma == nil {
		return
	}
	raw := strings.TrimSpace(p.gemma.valBuf)
	p.gemma.valBuf = ""
	if raw == "" {
		return
	}
	if isValidJSONScalar(raw) {
		p.emitArgDelta(raw, events)
	} else {
		b, _ := json.Marshal(raw)
		p.emitArgDelta(string(b), events)
	}
}

func (p *ToolStreamParser) beginCall(explicitID, name string, typedJSON, stripFramingNL bool, events *[]StreamEvent) {
	idx := p.nextIndex
	p.nextIndex++
	id := explicitID
	if id == "" {
		id = fmt.Sprintf("call_%d", idx+1)
	}
	p.active = &activeCall{
		index:           idx,
		typedJSON:       typedJSON,
		stripTrailingNL: stripFramingNL,
	}
	*events = append(*events, StreamEvent{
		Kind:  EvToolStart,
		Index: idx,
		ID:    id,
		Name:  name,
	})
}

func (p *ToolStreamParser) emitArgDelta(delta string, events *[]StreamEvent) {
	if p.active == nil || delta == "" {
		return
	}
	*events = append(*events, StreamEvent{
		Kind:  EvToolArgDelta,
		Index: p.active.index,
		Text:  delta,
	})
}

func (p *ToolStreamParser) startParam(key string, events *[]StreamEvent) {
	if p.active == nil {
		return
	}
	p.emitJSONKeyPrefix(key, events)
	p.active.stripLeadingNL = p.active.stripTrailingNL
	p.active.pendingCR = false
	p.active.pendingTrailingNL = ""
	p.active.bufferedVal = ""
	if !p.active.typedJSON {
		p.emitArgDelta(`"`, events)
	}
}

func (p *ToolStreamParser) emitJSONKeyPrefix(key string, events *[]StreamEvent) {
	if p.active == nil {
		return
	}
	b, _ := json.Marshal(key)
	var delta string
	if p.active.paramCount == 0 {
		delta = "{" + string(b) + ":"
	} else {
		delta = "," + string(b) + ":"
	}
	p.active.paramCount++
	p.emitArgDelta(delta, events)
}

func (p *ToolStreamParser) emitParamFragment(frag string, events *[]StreamEvent) {
	if p.active == nil || frag == "" {
		return
	}
	c := p.active
	if c.stripLeadingNL {
		if c.pendingCR {
			c.pendingCR = false
			frag = strings.TrimPrefix(frag, "\n")
			c.stripLeadingNL = false
		} else if frag == "\r" {
			c.pendingCR = true
			return
		} else {
			frag = strings.TrimPrefix(frag, "\r\n")
			frag = strings.TrimPrefix(frag, "\n")
			if frag == "" {
				return
			}
			c.stripLeadingNL = false
		}
	}

	if c.typedJSON {
		c.bufferedVal += frag
		return
	}
	if !c.stripTrailingNL {
		p.emitArgDelta(escapeJSONInner(frag), events)
		return
	}

	combined := c.pendingTrailingNL + frag
	c.pendingTrailingNL = ""
	switch {
	case strings.HasSuffix(combined, "\r\n"):
		c.pendingTrailingNL = "\r\n"
		combined = combined[:len(combined)-2]
	case strings.HasSuffix(combined, "\n"):
		c.pendingTrailingNL = "\n"
		combined = combined[:len(combined)-1]
	case strings.HasSuffix(combined, "\r"):
		c.pendingTrailingNL = "\r"
		combined = combined[:len(combined)-1]
	}
	if combined != "" {
		p.emitArgDelta(escapeJSONInner(combined), events)
	}
}

func (p *ToolStreamParser) closeParam(trimTrailing bool, events *[]StreamEvent) {
	if p.active == nil {
		return
	}
	c := p.active
	if c.typedJSON {
		val := strings.TrimSpace(c.bufferedVal)
		c.bufferedVal = ""
		if isValidJSONValue(val) {
			p.emitArgDelta(val, events)
		} else {
			b, _ := json.Marshal(val)
			p.emitArgDelta(string(b), events)
		}
		return
	}
	if !trimTrailing && c.pendingTrailingNL != "" {
		p.emitArgDelta(escapeJSONInner(c.pendingTrailingNL), events)
	}
	c.pendingTrailingNL = ""
	p.emitArgDelta(`"`, events)
}

func (p *ToolStreamParser) closeCall(events *[]StreamEvent) {
	if p.active == nil {
		return
	}
	if p.active.paramCount == 0 {
		p.emitArgDelta("{}", events)
	} else {
		p.emitArgDelta("}", events)
	}
	*events = append(*events, StreamEvent{
		Kind:  EvToolEnd,
		Index: p.active.index,
	})
	p.active = nil
}

func (p *ToolStreamParser) emitJSONPayload(raw string, events *[]StreamEvent) {
	var list []json.RawMessage
	if strings.HasPrefix(raw, "[") {
		if err := json.Unmarshal([]byte(raw), &list); err != nil {
			return
		}
	} else {
		list = []json.RawMessage{json.RawMessage(raw)}
	}
	for _, item := range list {
		var obj struct {
			ID         string          `json:"id"`
			Name       string          `json:"name"`
			Arguments  json.RawMessage `json:"arguments"`
			Parameters json.RawMessage `json:"parameters"`
			Function   *struct {
				Name      string          `json:"name"`
				Arguments json.RawMessage `json:"arguments"`
			} `json:"function"`
		}
		if err := json.Unmarshal(item, &obj); err != nil {
			continue
		}
		name := obj.Name
		argsRaw := obj.Arguments
		if len(argsRaw) == 0 {
			argsRaw = obj.Parameters
		}
		if obj.Function != nil {
			if name == "" {
				name = obj.Function.Name
			}
			if len(argsRaw) == 0 {
				argsRaw = obj.Function.Arguments
			}
		}
		if name == "" {
			continue
		}
		argsStr := "{}"
		if len(argsRaw) > 0 {
			var asStr string
			if err := json.Unmarshal(argsRaw, &asStr); err == nil {
				argsStr = asStr
			} else {
				argsStr = string(argsRaw)
			}
		}
		idx := p.nextIndex
		p.nextIndex++
		id := obj.ID
		if id == "" {
			id = fmt.Sprintf("call_%d", idx+1)
		}
		*events = append(*events,
			StreamEvent{Kind: EvToolStart, Index: idx, ID: id, Name: name},
			StreamEvent{Kind: EvToolArgDelta, Index: idx, Text: argsStr},
			StreamEvent{Kind: EvToolEnd, Index: idx},
		)
	}
}

func holdbackSuffixLen(buf string, patterns []string) int {
	maxHold := 0
	for _, pat := range patterns {
		limit := len(pat) - 1
		if len(buf) < limit {
			limit = len(buf)
		}
		for n := limit; n > maxHold; n-- {
			if buf[len(buf)-n:] == pat[:n] {
				maxHold = n
				break
			}
		}
	}
	return maxHold
}

func stripStrayThinkTags(s string) string {
	for _, tag := range strayThinkTags {
		s = strings.ReplaceAll(s, tag, "")
	}
	return s
}

func extractXMLAttr(attrs, key string) string {
	needle := key + `="`
	idx := strings.Index(attrs, needle)
	if idx < 0 {
		return ""
	}
	rest := attrs[idx+len(needle):]
	end := strings.IndexByte(rest, '"')
	if end < 0 {
		return ""
	}
	return rest[:end]
}

func scanBalancedJSONEnd(s string) (int, bool) {
	if s == "" || (s[0] != '{' && s[0] != '[') {
		return 0, false
	}
	depth := 0
	inStr := false
	escaped := false
	for i := 0; i < len(s); i++ {
		ch := s[i]
		if inStr {
			if escaped {
				escaped = false
			} else if ch == '\\' {
				escaped = true
			} else if ch == '"' {
				inStr = false
			}
			continue
		}
		switch ch {
		case '"':
			inStr = true
		case '{', '[':
			depth++
		case '}', ']':
			depth--
			if depth == 0 {
				return i + 1, true
			}
		}
	}
	return 0, false
}

func escapeJSONInner(s string) string {
	b, _ := json.Marshal(s)
	if len(b) >= 2 {
		return string(b[1 : len(b)-1])
	}
	return ""
}

func isValidJSONScalar(s string) bool {
	if s == "true" || s == "false" || s == "null" {
		return true
	}
	var num json.Number
	return json.Unmarshal([]byte(s), &num) == nil && !strings.HasPrefix(s, `"`)
}

func isValidJSONValue(s string) bool {
	if s == "" {
		return false
	}
	var js json.RawMessage
	return json.Unmarshal([]byte(s), &js) == nil
}
