# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A conversation as a judge reads it: one numbered line per step, tool calls and results included, and the read-only
look-ups for what the lines shorten (contract §9.2 and §9.3). Internal notes are not part of it.

Every line is one line: whatever a conversation says, it cannot start a step, a tool answer or a section of the prompt.
Speech is never cut. A tool argument, result or retrieval over SHOWN_MAX characters is shortened, and the line says how
much was left out and which look-up reads it."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from ..evalcore.schema import Conversation, InternalNote, Retrieval, Span, Step, ToolCall, ToolResult, Turn, normalize_steps
from ..services.conversations import steps_of_transcript

SHOWN_MAX = 1500        # characters of one tool argument, result or retrieval shown in the conversation
ANSWER_MAX = 12_000     # characters of one look-up's answer
SPEAKERS = {"assistant": "Agent", "user": "Caller", "human_agent": "Human agent", "system": "System"}

_BREAKS = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+")
_STEP_NUMBER = re.compile(r"\[(\d+)\]")  # how a line of the conversation starts


def _speech(text: str) -> str:
    """What somebody said, on one line, with nothing in it that reads as the start of a step."""
    return _STEP_NUMBER.sub(r"(\1)", one_line(text))


def one_line(text: str) -> str:
    """`text` with every line break and control character turned into a space."""
    return _BREAKS.sub(" ", text)


def _value(value: Any) -> str:
    """A tool's arguments or result, or a document, on one line: text as it is, anything else as JSON."""
    if isinstance(value, str):
        return one_line(value)
    text = json.dumps(value, ensure_ascii=False, default=str)
    return one_line(re.sub(r"(?<!\\)\\[nrt]", " ", text))  # a line break inside a JSON string is a space


def stamp(start_ms: Optional[float]) -> str:
    if start_ms is None:
        return ""
    s = int(start_ms / 1000)
    return f"{s // 60:02d}:{s % 60:02d}"


@dataclass
class Entry:
    idx: int
    kind: str                 # turn, tool_call, tool_result, retrieval
    speaker: str              # "Agent", "Caller", ... for a turn, else ""
    start_ms: Optional[float]
    text: str                 # all of it, which quotes are checked against
    line: str                 # as the prompt shows it
    call: int = 0             # a result's call step
    name: str = ""            # the tool's
    label: str = ""           # what the line says before the text, for a tool or a retrieval: a quote may copy it too


class Record:
    def __init__(self, steps: Sequence[Step], *, look_ups: bool = True) -> None:
        self.look_ups = look_ups   # whether whoever reads it can ask for what a line shortens
        self.entries: list[Entry] = []
        self.spans = [s for s in steps if isinstance(s, Span)]
        self.cuts: list[dict[str, Any]] = []   # what the prompt shortened, recorded on the result
        calls: dict[str, int] = {}
        for step in steps:
            if not isinstance(step, (Span, InternalNote)):  # a note is never speech, and no part of what happened
                self.entries.append(self._entry(step, calls))

    @classmethod
    def of(cls, data: Mapping[str, Any], *, look_ups: bool = True) -> Record:
        """From the stored steps when the caller put them in `data["steps"]` (they hold retrievals and notes too),
        else from the transcript."""
        steps = data.get("steps")
        if steps is None:
            said = steps_of_transcript(data.get("transcript_json") or [])
            steps = normalize_steps(Conversation(source_type="record", external_id="record", steps=said)).steps
        return cls(steps, look_ups=look_ups)

    def _shortened(self, idx: int, text: str, how: str) -> str:
        if len(text) <= SHOWN_MAX:
            return text
        left = len(text) - SHOWN_MAX
        self.cuts.append({"step": idx, "left_out": left})
        return f"{text[:SHOWN_MAX]} [cut: {left:,} more characters; {how if self.look_ups else 'the rest is not shown to you'}]"

    def _entry(self, step: Any, calls: dict[str, int]) -> Entry:
        idx, start = step.idx, step.start_ms
        head = f"[{idx}] " + (f"{stamp(start)} " if start is not None else "")
        if isinstance(step, Turn):
            speaker, said = SPEAKERS[step.role], _speech(step.content)
            note = ""
            if step.interrupted:
                heard = f'; the listener heard only "{_speech(step.heard_content)}"' if step.heard_content is not None else ""
                note = f" (interrupted{heard})"
            if step.attachments:
                note += f" (with {len(step.attachments)} attachment(s), not shown)"
            return Entry(idx, "turn", speaker, start, said, f"{head}{speaker}{note}: {said}")
        if isinstance(step, ToolCall):
            args, name = _value(step.arguments), one_line(step.name)
            if step.call_id:
                calls[step.call_id] = idx
            label = f"Tool call {name}: "
            return Entry(idx, "tool_call", "", start, args, f"{head}{label}{self._shortened(idx, args, f'read_tool_call({idx})')}", name=name, label=label)
        if isinstance(step, ToolResult):
            call = calls.get(step.call_id, 0) or next((e.idx for e in reversed(self.entries) if e.kind == "tool_call"), 0)
            name = one_line(step.name) or next((e.name for e in self.entries if e.idx == call), "")
            if step.status == "not_recorded":
                label = f"Tool result {name}: (result not recorded)"
                return Entry(idx, "tool_result", "", start, "", f"{head}{label}", call, name, label)
            failed = step.status == "error"
            text = _value(step.error if failed and step.result is None else step.result)
            if failed and step.error and one_line(step.error) not in text:
                text = f"{one_line(step.error)} {text}"
            shown = self._shortened(idx, text, f"read_tool_call({idx})")
            label = f"Tool result {name}{' (failed)' if failed else ''}: "
            return Entry(idx, "tool_result", "", start, text, f"{head}{label}{shown}", call, name, label)
        assert isinstance(step, Retrieval)
        query, docs = one_line(step.query), " | ".join(_value(d) for d in step.documents)
        shown = self._shortened(idx, docs, f"read_retrievals({idx})")
        label = f'Retrieval for "{query}": '
        return Entry(idx, "retrieval", "", start, docs, f'{head}{label}{shown or "(no documents)"}', label=label)

    def transcript(self) -> str:
        return "\n".join(e.line for e in self.entries)

    def has_human(self) -> bool:
        return any(e.speaker == "Human agent" for e in self.entries)

    # the look-ups: read-only, this conversation only. The model gives a step number or a span name, never an id.

    def tools(self) -> list[dict[str, Any]]:
        """The look-ups this conversation offers: none unless something is shortened, retrieved or traced."""
        offset = {"type": "integer", "description": "Where to read on from, in characters. 0 to start."}
        out: list[dict[str, Any]] = []

        def tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> None:
            out.append({"name": name, "description": description,
                        "parameters": {"type": "object", "properties": {**properties, "offset": offset}, "required": required}})

        if any(c for c in self.cuts if self._entry_at(c["step"]).kind.startswith("tool_")):
            tool("read_tool_call", "The full arguments and result of one tool call in this conversation.",
                 {"step": {"type": "integer", "description": "The step number of the tool call or of its result."}}, ["step"])
        if any(e.kind == "retrieval" for e in self.entries):
            tool("read_retrievals", "The full documents the agent retrieved in this conversation.",
                 {"step": {"type": "integer", "description": "One retrieval's step number. Leave out for all of them."}}, [])
        if self.spans:
            tool("read_trace_spans", "What the agent's own tracing recorded for this conversation.",
                 {"name": {"type": "string", "description": "Only spans whose name contains this. Leave out for all of them."}}, [])
        return out

    def _entry_at(self, idx: int) -> Entry:
        return next(e for e in self.entries if e.idx == idx)

    def look_up(self, name: str, args: Mapping[str, Any], room: int) -> tuple[str, bool]:
        """(answer, whether more is left) for one look-up, at most `room` characters of content."""
        offset = args.get("offset")
        offset = offset if isinstance(offset, int) and offset > 0 else 0
        step = args.get("step")
        step = int(step) if isinstance(step, str) and step.isdigit() else step
        if name == "read_tool_call":
            found = next((e for e in self.entries if e.idx == step and e.kind in ("tool_call", "tool_result")), None)
            if found is None:
                return f"Step {step!r} is not a tool call or a tool result of this conversation.", False
            call = found.idx if found.kind == "tool_call" else found.call
            pair = [e for e in self.entries if e.idx == call or (e.kind == "tool_result" and e.call == call and call) or e is found]
            text = "\n".join(f"[{e.idx}] {e.name} {'arguments' if e.kind == 'tool_call' else 'result'}: {e.text or '(result not recorded)'}" for e in pair)
            again = f"read_tool_call with step={step}"
        elif name == "read_retrievals":
            found_all = [e for e in self.entries if e.kind == "retrieval" and (step is None or e.idx == step)]
            if not found_all:
                return f"Step {step!r} is not a retrieval of this conversation.", False
            text = "\n".join(f"[{e.idx}] {e.text}" for e in found_all)
            again = "read_retrievals" + (f" with step={step}" if step is not None else "")
        elif name == "read_trace_spans":
            wanted = str(args.get("name") or "").strip().casefold()
            spans = [s for s in self.spans if wanted in s.name.casefold()]
            if not spans:
                names = ", ".join(sorted({one_line(s.name) for s in self.spans}))
                return f"No trace span of this conversation has that name. Names: {names}", False
            text = "\n".join(span_text(s) for s in spans)
            again = "read_trace_spans" + (f" with name={wanted!r}" if wanted else "")
        else:
            return "There is no such look-up.", False
        piece, left = text[offset:offset + room], max(0, len(text) - offset - room)
        if left:
            piece += f"\n({left:,} more characters; call {again}, offset={offset + room})"
        return piece or "(nothing more)", bool(left)


def span_text(span: Span) -> str:
    facts = [f"span {one_line(span.name)} [{span.span_kind}, {span.status}]"]
    if span.model:
        facts.append(f"model={one_line(span.model)}")
    if span.input:
        facts.append(f"input: {one_line(span.input)}")
    if span.output:
        facts.append(f"output: {one_line(span.output)}")
    if span.attributes:
        facts.append(f"attributes: {_value(span.attributes)}")
    return " ".join(facts)
