// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// What the Python adapter starts from: typed, runnable in the metric sandbox, and speaking the standard format, so that
// it works against a bot that takes it without an edit.

export const ADAPTER_STARTER = `# Turns a test turn into your bot's request, and its answer into a reply.
# No network here. The server adds your key to the request: it must not be in this code.
from typing import Any, NotRequired, TypedDict


class Turn(TypedDict):
    session_id: str
    message: str  # what the simulated customer says now
    history: list[dict[str, str]]  # {"role", "content"}, ending with this message
    variables: dict[str, str]  # the test profile's main agent variables
    turn_number: int  # from 1


class Request(TypedDict):
    body: Any  # sent to your URL as JSON
    headers: NotRequired[dict[str, str]]  # never the key


class ToolCall(TypedDict):
    name: str
    arguments: NotRequired[Any]
    output: NotRequired[Any]


class Reply(TypedDict):
    content: str  # what the bot said
    tool_calls: NotRequired[list[ToolCall]]
    error: NotRequired[str]  # anything here makes the test inconclusive


def build_request(turn: Turn) -> Request:
    return {"body": {"session_id": turn["session_id"], "message": turn["message"], "variables": turn["variables"]}}


def parse_response(status: int, headers: dict[str, str], body: Any) -> Reply:
    if body.get("error"):
        return {"content": "", "error": str(body["error"])}
    content = body["content"]
    # The simulated customer and the grader read content only: add menus and media to it as text.
    if body.get("options"):
        content += "\\nOptions: " + " | ".join(str(option) for option in body["options"])
    if body.get("media_url"):
        content += f"\\nMedia: {body['media_url']}"
    reply: Reply = {"content": content}
    if body.get("tool_calls"):
        reply["tool_calls"] = body["tool_calls"]
    return reply
`;
