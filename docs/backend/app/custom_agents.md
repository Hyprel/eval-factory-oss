# Agents that run in the team's own code (`provider: "custom"`)

Created with a name and a channel (`voice` or `chat`); no provider key. The prompt is `Agent.description` (`instructions` is
accepted as another name for it); `git_url` is kept in `provider_config`. Knowledge is added as documents, with
`POST /api/v1/agents/{id}/knowledge` ([knowledge.md](knowledge.md)): a `knowledge_base` with text on `POST` or `PATCH /api/v1/agents`
answers 422, and an empty or null one is ignored. Such an agent sends its conversations to `/v1/traces`, `/observability/v1/observe/` or `/api/v1/calls/add` (the agent page shows the commands).

Sync, import, publish, UAT calls and simulated phone calls answer 409 (`platform_ids.require_hosted`). Drafting a fix needs a
prompt; the draft is copied into the team's code by hand. A custom agent's draft cannot be marked live in Eval Factory yet:
release needs a UAT result (`services/loop_stages.py`), and none can be run.
