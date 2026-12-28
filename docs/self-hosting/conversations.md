# Conversations

[← All self-hosting guides](README.md)

Look around in the demo, load example calls, and send your own.

- [Look around in the demo project](#look-around-in-the-demo-project)
- [Load the example calls](#load-the-example-calls)

## Look around in the demo project

After signing up, choose **Explore a demo project**. It opens 94 synthetic calls of seven agents (a clinic, food delivery, a utility, software support and a bank in English, Hindi and Hinglish) with their results, so every page has something to show. The results were made in advance: opening the demo needs no AI key and costs nothing. Scoring a call again, or adding your own, uses your key.

The demo is a project of its own. **Delete demo** in the bar at the top removes it and nothing else; **Explore a demo project** in the project menu brings it back.

## Load the example calls

To see your own model score calls, load 20 of them into a project of yours. This makes about 40 requests to your LLM provider.


`selfhost/examples/calls/` has 20 synthetic conversations (clinic booking, food delivery support, utility billing and SaaS support). Some are good calls; others show typical failures such as wrong information, poor interruption handling, failed transfers and compliance misses. Each file says what it shows in `description` and `expected_issues`. `selfhost/examples/agents/` has the instructions of the four agents that took the calls; loading creates those agents, so the judge knows what each one was told to do.

1. In the app, create an API key of type **Admin** under **Settings → API keys**. An Ingest key is not enough here, because the script also creates the agents.
2. Run:

   ```sh
   python3 selfhost/load_examples.py --api-key <your key>
   ```

   Add `--url` if Eval Factory is not at `http://localhost:8080`.

The calls appear under **Conversations** and are scored in the background. Loading them again updates the same conversations instead of adding copies.

Your own conversations go to the same endpoint, `POST /api/v1/calls/add` with the header `X-API-Key`. The example files show the fields it accepts. Use an **Ingest** key there, the default type.

| Key type | Can |
|---|---|
| Ingest | Send conversations and traces, and send its own again. It reads nothing back, and cannot move a conversation to another agent, replace a recording, or change a conversation that a sync, a platform webhook, a test call or the demo stored |
| Admin | Also read and change what an admin can, except API keys, credentials, webhook secrets and the demo project, which need a signed-in admin |
