"""End-to-end check against a running server: ingest a conversation and score it.

Everything it creates is removed afterwards; pass --keep to leave it (handy as demo data)."""
import sys
import time

import httpx

KEEP = "--keep" in sys.argv
if KEEP:
    sys.argv.remove("--keep")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from dev_login import BASE, login  # noqa: E402

c = httpx.Client(base_url=f"{BASE}/api/v1", headers={"X-API-Key": login()}, timeout=60)


def ok(r: httpx.Response):
    assert r.status_code < 300, (r.request.method, str(r.request.url), r.status_code, r.text[:500])
    return r.json()


ok(c.patch("/settings", json={"settings": {"judge_llm": {"provider": "mock", "model": "mock"}}}))
agent = ok(c.post("/agents", json={"name": "Smoke agent", "provider": "vapi", "description": "A demo receptionist."}))
metric = ok(c.post("/metrics", json={"name": "Agent spoke", "type": "custom_code", "eval_type": "binary",
                                     "code": "n = data['stats']['agent_turns']\n_result = n > 0\n_explanation = f'{n} agent turns'"}))

call = ok(c.post("/calls/add", data={"agent_id": agent["id"], "transcript": "Agent: Hello, Bright Smile Dental.\nUser: I want to book.\nAgent: Sure, Thursday at 2?", "evaluate": "true"}))
got = {}
for _ in range(60):
    got = ok(c.get(f"/calls/{call['id']}"))
    if got["status"] in ("completed", "failed"):
        break
    time.sleep(0.25)
print("--- call:", got["status"], got["success"], [(s["metric_name"], s["status"], s["value"]) for s in got["scores"]][:4])
fb = ok(c.post("/feedback", json={"metric_id": metric["id"], "call_log_id": call["id"], "agrees": False, "comment": "test"}))
prev = ok(c.post("/metrics/preview", json={"metric_id": metric["id"], "metric": {"code": "_result = False\n_explanation='draft'"}, "call_ids": [call["id"]]}))
print("   preview:", prev["results"][0]["value"], "agreement", prev["agreement"], "fb expected", fb["expected_value"])

# restore automatic provider selection
ok(c.patch("/settings", json={"settings": {"judge_llm": {}}}))
if not KEEP:
    for path in [f"/calls/{call['id']}", f"/metrics/{metric['id']}", f"/agents/{agent['id']}"]:
        ok(c.delete(path))
print("SMOKE OK")
