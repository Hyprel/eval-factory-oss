# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""docs/network.md lists every outside address the product may call. A new hard-coded one in the backend or the sign-in
service fails here until it is on that page, with why it is called and how to turn it off."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from app import netguard
from app.integrations import koreai, sarvam
from app.providers import llm, vertex_auth
from outbound_servers import Authority, proxy, web

ROOT = Path(__file__).resolve().parents[1]
# Named in the code but never called: documentation links, an example in a comment, the name of a product, an XML namespace of Word files.
NOT_CALLED = {"docs.kore.ai", "docs.sarvam.ai", "bucket.host", "kore.ai", "schemas.openxmlformats.org"}
# Hosts that are no one's: examples (RFC 2606), this machine, single-label names of our own services.
OURS = re.compile(r"(^|\.)(example|example\.(com|org|net)|test|localhost|invalid)$|^[0-9.]+$|^[^.]+$")
URL = re.compile(r"\b(?:https?|wss?)://([^\s/\"'`<>()\\,;?#]+)", re.I)
BARE = re.compile(r"[\"'`]((?:[a-z0-9-]+\.)+(?:com|ai|io|org|net|dev|co|app|cloud|in|us|eu|so|sh|me|tech|run))(?=[\"'`/:])", re.I)


def hosts(text: str) -> set[str]:
    """The outside hosts a file names: in an address, or alone in a string. A part filled in at run time ({region},
    ${x}) is dropped, so `https://{region}.api.example.io` counts as api.example.io."""
    found = set()
    for raw in URL.findall(text) + BARE.findall(text):
        host = re.sub(r"\$?\{[^}]*\}?|<[^>]*>", "", raw.rpartition("@")[2]).partition(":")[0].strip(".").lower()
        if host and not OURS.search(host) and re.fullmatch(r"[a-z0-9.-]+", host):
            found.add(host)
    return found


def sources():
    for base, kinds in ((ROOT / "backend" / "app", (".py", ".json")), (ROOT / "auth", (".js", ".mjs", ".cjs", ".ts", ".json"))):
        for path in sorted(base.rglob("*")):
            if path.suffix in kinds and "node_modules" not in path.parts and "data" not in path.relative_to(base).parts and ".test." not in path.name:
                yield path


def test_every_outside_host_in_the_code_is_on_the_page():
    page = (ROOT / "docs" / "network.md").read_text()
    table = page[page.index("## Every outside address"):]
    listed = set(re.findall(r"`((?:[a-z0-9-]+\.)+[a-z]+)`", table))
    found = {host: str(path.relative_to(ROOT)) for path in sources() for host in hosts(path.read_text(errors="ignore"))}
    assert {"api.openai.com", "api.vapi.ai", "api.elevenlabs.io", "cloud.langfuse.com", "api.bolna.dev"} <= set(found)  # the scan works
    missing = {host: where for host, where in found.items() if host not in listed | NOT_CALLED and not host.endswith("cloudflareaccess.com")}
    assert missing == {}, "add these to docs/network.md (why, and how to turn it off)"


@pytest.mark.parametrize(("line", "host"), [
    ('BASE = "https://api.new-vendor.ai/v1"', "api.new-vendor.ai"), ("fetch(`https://${region}.track.io/x`)", "track.io"), ('f"wss://{zone}.speech.net/{path}"', "speech.net"),
    ('HOSTS = ("cdn.vendor.dev",)', "cdn.vendor.dev"), ("# see https://user@stats.vendor.co:443/a", "stats.vendor.co"),
])
def test_the_scan_sees_a_new_host(line, host):
    assert hosts(line) == {host}


def test_the_scan_ignores_what_is_no_outside_host():
    assert hosts('"http://sandbox:8780" "http://127.0.0.1:1" "https://bench.example.com" "app.config" f"https://{host}/x" "a.b.py"') == set()


def test_the_providers_netguard_trusts_the_proxy_with_are_the_ones_we_ship():
    ours = {re.sub(r"^https://([^/]+).*", r"\1", u) for u in (*llm.OPENAI_COMPAT_BASE.values(), sarvam.BASE, koreai.DEFAULT_HOST, "https://api.anthropic.com")}
    accounts = [vertex_auth.ServiceAccount("", "p", location, "", "", "", None) for location in ("global", "us", "eu")]  # type: ignore[arg-type]
    ours |= {re.sub(r"^https://([^/]+).*", r"\1", u) for u in (vertex_auth.DEFAULT_TOKEN_URI, *(a.base_url for a in accounts))}
    assert ours == netguard.PROVIDER_HOSTS


# the bundle


def bundle_file(name: str) -> str:
    return next(p for p in (ROOT / "selfhost" / name, ROOT / name) if p.is_file()).read_text()


def test_the_network_settings_reach_the_containers_and_are_explained():
    compose, example, readme = bundle_file("compose.yaml"), bundle_file(".env.example"), bundle_file("README.md")
    common = compose[compose.index("x-common-env"):compose.index("\nservices:")]
    auth = compose[compose.index("\n  auth:\n"):compose.index("\n  sandbox-token:\n")]
    sandbox = compose[compose.index("\n  sandbox-token:\n"):compose.index("\n  backend:\n")]
    backend = compose[compose.index("\n  backend:\n"):compose.index("\n  web:\n")]
    assert "HTTP_PROXY: ${HTTP_PROXY:-}" in common and "HTTPS_PROXY: ${HTTPS_PROXY:-}" in common
    assert "NO_PROXY: localhost,127.0.0.1,${NO_PROXY:-}" in common  # the healthchecks call localhost with other clients
    assert "ALLOWED_PRIVATE_HOSTS: ${ALLOWED_PRIVATE_HOSTS:-}" in backend and "EXTRA_CA_FILE: ${EXTRA_CA_FILE:-}" in backend
    assert "NODE_EXTRA_CA_CERTS: ${EXTRA_CA_FILE:-}" in auth and 'NODE_USE_ENV_PROXY: "1"' in auth
    assert "PROXY" not in sandbox  # metric code learns nothing of the network
    for name in ("ALLOWED_PRIVATE_HOSTS", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "EXTRA_CA_FILE"):
        assert f"\n{name}=\n" in example and f"`{name}`" in readme


SELFHOST = """
import json, os, socket
asked, real = [], socket.getaddrinfo
socket.getaddrinfo = lambda host, *a, **k: (asked.append(str(host)), real(host, *a, **k))[1]
from fastapi.testclient import TestClient
from app.main import app
from app.config import settings
with TestClient(app, client=("203.0.113.9", 5000)) as c:
    print(json.dumps({"features": c.get("/api/v1/features").status_code, "calls": c.get("/api/v1/calls").status_code, "enforced": settings.cf_access_enforced,
                      "asked": [h for h in asked if "cloudflare" in h]}))
"""


def test_a_selfhosted_server_starts_and_answers_with_no_cloudflare_setting(tmp_path):
    """The whole app, started as Compose starts it: no CF_ variable exists, no Access token is asked for (a stranger gets
    the app's own 401), and nothing looks Cloudflare up."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("CF_") and k not in ("CLIENT_IP_HEADER", "VAULT_KEY")}
    env |= {"ENV": "selfhost", "APP_URL": "https://bench.example.test", "CORS_ORIGINS": "https://bench.example.test", "SANDBOX_URL": "http://127.0.0.1:1",
            "SANDBOX_TOKEN": "t" * 32, "DATA_DIR": str(tmp_path), "AUTH_URL": "http://127.0.0.1:1"}

    out = subprocess.run([sys.executable, "-c", SELFHOST], cwd=ROOT / "backend", capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert json.loads(out.stdout.splitlines()[-1]) == {"features": 200, "calls": 401, "enforced": False, "asked": []}
    assert "CF_ACCESS" not in bundle_file("compose.yaml") and "CF_ACCESS" not in bundle_file(".env.example")


# Google and Microsoft sign-in (Node)


def _node_takes_a_proxy() -> bool:
    if not (node := shutil.which("node")):
        return False
    major, minor = (int(x) for x in subprocess.run([node, "-p", "process.versions.node"], capture_output=True, text=True).stdout.split(".")[:2])
    return (major, minor) >= (24, 5) or (major == 22 and minor >= 21)


@pytest.mark.skipif(not _node_takes_a_proxy(), reason="needs Node 22.21 or 24.5")
def test_node_uses_the_proxy_and_the_certificates_as_compose_sets_them(tmp_path):
    """What the sign-in service's provider calls do (Better Auth uses fetch) with the variables compose.yaml gives it."""
    ca = Authority(tmp_path)
    code = "fetch('https://oauth2.googleapis.com/token').then(async (r) => { await fetch(process.env.OWN); console.log(r.status); }, (e) => console.log(e.cause?.code))"
    with web(tls=ca.server_context("oauth2.googleapis.com")) as google, web() as own, proxy({"oauth2.googleapis.com": google.port}) as p:
        env = {"PATH": os.environ["PATH"], "HTTP_PROXY": p.url, "HTTPS_PROXY": p.url, "NO_PROXY": "localhost,127.0.0.1,", "NODE_USE_ENV_PROXY": "1", "OWN": f"http://127.0.0.1:{own.port}/healthz"}

        def fetch(**more):
            return subprocess.run(["node", "-e", code], capture_output=True, text=True, env=env | more, timeout=60).stdout.strip()

        assert fetch(NODE_EXTRA_CA_CERTS="") not in ("", "200") and google.seen == []
        assert fetch(NODE_EXTRA_CA_CERTS=str(ca.pem)) == "200"
        assert {line.split()[1] for line in p.seen} == {"oauth2.googleapis.com:443"} and len(own.seen) == 1


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
@pytest.mark.parametrize(("value", "ok"), [("", True), ("http://p.example:3128", True), ("https://u:p%40x@p.example/", True), ("HTTP://p.example:1", True), ("proxy.example:3128", False),
                                           ("user:hunter2@p.example:3128", False), ("http://user:hunter2@p.example:x", False), ("socks5://user:hunter2@p.example:1", False), ("http://", False), (" ", False)])
def test_the_sign_in_container_names_a_bad_proxy_setting_in_one_line(value, ok):
    """Node itself would stop with a stack trace that shows the value; proxy-check.js runs before it (auth/Dockerfile)."""
    auth = ROOT / "auth"
    assert 'CMD ["sh", "-c", "NODE_USE_ENV_PROXY= node proxy-check.js && exec node server.js"]' in (auth / "Dockerfile").read_text()
    out = subprocess.run(["sh", "-c", "NODE_USE_ENV_PROXY= node proxy-check.js && echo started"], cwd=auth, capture_output=True, text=True, timeout=60,
                         env={"PATH": os.environ["PATH"], "HTTPS_PROXY": value, "NODE_USE_ENV_PROXY": "1"})
    if ok:
        assert out.stdout.strip() == "started" and out.stderr == ""
    else:
        assert out.returncode == 1 and out.stdout == "" and len(out.stderr.splitlines()) == 1
        assert "HTTPS_PROXY" in out.stderr and "http://proxy.example.com:3128" in out.stderr and "hunter2" not in out.stderr
