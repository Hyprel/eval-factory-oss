"""Local control UI: stdlib HTTP server, no dependencies, no network calls.

Binds to 127.0.0.1 by default. Everything the page does goes through four JSON endpoints:
    GET  /api/state    config, type catalogue, gold cases
    POST /api/mask     {text, config}   -> spans, masked text
    POST /api/eval     {config, gold}   -> scorecard
    PUT  /api/config   {config}         -> validates and writes the YAML file

Service endpoints (no cookie login):
    GET  /healthz                       -> {"status": "ok", ...}
    POST /v1/mask/records  Authorization: Bearer $PIIMASK_API_TOKEN
         {records, policy: "otlp"|"default", fail_closed, scope}  -> {"results": [...]} or 422 when quarantined
         with "quarantine_mode": "per_record"                     -> 200 {"results": [...], "quarantined": [...]}
"""
from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import sys
from urllib.parse import parse_qs, urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path

from ..config import Config, ConfigError
from ..engine import EntityTable, Masker
from ..policy import FieldPolicy, QuarantineError
from ..evaluate import evaluate
from ..gold import load_gold
from ..types import APPROACH, TYPES
from ..auth import Sessions, Users
from ..bulk import BulkError, JobManager, Limits

MAX_BODY = 4 * 1024 * 1024


def _gold_files(paths: list[str]) -> list[Path]:
    out = []
    for p in paths or []:
        pp = Path(p)
        out += sorted(pp.glob("*.yaml")) if pp.is_dir() else [pp]
    if not any(p.exists() for p in out):
        from importlib import resources
        out = [Path(str(resources.files("piimask.data").joinpath(f"selfcheck_hard_{k}.yaml"))) for k in ("en", "hinglish", "hindi")]
    # hand-written sets first, then synthetic ones, then phase-2 stretch sets
    return sorted((p for p in out if p.exists()), key=lambda p: (p.name.startswith("expanded"), p.name))


LOOPBACK = ("127.0.0.1", "localhost", "::1")


def serve(config_path: str | None, host: str = "127.0.0.1", port: int = 8765, gold: list[str] | None = None,
          workdir: str | None = None, token: str | None = None, users_file: str | None = None):
    cfg_file = Path(config_path) if config_path else None
    base = Config.load(cfg_file) if cfg_file and cfg_file.exists() else Config()
    shared = Masker(base)                       # detectors are built once and reused
    gold_files = _gold_files(gold or ["gold"])
    gold_cache: dict[str, list] = {}

    def gold_cases(name: str):
        if name not in gold_cache:
            f = next((g for g in gold_files if g.name == name), None)
            gold_cache[name] = load_gold(f) if f else []
        return gold_cache[name]

    def cfg_from(body: dict | None) -> Config:
        d = base.to_dict()
        if body and not isinstance(body, dict):
            raise ConfigError("config must be an object")
        if body:
            d.update({k: v for k, v in body.items() if k in d or k == "allowlist"})
            if "types" not in body:          # a base setting for a custom type the request no longer declares
                # tolerate any shape here: Config.from_dict is what rejects a bad one
                named = [r.get("type") for k in ("custom_patterns", "context_rules") if isinstance(d.get(k), list)
                         for r in d[k] if isinstance(r, dict)]
                hints = d.get("key_hints")
                named += hints.values() if isinstance(hints, dict) else []
                declared = set(TYPES) | {t for t in named if isinstance(t, str)}
                d["types"] = {n: r for n, r in d["types"].items() if n in declared}
        return Config.from_dict(d)

    def masker_for(cfg: Config) -> Masker:
        return Masker(cfg, detectors=shared.detectors)

    jobs = JobManager(workdir or os.environ.get("PIIMASK_WORKDIR") or "~/.piimask/jobs")
    loopback = host in LOOPBACK
    users = Users(Path(users_file) if users_file else None)
    sessions = Sessions()
    if not users.names() and os.environ.get("PIIMASK_ADMIN_USER") and os.environ.get("PIIMASK_ADMIN_PASSWORD"):
        users.set(os.environ["PIIMASK_ADMIN_USER"], os.environ["PIIMASK_ADMIN_PASSWORD"], "admin")   # first start of a container
    use_login = bool(users.names())
    token = token or os.environ.get("PIIMASK_TOKEN") or (None if loopback or use_login else secrets.token_urlsafe(16))
    login_page = resources.files("piimask.ui").joinpath("login.html").read_bytes()
    JOB_RE = re.compile(r"^/api/jobs/([0-9a-f]{12})(?:/(\w+(?:\.\w+)?))?$")

    page = resources.files("piimask.ui").joinpath("index.html").read_bytes()

    class H(BaseHTTPRequestHandler):
        server_version = "piimask-ui"

        def log_message(self, *a):  # keep the terminal quiet; never log request bodies
            pass

        def _send(self, code: int, payload, ctype="application/json"):
            data = payload if isinstance(payload, bytes) else json.dumps(payload, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype != "application/json" else ""))
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def _authorised(self) -> bool:
            hostname = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
            if loopback and hostname not in LOOPBACK:           # DNS-rebinding guard
                return False
            cookie = self.headers.get("Cookie") or ""
            self.user = ""
            if not token and not use_login:
                return True
            if use_login:
                sid = next((c.split("=", 1)[1] for c in cookie.split("; ") if c.startswith("piimask_session=")), "")
                self.user = sessions.user(sid) or ""
                return bool(self.user)
            given = self.headers.get("X-Piimask-Token") or next((c.split("=", 1)[1] for c in cookie.split("; ") if c.startswith("piimask_token=")), "")
            return secrets.compare_digest(given, token)

        def _download(self, path: Path, name: str, ctype: str):
            size = path.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(size))
            self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{name}")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    self.wfile.write(chunk)

        def _jobs(self, method: str, jid: str | None, action: str | None, q: dict):
            if jid is None:
                if method == "POST":
                    body = self._body()
                    cfg = cfg_from(body.get("config"))
                    job = jobs.create(cfg.to_dict(), {k: body[k] for k in ("keep_inputs", "workers") if k in body})
                    return self._send(200, job.summary())
                return self._send(200, {"jobs": sorted((j.summary() for j in jobs.jobs.values()), key=lambda s: -s["created"])})
            if method == "DELETE":
                jobs.delete(jid)
                return self._send(200, {"deleted": jid})
            if method == "PUT" and action == "files":
                name = (q.get("name") or [""])[0]
                n = int(self.headers.get("Content-Length") or 0)
                return self._send(200, jobs.add_upload(jid, name, self.rfile, n))
            if method == "POST" and action == "start":
                body = self._body()
                cfg = cfg_from(body["config"]).to_dict() if body.get("config") else None
                return self._send(200, jobs.start(jid, body.get("workers"), cfg).summary())
            if method == "POST" and action == "remask":
                body = self._body()
                return self._send(200, jobs.clone(jid, cfg_from(body.get("config")).to_dict()).summary())
            if method == "POST" and action == "review":
                b = self._body()
                return self._send(200, jobs.review(jid, int(b.get("idx", -1)), str(b.get("action", "")), getattr(self, "user", ""), str(b.get("record", "")), str(b.get("text", ""))))
            if method == "GET" and action == "records":
                g = lambda k, d: (q.get(k) or [d])[0]
                return self._send(200, jobs.records(jid, int(g("idx", 0)), int(g("offset", 0)), min(int(g("limit", 20)), 100), g("flagged", "") == "1"))
            if method == "POST" and action == "cancel":
                jobs.cancel(jid)
                return self._send(200, {"ok": True})
            if method == "POST" and action == "export":
                return self._send(200, jobs.export(jid, self._body().get("format", "zip")))
            if method == "GET" and action is None:
                return self._send(200, jobs.get(jid).summary())
            if method == "GET" and action == "files":
                g = lambda k, d: (q.get(k) or [d])[0]
                return self._send(200, jobs.files_page(jid, int(g("offset", 0)), min(int(g("limit", 100)), 500), g("status", "")))
            if method == "GET" and action == "sample":
                return self._send(200, jobs.sample(jid, int((q.get("idx") or ["0"])[0])))
            if method == "GET" and action == "report.csv":
                return self._send(200, jobs.report_csv(jid), "text/csv")
            if method == "GET" and action == "download":
                path, name = jobs.export_path(jid, (q.get("format") or ["zip"])[0])
                ctype = {".zip": "application/zip", ".json": "application/json", ".csv": "text/csv", ".txt": "text/plain"}.get(path.suffix, "application/octet-stream")
                return self._download(path, name, ctype + ("; charset=utf-8" if ctype.startswith("text") else ""))
            return self._send(404, {"error": "not found"})

        def _is_admin(self) -> bool:
            return (not use_login) or users.role(getattr(self, "user", "")) == "admin"

        def _admin_api(self, method: str):
            """/api/users, /api/settings, /api/password"""
            u = urlparse(self.path)
            try:
                if u.path == "/api/settings":
                    if method == "GET":
                        return self._send(200, jobs.settings())
                    if not self._is_admin():
                        return self._send(403, {"error": "only an admin can change settings"})
                    jobs.set_retention(float(self._body().get("retention_hours", 0)))
                    return self._send(200, jobs.settings())
                if u.path == "/api/password" and method == "POST":
                    b = self._body()
                    me = getattr(self, "user", "")
                    if not use_login or not users.check(me, str(b.get("old", ""))):
                        return self._send(400, {"error": "current password is wrong"})
                    users.set(me, str(b.get("new", "")))
                    return self._send(200, {"ok": True})
                if u.path.startswith("/api/users"):
                    if not use_login or not self._is_admin():
                        return self._send(403, {"error": "only an admin can manage users"})
                    parts = u.path.split("/")
                    if method == "GET" and len(parts) == 3:
                        return self._send(200, {"users": users.listing(), "me": self.user})
                    if method == "POST" and len(parts) == 3:
                        b = self._body()
                        users.set(str(b.get("name", "")), str(b.get("password", "")), b.get("role") or "user")
                        return self._send(200, {"users": users.listing()})
                    if method == "DELETE" and len(parts) == 4:
                        from urllib.parse import unquote
                        name = unquote(parts[3])
                        if name == self.user:
                            return self._send(400, {"error": "you cannot remove your own account"})
                        if not users.remove(name):
                            return self._send(404, {"error": "no such user"})
                        return self._send(200, {"users": users.listing()})
                return self._send(404, {"error": "not found"})
            except (ValueError, KeyError) as e:
                self._send(400, {"error": str(e)})

        def _route_jobs(self, method: str):
            u = urlparse(self.path)
            m = JOB_RE.match(u.path) if u.path != "/api/jobs" else None
            if u.path != "/api/jobs" and not m:
                return self._send(404, {"error": "not found"})
            try:
                self._jobs(method, m.group(1) if m else None, m.group(2) if m else None, parse_qs(u.query))
            except BulkError as e:
                self._send(400, {"error": str(e)})
            except (ConfigError, ValueError, KeyError) as e:
                self._send(400, {"error": str(e)})

        def _bad_length(self) -> bool:
            """Answer 400 or 413 and return True when Content-Length cannot be trusted to bound the read."""
            raw = (self.headers.get("Content-Length") or "0").strip()
            if not re.fullmatch(r"[0-9]{1,18}", raw):   # int() refuses very long digit strings
                self._send(400, {"error": "invalid Content-Length"})
                return True
            upload = self.command == "PUT" and self.path.startswith("/api/jobs/")   # files have their own limits
            if not upload and int(raw) > MAX_BODY:
                self._send(413, {"error": "request too large"})
                return True
            return False

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            try:
                return json.loads(self.rfile.read(n) or b"{}")
            except RecursionError:
                raise ValueError("request nested too deeply") from None

        def _v1_mask(self):
            expected = os.environ.get("PIIMASK_API_TOKEN") or ""
            auth = self.headers.get("Authorization") or ""
            given = auth[7:] if auth.startswith("Bearer ") else ""
            if not expected or not hmac.compare_digest(given.encode(), expected.encode()):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                return self._send(401, {"error": "unauthorised"})
            try:
                body = self._body()
                records = body["records"]
                policy = {"default": FieldPolicy.default, "otlp": FieldPolicy.otlp}[body.get("policy", "default")]()
                if not isinstance(records, list):
                    raise ValueError
            except (ValueError, KeyError, TypeError, AttributeError):
                return self._send(400, {"error": 'expected {"records": [...], "policy": "otlp"|"default"}'})
            qmode = body.get("quarantine_mode", "batch")
            if not isinstance(qmode, str) or qmode not in ("batch", "per_record"):
                return self._send(400, {"error": "quarantine_mode must be 'batch' or 'per_record'"})
            fail_closed = body.get("fail_closed", True) is not False
            scope = str(body.get("scope") or "default")
            try:
                if qmode == "per_record":
                    return self._send(200, shared.mask_batch(records, policy=policy, fail_closed=fail_closed, scope=scope))
                table = None
                if scope == "conversation":          # one tag per person and value across the whole request
                    table = EntityTable.for_config(base)
                    table.known = [k for r in records for k in shared.known_values(r, policy)]
                results = [shared.mask_record(r, str(i), table, policy=policy, fail_closed=fail_closed, scope=scope)
                           for i, r in enumerate(records)]
            except QuarantineError as e:
                return self._send(422, {"error": "quarantined", "reason": e.reason, "suspect_count": len(e.suspects)})
            except RecursionError:
                return self._send(400, {"error": "request nested too deeply"})
            except Exception:                        # never echo the message or print a traceback: both can quote input
                return self._send(500, {"error": "masking failed"})
            self._send(200, {"results": results})

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/healthz":
                return self._send(200, {"status": "ok", "lists": "seed", "mode": "+".join(d["kind"] for d in base.detectors)})
            if token and u.path == "/" and "token" in parse_qs(u.query):      # link with ?token= sets a cookie, then drops it from the URL
                self.send_response(302)
                self.send_header("Set-Cookie", f"piimask_token={parse_qs(u.query)['token'][0]}; HttpOnly; SameSite=Strict; Path=/")
                self.send_header("Location", "/")
                self.send_header("Content-Length", "0")
                return self.end_headers()
            if u.path == "/login" and use_login:
                return self._send(200, login_page, "text/html")
            if not self._authorised():
                if use_login and not u.path.startswith("/api/"):
                    self.send_response(302); self.send_header("Location", "/login"); self.send_header("Content-Length", "0")
                    return self.end_headers()
                return self._send(401, {"error": "sign in required"} if use_login else b"Open the link printed in the terminal (it includes the access token).", "application/json" if use_login else "text/plain")
            if u.path.startswith("/api/jobs"):
                return self._route_jobs("GET")
            if u.path in ("/api/settings",) or u.path.startswith("/api/users"):
                return self._admin_api("GET")
            if self.path in ("/", "/index.html"):
                return self._send(200, page, "text/html")
            if self.path == "/api/state":
                cases = []
                for g in gold_files:
                    for c in gold_cases(g.name):
                        cases.append({"id": c.id, "set": g.name, "text": c.text, "why": c.why, "tags": c.tags,
                                      "phase": c.phase, "gold": [{"start": s.start, "end": s.end, "type": s.type} for s in c.spans]})
                return self._send(200, {
                    "config": base.to_dict(),
                    "config_file": str(cfg_file) if cfg_file else None,
                    "types": [{"name": t.name, "group": t.group, "description": t.description, "default": t.default_action, "approach": APPROACH.get(t.name, "")}
                              for t in TYPES.values()],
                    "detectors": [getattr(d, "name", type(d).__name__) for d in shared.detectors],
                    "user": getattr(self, "user", ""), "login": use_login, "role": (users.role(getattr(self, "user", "")) if use_login else "admin"),
                    "settings": jobs.settings(),
                    "gold_sets": [g.name for g in gold_files],
                    "cases": cases,
                })
            self._send(404, {"error": "not found"})

        def _login(self):
            ip = self.client_address[0]
            if sessions.locked(ip):
                return self._send(429, {"error": "Too many attempts. Wait a few minutes and try again."})
            try:
                b = self._body()
            except ValueError:
                return self._send(400, {"error": "invalid request body"})
            if use_login and users.check(str(b.get("username", "")), str(b.get("password", ""))):
                sid = sessions.create(str(b["username"]).strip())
                secure = "; Secure" if (self.headers.get("X-Forwarded-Proto") == "https") else ""
                data = b'{"ok": true}'
                self.send_response(200)
                self.send_header("Set-Cookie", f"piimask_session={sid}; HttpOnly; SameSite=Lax; Path=/; Max-Age=43200{secure}")
                self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data)))
                self.end_headers(); return self.wfile.write(data)
            sessions.failed(ip)
            self._send(401, {"error": "Wrong username or password"})

        def do_POST(self):
            if self._bad_length():
                return
            if self.path == "/api/login":
                return self._login()
            if self.path == "/v1/mask/records":
                return self._v1_mask()
            if self.path == "/api/logout":
                cookie = self.headers.get("Cookie") or ""
                sessions.drop(next((c.split("=", 1)[1] for c in cookie.split("; ") if c.startswith("piimask_session=")), ""))
                return self._send(200, {"ok": True})
            if not self._authorised():
                return self._send(401, {"error": "unauthorised"})
            if self.path.startswith("/api/jobs"):
                return self._route_jobs("POST")
            if self.path.startswith("/api/users") or self.path == "/api/password":
                return self._admin_api("POST")
            try:
                body = self._body()
                if self.path in ("/api/mask", "/api/eval") and not isinstance(body, dict):
                    return self._send(400, {"error": "request body must be a JSON object"})
                if self.path == "/api/mask":
                    if not isinstance(body.get("text", ""), str):
                        return self._send(400, {"error": "text must be a string"})
                    if body.get("config") is not None and not isinstance(body["config"], dict):
                        return self._send(400, {"error": "config must be an object"})
                    cfg = cfg_from(body.get("config"))
                    m = masker_for(cfg)
                    text = body.get("text", "")
                    spans = m.detect(text)
                    res = m.mask_text(text, spans=spans)
                    return self._send(200, {
                        "masked": res.masked, "leaks": res.leaks,
                        "entities": [{"start": e.start, "end": e.end, "type": e.type, "score": round(e.score, 3),
                                      "source": e.source, "action": e.action, "tag": e.tag,
                                      "ms": e.masked_start, "me": e.masked_end,
                                      "note": next((s.meta.get("note", "") for s in spans if (s.start, s.end) == (e.start, e.end)), "")}
                                     for e in res.entities]})
                if self.path == "/api/eval":
                    gold = body.get("gold", [])
                    if not isinstance(gold, list) or not all(isinstance(g, str) for g in gold):
                        return self._send(400, {"error": "gold must be a list of strings"})
                    cfg = cfg_from(body.get("config"))
                    cases = [c for name in gold for c in gold_cases(name)]
                    rep = evaluate(masker_for(cfg), cases, cfg)
                    return self._send(200, rep)
                self._send(404, {"error": "not found"})
            except (ConfigError, ValueError, KeyError, RuntimeError) as e:       # RuntimeError: a custom pattern timed out
                self._send(400, {"error": str(e)})

        def do_DELETE(self):
            if not self._authorised():
                return self._send(401, {"error": "unauthorised"})
            if self.path.startswith("/api/users"):
                return self._admin_api("DELETE")
            self._route_jobs("DELETE")

        def do_PUT(self):
            if self._bad_length():
                return
            if not self._authorised():
                return self._send(401, {"error": "unauthorised"})
            if self.path.startswith("/api/jobs"):
                return self._route_jobs("PUT")
            if self.path == "/api/settings":
                return self._admin_api("PUT")
            try:
                if self.path != "/api/config":
                    return self._send(404, {"error": "not found"})
                if not cfg_file:
                    return self._send(400, {"error": "server was started without --config; nothing to write"})
                cfg = Config.from_dict(self._body().get("config"))
                cfg.save(cfg_file)
                return self._send(200, {"saved": str(cfg_file)})
            except (ConfigError, ValueError, KeyError) as e:
                self._send(400, {"error": str(e)})

    httpd = ThreadingHTTPServer((host, port), H)
    print(f"piimask UI on http://{host}:{port}   detectors: {', '.join(getattr(d, 'name', '?') for d in shared.detectors)}", file=sys.stderr)
    if token and not use_login:
        shown = "localhost" if host in ("0.0.0.0", "::") else host
        print(f"open this link (it carries the access token):  http://{shown}:{port}/?token={token}", file=sys.stderr)
    print(f"bulk jobs are stored in {jobs.root}; " + (f"deleted after {jobs.limits.retention_hours:g} h" if jobs.limits.retention_hours > 0 else "kept until you delete them"), file=sys.stderr)
    if use_login:
        print(f"login required ({len(users.names())} user(s)); put HTTPS in front of this server when it is reachable from the internet", file=sys.stderr)
    elif not loopback:
        print("warning: no users configured, so only a shared token protects this server. Create logins with: piimask user add NAME", file=sys.stderr)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
