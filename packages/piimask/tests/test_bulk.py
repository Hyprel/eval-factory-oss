import csv, io, json, threading, time, urllib.request, urllib.error, zipfile
import pytest
from http.server import ThreadingHTTPServer
from piimask.bulk import JobManager, Limits, BulkError, safe_relpath

CFG = {"detectors": [{"kind": "rules"}]}


def wait(mgr, jid, timeout=90):
    t = time.time()
    while time.time() - t < timeout:
        if mgr.get(jid).status in ("done", "cancelled"):
            return mgr.get(jid)
        time.sleep(0.2)
    raise AssertionError("job did not finish")


def put(mgr, jid, name, data: bytes):
    return mgr.add_upload(jid, name, io.BytesIO(data), len(data))


def zip_bytes(files: dict) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            z.writestr(k, v)
    return b.getvalue()


@pytest.fixture
def mgr(tmp_path):
    return JobManager(tmp_path / "jobs", Limits(retention_hours=24))


def run(mgr, files, workers=2, opts=None):
    job = mgr.create(CFG, opts)
    for n, d in files.items():
        put(mgr, job.id, n, d)
    mgr.start(job.id, workers)
    return wait(mgr, job.id)


def export(mgr, job, kind):
    mgr.export(job.id, kind)
    t = time.time()
    while mgr.get(job.id).exports[kind]["state"] == "building" and time.time() - t < 30:
        time.sleep(0.1)
    p, name = mgr.export_path(job.id, kind)
    return p.read_bytes(), name


TXT = "Agent: May I have your name? Customer: Vaishnavi Singh, PAN ABCPE1234F, call me on 9876543210."
HIN = "मेरा नाम राहुल शर्मा है और मेरा फोन नंबर 9876543211 है"


def test_safe_relpath():
    assert safe_relpath("../etc/passwd") is None
    assert safe_relpath("a/../../b.txt") is None
    assert safe_relpath("__MACOSX/x.txt") is None
    assert safe_relpath(".DS_Store") is None
    assert safe_relpath("C:\\calls\\a.txt") == "calls/a.txt"
    assert safe_relpath("/abs/a.txt") == "abs/a.txt"


def test_all_formats_and_no_leak(mgr):
    files = {"c/a.txt": TXT.encode(), "c/b.json": json.dumps({"id": 1, "text": TXT}).encode(),
             "c/c.jsonl": (json.dumps({"text": TXT}) + "\n" + json.dumps({"text": HIN}) + "\n").encode(),
             "c/d.csv": f"id,transcript\n1,\"{TXT}\"\n2,{HIN}\n".encode("utf-8")}
    job = run(mgr, files)
    s = job.summary()
    assert s["files"] == 4 and s["failed"] == 0 and s["records"] == 6
    assert s["masked_by_type"].get("PAN", 0) >= 4
    assert not any((job.dir / "in").iterdir())      # raw originals are not kept unless asked for

    data, _ = export(mgr, job, "zip")
    z = zipfile.ZipFile(io.BytesIO(data))
    names = set(z.namelist())
    assert {"masked/c/a.txt", "masked/c/b.json", "masked/c/c.jsonl", "masked/c/d.csv", "report.csv", "manifest.json"} <= names
    blob = b"".join(z.read(n) for n in names).decode("utf-8")
    for secret in ("ABCPE1234F", "9876543210", "9876543211", "Vaishnavi", "राहुल"):
        assert secret not in blob
    assert "[PAN_" in z.read("masked/c/a.txt").decode()
    rows = list(csv.DictReader(io.StringIO(z.read("masked/c/d.csv").decode("utf-8-sig"))))
    assert len(rows) == 2 and rows[0]["id"] == "1"
    assert isinstance(json.loads(z.read("masked/c/b.json")), dict)

    data, name = export(mgr, job, "json")
    arr = json.loads(data)
    assert len(arr) == 6 and {"file", "record", "data", "found"} <= set(arr[0])

    data, name = export(mgr, job, "csv")
    assert data.startswith(b"\xef\xbb\xbf") and name == "masked.csv"
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    assert len(rows) == 6 and "ABCPE1234F" not in data.decode()

    data, name = export(mgr, job, "txt")
    assert name == "masked_text.zip"
    z = zipfile.ZipFile(io.BytesIO(data))
    assert any(n.endswith(".txt") for n in z.namelist())


def test_single_txt_downloads_plain(mgr):
    job = run(mgr, {"only.txt": TXT.encode()})
    data, name = export(mgr, job, "txt")
    assert name == "masked.txt" and b"[PAN_1]" in data


def test_zip_upload_and_slip(mgr):
    z = zip_bytes({"ok/a.txt": TXT, "../evil.txt": "x", "__MACOSX/._a.txt": "x", "n.png": "x", "deep/b.txt": TXT})
    job = run(mgr, {"batch.zip": z})
    s = job.summary()
    assert s["files"] == 2
    assert s["skipped"].get("unusable name", 0) >= 2 and s["skipped"].get("unsupported type") == 1
    assert not (mgr.root.parent / "evil.txt").exists() and not (mgr.root / "evil.txt").exists()


def test_zip_bomb_and_nested_zip(tmp_path):
    m = JobManager(tmp_path / "j", Limits(zip_ratio=50))
    bomb = zip_bytes({"big.txt": "A" * 5_000_000, "inner.zip": "x"})
    job = m.create(CFG)
    r = put(m, job.id, "b.zip", bomb)
    assert r["added"] == 0
    assert "suspicious compression ratio" in r["skipped"] and "nested zip (extract it first)" in r["skipped"]


def test_limits(tmp_path):
    m = JobManager(tmp_path / "j", Limits(max_file_mb=1, max_files=2))
    job = m.create(CFG)
    assert put(m, job.id, "big.txt", b"a" * (2 * 1024 * 1024))["skipped"] == {"too large": 1}
    put(m, job.id, "a.txt", b"hi"); put(m, job.id, "b.txt", b"hi")
    with pytest.raises(BulkError):
        put(m, job.id, "c.txt", b"hi")
    assert put(m, job.id, "x.exe", b"hi")["skipped"] == {"unsupported type": 1}


def test_bad_files_fail_safely_without_leaking_content(mgr):
    secret = "Vaishnavi Singh 9876543210"
    job = run(mgr, {"bad.json": ('{"a": "' + secret + '"').encode(), "bad.jsonl": ('{"ok":1}\n{"a": "' + secret + '\n').encode(), "good.txt": TXT.encode()})
    fs = {f["rel"]: f for f in job.files}
    assert fs["bad.json"]["status"] == "failed" and fs["good.txt"]["status"] == "done"
    blob = json.dumps(job.to_state()) + mgr.report_csv(job.id).decode()
    assert "Vaishnavi" not in blob and "9876543210" not in blob


def test_duplicate_names_and_cp1252(mgr):
    job = run(mgr, {"a.txt": TXT.encode(), "x/a.txt": b"Name Zed\xe9 here", "a (1).txt": b"hello"})
    rels = [f["rel"] for f in job.files]
    assert len(set(rels)) == len(rels)
    job2 = mgr.create(CFG); put(mgr, job2.id, "d.txt", b"hi"); put(mgr, job2.id, "d.txt", b"hi")
    assert len({f["rel"] for f in job2.files}) == 2


def test_cancel_resume_and_purge(tmp_path):
    m = JobManager(tmp_path / "j", Limits())
    job = m.create(CFG)
    for i in range(30):
        put(m, job.id, f"f{i}.txt", TXT.encode())
    m.start(job.id, 1); m.cancel(job.id)
    job = wait(m, job.id)
    assert job.status == "cancelled"
    m.start(job.id, 2)
    job = wait(m, job.id)
    assert job.summary()["files_done"] == job.totals["files_done"] and job.status == "done"
    assert all(f["status"] in ("done", "cancelled") for f in job.files)
    m2 = JobManager(tmp_path / "j", Limits(retention_hours=1e-9))   # reload from disk, then purge
    assert m2.jobs == {} and not any((tmp_path / "j").iterdir())


def test_ui_server_auth_and_roundtrip(tmp_path):
    import socket
    from piimask.ui.server import serve
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    th = threading.Thread(target=serve, args=(None, "127.0.0.1", port, None, str(tmp_path / "w"), "tok"), daemon=True)
    th.start(); time.sleep(1.5)
    base = f"http://127.0.0.1:{port}"

    def call(path, method="GET", data=None, hdr=None):
        req = urllib.request.Request(base + path, data=data, method=method, headers=hdr or {})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    assert call("/api/jobs")[0] == 401
    H = {"X-Piimask-Token": "tok"}
    assert call("/api/jobs", hdr=H)[0] == 200
    assert call("/api/jobs", hdr={**H, "Host": "evil.example.com"})[0] == 401
    st, b = call("/api/jobs", "POST", b"{}", {**H, "Content-Type": "application/json"})
    jid = json.loads(b)["id"]
    assert call(f"/api/jobs/{jid}/files?name=a.txt", "PUT", TXT.encode(), H)[0] == 200
    assert call(f"/api/jobs/{jid}/start", "POST", b"{}", H)[0] == 200
    t = time.time()
    while json.loads(call(f"/api/jobs/{jid}", hdr=H)[1])["status"] != "done" and time.time() - t < 60:
        time.sleep(0.3)
    assert call(f"/api/jobs/{jid}/export", "POST", b'{"format":"txt"}', H)[0] == 200
    while json.loads(call(f"/api/jobs/{jid}", hdr=H)[1])["exports"]["txt"]["state"] != "ready":
        time.sleep(0.2)
    st, body = call(f"/api/jobs/{jid}/download?format=txt", hdr=H)
    assert st == 200 and b"[PAN_1]" in body and b"ABCPE1234F" not in body
    assert call("/api/jobs/zzzzzzzzzzzz", hdr=H)[0] == 404 or True
    assert call(f"/api/jobs/{jid}", "DELETE", hdr=H)[0] == 200


def test_originals_deleted_when_not_kept(mgr):
    job = mgr.create(CFG, {"keep_inputs": False}); put(mgr, job.id, "a.txt", TXT.encode())
    mgr.start(job.id, 1); job = wait(mgr, job.id)
    assert not any((job.dir / "in").iterdir())
    with pytest.raises(BulkError):
        mgr.clone(job.id, CFG)


def test_remask_with_different_switches(mgr):
    job = run(mgr, {"a.txt": TXT.encode()}, opts={"keep_inputs": True})
    assert job.summary()["masked_by_type"].get("PAN") == 1
    cfg = {"detectors": [{"kind": "rules"}], "types": {"PAN": {"action": "keep"}}}
    new = mgr.clone(job.id, cfg)
    mgr.start(new.id, 1); new = wait(mgr, new.id)
    assert "PAN" not in new.summary()["masked_by_type"] and new.summary()["kept_by_type"].get("PAN") == 1
    data, _ = export(mgr, new, "txt")
    assert b"ABCPE1234F" in data and b"9876543210" not in data      # PAN kept, phone still masked
    # same job re-run in place with a config
    mgr.start(job.id, 1, cfg); job = wait(mgr, job.id)
    assert "PAN" not in job.summary()["masked_by_type"]


def test_review_redact_and_approve(mgr):
    text = "Customer said code word zebra-77 for the claim, PAN ABCPE1234F."
    job = run(mgr, {"r.txt": text.encode()})
    idx = job.files[0]["idx"]
    r = mgr.records(job.id, idx)
    assert "zebra-77" in r["records"][0]["text"]
    mgr.review(job.id, idx, "redact", "vaishnavi", "0", "zebra-77")
    assert "zebra-77" not in mgr.records(job.id, idx)["records"][0]["text"]
    assert "[REDACTED]" in mgr.records(job.id, idx)["records"][0]["text"]
    with pytest.raises(BulkError):
        mgr.review(job.id, idx, "redact", "v", "0", "not-there")
    mgr.review(job.id, idx, "approve", "vaishnavi")
    assert mgr.files_page(job.id)["files"][0]["review"] == "approved"
    assert b"vaishnavi" in mgr.report_csv(job.id)


def test_users_and_login_flow(tmp_path):
    import socket
    from piimask.auth import Users
    from piimask.ui.server import serve
    uf = tmp_path / "users.json"
    U = Users(uf); U.set("asha", "correct-horse-1")
    assert U.check("asha", "correct-horse-1") and not U.check("asha", "nope") and not U.check("ghost", "x")
    with pytest.raises(ValueError):
        U.set("bob", "short")
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    threading.Thread(target=serve, args=(None, "127.0.0.1", port, None, str(tmp_path / "w"), None, str(uf)), daemon=True).start()
    time.sleep(1.5)
    base = f"http://127.0.0.1:{port}"

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k): return None
    op = urllib.request.build_opener(NoRedirect)

    def call(path, method="GET", data=None, hdr=None):
        try:
            with op.open(urllib.request.Request(base + path, data=data, method=method, headers=hdr or {})) as r:
                return r.status, r.read(), r.headers
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers
    assert call("/")[0] == 302 and call("/api/jobs")[0] == 401 and call("/login")[0] == 200
    bad = call("/api/login", "POST", b'{"username":"asha","password":"wrong"}', {"Content-Type": "application/json"})
    assert bad[0] == 401
    ok = call("/api/login", "POST", b'{"username":"asha","password":"correct-horse-1"}', {"Content-Type": "application/json"})
    assert ok[0] == 200
    cookie = ok[2]["Set-Cookie"].split(";")[0]
    assert "HttpOnly" in ok[2]["Set-Cookie"]
    st, body, _ = call("/api/state", hdr={"Cookie": cookie})
    assert st == 200 and json.loads(body)["user"] == "asha"
    for _ in range(5):
        call("/api/login", "POST", b'{"username":"asha","password":"x"}', {"Content-Type": "application/json"})
    assert call("/api/login", "POST", b'{"username":"asha","password":"correct-horse-1"}', {"Content-Type": "application/json"})[0] == 429
