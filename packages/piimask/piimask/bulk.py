"""Bulk masking: upload many transcripts, mask them in the background, export in the format you need.

Design notes
  * Constant memory. Each input file is read as a stream of records and each masked record is written straight to
    disk (``out/<n>.jsonl``). Exports are built from those files, so job size is limited by disk, not RAM.
  * Original transcripts are deleted from the job folder once processed, masked or failed (``keep_inputs`` to override).
    Masked results are purged after ``retention_hours``. Nothing but counts and file names appears in status,
    reports or error messages.
  * Workers are processes (CPU bound). When a learned model is configured, one worker is used by default: every
    worker would load its own copy of the weights.
  * A job survives a restart: state lives in ``job.json``; interrupted files are re-queued by ``start`` (resume).
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import secrets
import shutil
import sys
import threading
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

SUPPORTED = {".txt": "txt", ".text": "txt", ".json": "json", ".jsonl": "jsonl", ".ndjson": "jsonl", ".csv": "csv", ".tsv": "csv"}
LOW_CONFIDENCE = 0.6          # masked spans below this are counted as "worth a look"
EXPORT_FORMATS = ("zip", "json", "csv", "txt")
_MAX_REL = 240


@dataclass
class Limits:
    max_file_mb: int = 250          # per uploaded file (and per file inside a zip)
    max_json_mb: int = 100          # a single .json is parsed whole; use .jsonl for anything bigger
    max_files: int = 100_000
    max_job_gb: int = 30            # total bytes accepted into one job
    zip_ratio: int = 1000           # refuse members that expand more than this (zip bombs)
    retention_hours: float = 0.0       # 0 = keep forever; set e.g. 24 to auto-delete

    @classmethod
    def from_env(cls) -> "Limits":
        g = lambda k, d: type(d)(os.environ.get(f"PIIMASK_{k.upper()}", d))
        return cls(g("max_file_mb", 250), g("max_json_mb", 100), g("max_files", 100_000), g("max_job_gb", 30),
                   g("zip_ratio", 1000), g("retention_hours", 0.0))


class BulkError(ValueError):
    """A problem the user can act on; the message is safe to show (never contains transcript text)."""


# names and formats
def safe_relpath(name: str) -> str | None:
    """Normalise an uploaded name to a relative POSIX path. None when it is unusable or tries to escape."""
    name = (name or "").replace("\\", "/").strip()
    name = re.sub(r"^[A-Za-z]:", "", name)
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    if any(p.startswith(".") or p == "__MACOSX" for p in parts):   # .DS_Store, __MACOSX, dotfiles
        return None
    rel = "/".join(re.sub(r"[\x00-\x1f]", "", p) for p in parts)
    return rel[-_MAX_REL:] if len(rel) > _MAX_REL else rel


def file_format(rel: str) -> str | None:
    return SUPPORTED.get(PurePosixPath(rel).suffix.lower())


def _decode_params(path: Path) -> tuple[str, str]:
    """(encoding, note). BOM wins; otherwise strict UTF-8 on the first 256 KB, else Windows-1252."""
    with open(path, "rb") as f:
        head = f.read(262144)
    if head.startswith(b"\xff\xfe") or head.startswith(b"\xfe\xff"):
        return "utf-16", ""
    if head.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig", ""
    try:
        head.decode("utf-8")
    except UnicodeDecodeError as e:
        if e.start < len(head) - 4:          # a genuine bad byte, not a multi-byte character cut by the window
            return "cp1252", "decoded as Windows-1252"
    return "utf-8", ""


# reading and writing records
def read_records(path: Path, fmt: str, limits: Limits, meta: dict) -> Iterator[tuple[str, Any]]:
    enc, note = _decode_params(path)
    if note:
        meta["note"] = note
    if fmt == "txt":
        yield "0", path.read_text(encoding=enc, errors="replace")
    elif fmt == "jsonl":
        with open(path, encoding=enc, errors="replace") as f:
            for i, line in enumerate(f):
                if line.strip():
                    try:
                        yield str(i), json.loads(line)
                    except json.JSONDecodeError:
                        raise BulkError(f"invalid JSON on line {i + 1}") from None
    elif fmt == "json":
        if path.stat().st_size > limits.max_json_mb * 1024 * 1024:
            raise BulkError(f"JSON file larger than {limits.max_json_mb} MB; convert it to .jsonl (one record per line)")
        try:
            doc = json.loads(path.read_text(encoding=enc, errors="replace"))
        except json.JSONDecodeError as e:
            raise BulkError(f"invalid JSON (line {e.lineno}, column {e.colno})") from None
        if isinstance(doc, list):
            meta["json_top"] = "list"
            for i, r in enumerate(doc):
                yield str(i), r
        else:
            meta["json_top"] = "object"
            yield "0", doc
    elif fmt == "csv":
        csv.field_size_limit(2**31 - 1)
        with open(path, encoding=enc, errors="replace", newline="") as f:
            sample = f.read(4096)
            f.seek(0)
            try:
                delim = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:
                delim = "\t" if path.suffix.lower() == ".tsv" else ","
            meta["delimiter"] = delim
            rd = csv.DictReader(f, delimiter=delim, restkey="_extra")
            for i, row in enumerate(rd):
                yield str(i), row
    else:
        raise BulkError("unsupported file type")


def to_plain(data: Any) -> str:
    if isinstance(data, str):
        return data
    if isinstance(data, dict):
        return "\n".join(f"{k}: {to_plain(v)}" for k, v in data.items() if v not in (None, ""))
    if isinstance(data, list):
        return "\n".join(to_plain(v) for v in data)
    return "" if data is None else str(data)


# worker process
_MASKER = None


def _init_worker(cfg_dict: dict):
    global _MASKER
    from .config import Config
    from .engine import Masker
    _MASKER = Masker(Config.from_dict(cfg_dict))


def _safe_error(e: Exception) -> str:
    if isinstance(e, BulkError):
        return str(e)[:160]
    return f"processing error ({type(e).__name__})"        # never echo e.args: it can contain transcript text


def process_file(job_dir: str, idx: int, rel: str, fmt: str, keep_input: bool, max_json_mb: int) -> dict:
    """Mask one input file. Returns counts only."""
    from .engine import EntityTable, MASK
    m = _MASKER
    t0 = time.perf_counter()
    jd = Path(job_dir)
    src, dst, meta_p = jd / "in" / str(idx), jd / "out" / f"{idx}.jsonl", jd / "out" / f"{idx}.meta.json"
    by_type: dict[str, int] = {}
    kept: dict[str, int] = {}
    stats = {"idx": idx, "records": 0, "leaks": 0, "low": 0, "longnum": 0}
    meta: dict = {"format": fmt}
    try:
        shared = EntityTable.for_config(m.cfg) if m.cfg.scope == "file" else None
        limits = Limits(max_json_mb=max_json_mb)
        tmp = dst.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as out:
            for rid, rec in read_records(src, fmt, limits, meta):
                r = m.mask_record(rec, rid, shared)
                summ: dict[str, int] = {}
                for e in r["entities"]:
                    if e["action"] == MASK:
                        summ[e["type"]] = summ.get(e["type"], 0) + 1
                        by_type[e["type"]] = by_type.get(e["type"], 0) + 1
                        if e["score"] < LOW_CONFIDENCE and e.get("source") != "key-hint":
                            stats["low"] += 1
                    else:
                        kept[e["type"]] = kept.get(e["type"], 0) + 1
                lk = sum(v for k, v in r["leak_suspects"].items() if k != "LONG_NUMBER")
                stats["longnum"] += r["leak_suspects"].get("LONG_NUMBER", 0)     # kept on purpose (invoice, ticket, claim ids): informational
                stats["leaks"] += lk
                stats["records"] += 1
                out.write(json.dumps({"id": rid, "data": r["data"], "found": summ, "leaks": r["leak_suspects"]}, ensure_ascii=False) + "\n")
        os.replace(tmp, dst)
        meta_p.write_text(json.dumps(meta), encoding="utf-8")
        stats.update(status="check" if stats["leaks"] else "done", by_type=by_type, kept=kept, note=meta.get("note", ""))
    except Exception as e:                                       # one bad file must not stop the job
        stats.update(status="failed", error=_safe_error(e), by_type=by_type, kept=kept)
        dst.with_suffix(".tmp").unlink(missing_ok=True)
    if not keep_input:
        src.unlink(missing_ok=True)
    stats["ms"] = round((time.perf_counter() - t0) * 1000)
    return stats


# jobs
class Job:
    def __init__(self, jid: str, root: Path, cfg_dict: dict, opts: dict):
        self.id, self.dir = jid, root / jid
        self.cfg_dict, self.opts = cfg_dict, opts
        self.created = time.time()
        self.started: float | None = None
        self.finished: float | None = None
        self.status = "uploading"                      # uploading | queued | running | done | cancelled
        self.files: list[dict] = []
        self.skipped: dict[str, int] = {}
        self.exports: dict[str, dict] = {}
        self.upload_bytes = 0
        self.lock = threading.RLock()
        self.cancel_flag = threading.Event()
        self.totals = {"records": 0, "leaks": 0, "low": 0, "by_type": {}, "kept": {}, "bytes_done": 0, "files_done": 0, "failed": 0}
        self._saved = 0.0

    # persistence ------------------------------------------------------------------------------
    def to_state(self) -> dict:
        return {"id": self.id, "created": self.created, "started": self.started, "finished": self.finished,
                "status": self.status, "files": self.files, "skipped": self.skipped, "exports": self.exports,
                "upload_bytes": self.upload_bytes, "totals": self.totals, "cfg": self.cfg_dict, "opts": self.opts}

    def save(self, force: bool = False):
        now = time.time()
        if not force and now - self._saved < 2:
            return
        with self.lock:
            tmp = self.dir / "job.json.tmp"
            tmp.write_text(json.dumps(self.to_state()), encoding="utf-8")
            os.replace(tmp, self.dir / "job.json")
            self._saved = now

    @classmethod
    def load(cls, root: Path, jid: str) -> "Job | None":
        try:
            st = json.loads((root / jid / "job.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        j = cls(jid, root, st["cfg"], st["opts"])
        j.created, j.started, j.finished = st["created"], st.get("started"), st.get("finished")
        j.status, j.files, j.skipped = st["status"], st["files"], st.get("skipped", {})
        j.exports, j.upload_bytes, j.totals = st.get("exports", {}), st.get("upload_bytes", 0), st["totals"]
        if j.status == "running":                       # the server stopped mid-run
            j.status = "interrupted"
            for f in j.files:
                if f["status"] == "running":
                    f["status"] = "queued"
        return j

    # views ------------------------------------------------------------------------------------
    def summary(self) -> dict:
        with self.lock:
            n = len(self.files)
            done = self.totals["files_done"]
            total_bytes = sum(f["size"] for f in self.files)
            elapsed = ((self.finished or time.time()) - self.started) if self.started else 0
            rate = self.totals["bytes_done"] / elapsed if elapsed > 1 else 0
            eta = (total_bytes - self.totals["bytes_done"]) / rate if rate and self.status == "running" else None
            return {"id": self.id, "status": self.status, "created": self.created, "files": n, "files_done": done,
                    "failed": self.totals["failed"], "needs_check": sum(1 for f in self.files if f["status"] == "check" and not f.get("review")),
                    "bytes": total_bytes, "bytes_done": self.totals["bytes_done"], "records": self.totals["records"],
                    "masked_by_type": self.totals["by_type"], "kept_by_type": self.totals["kept"],
                    "leak_suspects": self.totals["leaks"], "low_confidence": self.totals["low"],
                    "elapsed_s": round(elapsed, 1), "eta_s": round(eta) if eta is not None else None,
                    "files_per_s": round(done / elapsed, 2) if elapsed > 1 else None,
                    "skipped": self.skipped, "exports": self.exports, "workers": self.opts.get("_workers"),
                    "model": self.opts.get("_model"), "keep_inputs": self.opts.get("keep_inputs", False)}


class JobManager:
    def __init__(self, workdir: str | Path, limits: Limits | None = None):
        self.root = Path(workdir).expanduser()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(self.root, 0o700)
        except OSError:
            pass
        self.limits = limits or Limits.from_env()
        self._settings_path = self.root / "settings.json"
        try:
            st = json.loads(self._settings_path.read_text(encoding="utf-8"))
            if "retention_hours" in st:
                self.limits.retention_hours = float(st["retention_hours"])
        except (OSError, ValueError):
            pass
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        for d in self.root.iterdir():
            if d.is_dir():
                j = Job.load(self.root, d.name)
                if j:
                    self.jobs[j.id] = j
        self.purge()
        threading.Thread(target=self._purge_loop, daemon=True).start()

    def settings(self) -> dict:
        return {"retention_hours": self.limits.retention_hours}

    def set_retention(self, hours: float):
        if hours < 0 or hours > 24 * 3650:
            raise BulkError("retention must be between 0 (keep forever) and 3650 days")
        self.limits.retention_hours = float(hours)
        self._settings_path.write_text(json.dumps({"retention_hours": float(hours)}), encoding="utf-8")
        self.purge()

    # lifecycle --------------------------------------------------------------------------------
    def create(self, cfg_dict: dict, opts: dict | None = None) -> Job:
        jid = secrets.token_hex(6)
        job = Job(jid, self.root, cfg_dict, dict(opts or {}))
        for sub in ("in", "out", "export"):
            (job.dir / sub).mkdir(parents=True, exist_ok=True, mode=0o700)
        with self.lock:
            self.jobs[jid] = job
        job.save(force=True)
        return job

    def get(self, jid: str) -> Job:
        j = self.jobs.get(jid)
        if not j:
            raise BulkError("job not found (it may have been deleted or expired)")
        return j

    def delete(self, jid: str):
        job = self.get(jid)
        job.cancel_flag.set()
        with self.lock:
            self.jobs.pop(jid, None)
        shutil.rmtree(job.dir, ignore_errors=True)

    def purge(self):
        if self.limits.retention_hours <= 0:
            return
        cutoff = time.time() - self.limits.retention_hours * 3600
        for jid, j in list(self.jobs.items()):
            if j.status in ("done", "cancelled", "interrupted") and (j.finished or j.created) < cutoff:
                self.delete(jid)
        for d in self.root.iterdir():            # folders with no readable state
            if d.is_dir() and d.name not in self.jobs and d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)

    def _purge_loop(self):
        while True:
            time.sleep(600)
            try:
                self.purge()
            except Exception:
                pass

    # upload -----------------------------------------------------------------------------------
    def add_upload(self, jid: str, name: str, stream, length: int) -> dict:
        """Accept one uploaded file (or zip) from a stream. Returns {"added": n, "skipped": {reason: n}}."""
        job = self.get(jid)
        if job.status not in ("uploading", "queued"):
            raise BulkError("this job already started; create a new job to add files")
        rel = safe_relpath(name)
        if rel is None:
            self._skip(job, "unusable name")
            return {"added": 0, "skipped": {"unusable name": 1}}
        L = self.limits
        if length > L.max_file_mb * 1024 * 1024:
            self._skip(job, "too large")
            self._drain(stream, length)
            return {"added": 0, "skipped": {"too large": 1}}
        if job.upload_bytes + length > L.max_job_gb * 1024**3:
            self._drain(stream, length)
            raise BulkError(f"job limit of {L.max_job_gb} GB reached; start this job and upload the rest as a second job")
        is_zip = rel.lower().endswith(".zip")
        fmt = None if is_zip else file_format(rel)
        if not is_zip and fmt is None:
            self._skip(job, "unsupported type")
            self._drain(stream, length)
            return {"added": 0, "skipped": {"unsupported type": 1}}
        with job.lock:
            if len(job.files) >= L.max_files:
                self._drain(stream, length)
                raise BulkError(f"job limit of {L.max_files} files reached")
            idx = job.opts.get("_next", 0)
            job.opts["_next"] = idx + 1
            tmp = job.dir / "in" / (f"_zip{secrets.token_hex(3)}.zip" if is_zip else f"{idx}.part")
            if not is_zip:
                job.files.append({"idx": idx, "rel": rel, "size": 0, "fmt": fmt, "status": "uploading"})
        written = 0
        with open(tmp, "wb") as out:
            while written < length:
                chunk = stream.read(min(1 << 20, length - written))
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
        if written != length:
            tmp.unlink(missing_ok=True)
            if not is_zip:
                self._drop(job, idx)
            raise BulkError("upload was cut off; retry this file")
        with job.lock:
            job.upload_bytes += written
        if is_zip:
            try:
                return self._extract_zip(job, tmp)
            finally:
                tmp.unlink(missing_ok=True)
        os.replace(tmp, job.dir / "in" / str(idx))
        with job.lock:
            rec = next(f for f in job.files if f["idx"] == idx)
            rec["size"], rec["status"] = written, "queued"
            rec["rel"] = self._unique_rel(job, rel, exclude=idx)
        job.save()
        return {"added": 1, "skipped": {}}

    def _unique_rel(self, job: Job, rel: str, exclude: int) -> str:
        names = {f["rel"] for f in job.files if f["idx"] != exclude}
        if rel not in names:
            return rel
        p = PurePosixPath(rel)
        n = 2
        while f"{p.parent / (p.stem + f' ({n})' + p.suffix)}".lstrip("./") in names:
            n += 1
        return f"{p.parent / (p.stem + f' ({n})' + p.suffix)}".lstrip("./")

    def _drop(self, job: Job, idx: int):
        with job.lock:
            job.files = [f for f in job.files if f["idx"] != idx]

    def _skip(self, job: Job, reason: str, n: int = 1):
        with job.lock:
            job.skipped[reason] = job.skipped.get(reason, 0) + n

    @staticmethod
    def _drain(stream, length: int):
        left = length
        while left > 0:
            c = stream.read(min(1 << 20, left))
            if not c:
                break
            left -= len(c)

    def _extract_zip(self, job: Job, zpath: Path) -> dict:
        L = self.limits
        added, skipped = 0, {}

        def skip(reason):
            skipped[reason] = skipped.get(reason, 0) + 1
            self._skip(job, reason)

        try:
            zf = zipfile.ZipFile(zpath)
        except zipfile.BadZipFile:
            raise BulkError("this .zip file is damaged or not a zip archive") from None
        with zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                rel = safe_relpath(info.filename)
                if rel is None:
                    skip("unusable name"); continue
                if rel.lower().endswith(".zip"):
                    skip("nested zip (extract it first)"); continue
                fmt = file_format(rel)
                if fmt is None:
                    skip("unsupported type"); continue
                if info.file_size > L.max_file_mb * 1024 * 1024:
                    skip("too large"); continue
                if info.file_size > (1 << 20) and info.file_size / max(info.compress_size, 1) > L.zip_ratio:
                    skip("suspicious compression ratio"); continue
                with job.lock:
                    if len(job.files) >= L.max_files or job.upload_bytes + info.file_size > L.max_job_gb * 1024**3:
                        raise BulkError("job size limit reached while reading the zip")
                    idx = job.opts.get("_next", 0)
                    job.opts["_next"] = idx + 1
                    job.files.append({"idx": idx, "rel": rel, "size": 0, "fmt": fmt, "status": "uploading"})
                dst = job.dir / "in" / str(idx)
                n = 0
                with zf.open(info) as src, open(dst, "wb") as out:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        n += len(chunk)
                        if n > L.max_file_mb * 1024 * 1024:      # the header lied about the size
                            break
                        out.write(chunk)
                if n > L.max_file_mb * 1024 * 1024:
                    dst.unlink(missing_ok=True)
                    self._drop(job, idx)
                    skip("too large"); continue
                with job.lock:
                    job.upload_bytes += n
                    rec = next(f for f in job.files if f["idx"] == idx)
                    rec["size"], rec["status"] = n, "queued"
                    rec["rel"] = self._unique_rel(job, rel, exclude=idx)
                added += 1
        job.save()
        return {"added": added, "skipped": skipped}

    # run --------------------------------------------------------------------------------------
    def start(self, jid: str, workers: int | None = None, cfg_dict: dict | None = None) -> Job:
        job = self.get(jid)
        with job.lock:
            if cfg_dict:
                job.cfg_dict = cfg_dict
            if job.status == "running":
                return job
            if job.status in ("done", "cancelled") and cfg_dict:    # re-run in place with new settings
                for f in job.files:
                    if f["status"] in ("done", "check", "failed", "cancelled") and (job.dir / "in" / str(f["idx"])).exists():
                        f["status"] = "queued"; f.pop("review", None); f.pop("error", None)
                job.totals = {"records": 0, "leaks": 0, "low": 0, "by_type": {}, "kept": {}, "bytes_done": 0, "files_done": 0, "failed": 0}
                job.started = None
            for f in job.files:                                # resume: cancelled and interrupted files go back in the queue
                if f["status"] in ("cancelled", "interrupted"):
                    f["status"] = "queued"
            if not any(f["status"] == "queued" for f in job.files):
                raise BulkError("no files to process in this job")
            for f in job.files:
                if f["status"] == "uploading":              # an upload that never finished
                    f["status"] = "failed"; f["error"] = "upload incomplete"
            has_model = any(d.get("kind") in ("hf", "gliner", "spacy") for d in job.cfg_dict.get("detectors", []))
            auto = 1 if has_model else max(1, min((os.cpu_count() or 2) - 1, 8))
            n = max(1, min(int(workers or job.opts.get("workers") or auto), 16))
            job.opts["_workers"] = n
            job.opts["_model"] = next((d.get("model") or d.get("kind") for d in job.cfg_dict["detectors"] if d.get("kind") in ("hf", "gliner", "spacy")), None)
            job.status, job.started, job.finished = "running", job.started or time.time(), None
            job.cancel_flag.clear()
            for kind in list(job.exports):
                job.exports.pop(kind)
            shutil.rmtree(job.dir / "export", ignore_errors=True)
            (job.dir / "export").mkdir(mode=0o700)
        job.save(force=True)
        threading.Thread(target=self._run, args=(job, n), daemon=True).start()
        return job

    def clone(self, jid: str, cfg_dict: dict) -> Job:
        """New job from the kept originals of an old one, so the same files can be masked with different type switches."""
        old = self.get(jid)
        new = self.create(cfg_dict, {k: v for k, v in old.opts.items() if k in ("keep_inputs", "workers")})
        n = 0
        for f in old.files:
            src = old.dir / "in" / str(f["idx"])
            if not src.exists():
                continue
            dst = new.dir / "in" / str(n)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copyfile(src, dst)
            new.files.append({"idx": n, "rel": f["rel"], "size": f["size"], "fmt": f["fmt"], "status": "queued"})
            n += 1
        if not n:
            self.delete(new.id)
            raise BulkError("the original files were not kept for this batch, so it cannot be re-masked")
        new.opts["_next"] = n
        new.upload_bytes = sum(f["size"] for f in new.files)
        new.save(force=True)
        return new

    def cancel(self, jid: str):
        self.get(jid).cancel_flag.set()

    def _run(self, job: Job, workers: int):
        import multiprocessing as mp
        keep = job.opts.get("keep_inputs", False)
        window = max(4, workers * 3)
        pending: dict = {}
        queue = [f for f in job.files if f["status"] == "queued"]
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                     initializer=_init_worker, initargs=(job.cfg_dict,)) as pool:
                while queue or pending:
                    while queue and len(pending) < window and not job.cancel_flag.is_set():
                        f = queue.pop(0)
                        with job.lock:
                            f["status"] = "running"
                        pending[pool.submit(process_file, str(job.dir), f["idx"], f["rel"], f["fmt"], keep, self.limits.max_json_mb)] = f
                    if job.cancel_flag.is_set():
                        queue.clear()
                    if not pending:
                        break
                    done, _ = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
                    for fut in done:
                        f = pending.pop(fut)
                        try:
                            self._record(job, f, fut.result())
                        except Exception as e:           # a worker died (out of memory, killed)
                            self._record(job, f, {"status": "failed", "error": _safe_error(e), "records": 0, "leaks": 0, "low": 0,
                                                  "by_type": {}, "kept": {}, "ms": 0})
                    job.save()
        except Exception as e:
            with job.lock:
                job.opts["_error"] = _safe_error(e)
        with job.lock:
            for f in job.files:
                if f["status"] in ("queued", "running"):
                    f["status"] = "cancelled" if job.cancel_flag.is_set() else "failed"
            job.status = "cancelled" if job.cancel_flag.is_set() else "done"
            job.finished = time.time()
        job.save(force=True)

    def _record(self, job: Job, f: dict, r: dict):
        with job.lock:
            f.update(status=r["status"], records=r.get("records", 0), ms=r.get("ms", 0), leaks=r.get("leaks", 0), low=r.get("low", 0), longnum=r.get("longnum", 0))
            if r.get("error"):
                f["error"] = r["error"]
            if r.get("note"):
                f["note"] = r["note"]
            t = job.totals
            t["files_done"] += 1
            t["bytes_done"] += f["size"]
            t["records"] += r.get("records", 0)
            t["leaks"] += r.get("leaks", 0)
            t["low"] += r.get("low", 0)
            t["failed"] += r["status"] == "failed"
            for k, v in r.get("by_type", {}).items():
                t["by_type"][k] = t["by_type"].get(k, 0) + v
            for k, v in r.get("kept", {}).items():
                t["kept"][k] = t["kept"].get(k, 0) + v

    # views ------------------------------------------------------------------------------------
    def files_page(self, jid: str, offset: int = 0, limit: int = 100, status: str = "") -> dict:
        job = self.get(jid)
        with job.lock:
            rows = [f for f in job.files if not status or (f["status"] == status) or (status == "problem" and f["status"] in ("failed", "check")) or (status == "review" and f["status"] == "check" and not f.get("review"))]
            rows.sort(key=lambda f: f["rel"])
            page = [{k: f.get(k) for k in ("idx", "rel", "size", "status", "records", "leaks", "low", "error", "note", "review", "reviewer")} for f in rows[offset:offset + limit]]
            return {"total": len(rows), "files": page}

    def sample(self, jid: str, idx: int, max_chars: int = 4000) -> dict:
        job = self.get(jid)
        p = job.dir / "out" / f"{idx}.jsonl"
        if not p.exists():
            raise BulkError("no masked output for this file yet")
        with open(p, encoding="utf-8") as f:
            line = f.readline()
        rec = json.loads(line) if line else {}
        text = to_plain(rec.get("data"))
        leaks = {k: v for k, v in rec.get("leaks", {}).items() if k != "LONG_NUMBER"}
        return {"text": text[:max_chars], "truncated": len(text) > max_chars, "found": rec.get("found", {}), "leaks": leaks,
                "long_numbers": rec.get("leaks", {}).get("LONG_NUMBER", 0)}

    def records(self, jid: str, idx: int, offset: int = 0, limit: int = 20, flagged: bool = False) -> dict:
        """Masked records of one file (for review). Only masked data is returned, never originals."""
        job = self.get(jid)
        p = job.dir / "out" / f"{idx}.jsonl"
        if not p.exists():
            raise BulkError("no masked output for this file yet")
        out, seen = [], 0
        for r in self._iter_out(job, {"idx": idx}):
            leaks = {k: v for k, v in r.get("leaks", {}).items() if k != "LONG_NUMBER"}
            if flagged and not leaks:
                continue
            if seen >= offset and len(out) < limit:
                out.append({"id": r["id"], "text": to_plain(r["data"])[:20000], "found": r["found"], "leaks": leaks,
                            "redacted": r.get("redacted", 0)})
            seen += 1
        f = next(f for f in job.files if f["idx"] == idx)
        return {"records": out, "total": seen, "file": f["rel"], "review": f.get("review")}

    def review(self, jid: str, idx: int, action: str, user: str = "", record: str = "", text: str = "") -> dict:
        """approve: mark file reviewed. redact: replace every occurrence of `text` in one record's masked output."""
        job = self.get(jid)
        f = next((f for f in job.files if f["idx"] == idx), None)
        if not f or f["status"] not in ("done", "check"):
            raise BulkError("this file has no masked output to review")
        if action == "redact":
            text = text.strip()
            if len(text) < 2:
                raise BulkError("select at least two characters to redact")
            p = job.dir / "out" / f"{idx}.jsonl"
            tmp = p.with_suffix(".rev")
            hits = 0

            def sub(o):
                nonlocal hits
                if isinstance(o, str):
                    hits += o.count(text)
                    return o.replace(text, "[REDACTED]")
                if isinstance(o, dict):
                    return {k: sub(v) for k, v in o.items()}
                if isinstance(o, list):
                    return [sub(v) for v in o]
                return o
            with open(p, encoding="utf-8") as src, open(tmp, "w", encoding="utf-8") as dst:
                for line in src:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r["id"] == record:
                        r["data"] = sub(r["data"])
                        if hits:
                            r["redacted"] = r.get("redacted", 0) + 1
                            r["leaks"] = {}
                    dst.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(tmp, p)
            if not hits:
                raise BulkError("that text was not found in this record")
            with job.lock:
                f["review"] = "redacted"; f["reviewer"] = user
                job.exports.clear()
        elif action in ("approve", "reopen"):
            with job.lock:
                if action == "approve":
                    f["review"], f["reviewer"] = "approved", user
                else:
                    f.pop("review", None); f.pop("reviewer", None)
        else:
            raise BulkError("unknown review action")
        job.save(force=True)
        return {"ok": True, "review": f.get("review")}

    def report_csv(self, jid: str) -> bytes:
        job = self.get(jid)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["file", "status", "records", "bytes", "needs_check_count", "low_confidence_count", "long_numbers_left_visible", "review", "reviewed_by", "note_or_error"])
        with job.lock:
            for f in job.files:
                w.writerow([f["rel"], f["status"], f.get("records", 0), f["size"], f.get("leaks", 0), f.get("low", 0), f.get("longnum", 0), f.get("review") or ("pending" if f["status"] == "check" else ""), f.get("reviewer", ""), f.get("error") or f.get("note") or ""])
        return b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8")

    # exports ----------------------------------------------------------------------------------
    def export(self, jid: str, kind: str) -> dict:
        job = self.get(jid)
        if kind not in EXPORT_FORMATS:
            raise BulkError(f"format must be one of {', '.join(EXPORT_FORMATS)}")
        if job.status == "running":
            raise BulkError("wait for the job to finish (or cancel it) before exporting")
        with job.lock:
            cur = job.exports.get(kind)
            if cur and cur["state"] in ("building", "ready"):
                return cur
            job.exports[kind] = {"state": "building"}
        threading.Thread(target=self._build_export, args=(job, kind), daemon=True).start()
        return job.exports[kind]

    def export_path(self, jid: str, kind: str) -> tuple[Path, str]:
        job = self.get(jid)
        ex = job.exports.get(kind)
        if not ex or ex["state"] != "ready":
            raise BulkError("this export is not ready yet")
        return job.dir / "export" / ex["file"], ex["download_name"]

    def _build_export(self, job: Job, kind: str):
        try:
            name, ctype = {"zip": ("masked_files.zip", "zip"), "json": ("masked.json", "json"), "csv": ("masked.csv", "csv"), "txt": ("masked_text.zip", "zip")}[kind]
            dst = job.dir / "export" / name
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            done = [f for f in job.files if f["status"] in ("done", "check")]
            single_txt = False
            if kind == "zip":
                self._write_zip_same(job, done, tmp)
            elif kind == "txt":
                single_txt = self._write_zip_txt(job, done, tmp)
                if single_txt:
                    name = "masked.txt"
                    dst = job.dir / "export" / name
            elif kind == "json":
                self._write_json(job, done, tmp)
            else:
                self._write_csv(job, done, tmp)
            os.replace(tmp, dst)
            with job.lock:
                job.exports[kind] = {"state": "ready", "file": dst.name, "size": dst.stat().st_size, "download_name": dst.name, "files": len(done)}
        except Exception as e:
            with job.lock:
                job.exports[kind] = {"state": "error", "error": _safe_error(e)}
        job.save(force=True)

    @staticmethod
    def _iter_out(job: Job, f: dict) -> Iterator[dict]:
        with open(job.dir / "out" / f"{f['idx']}.jsonl", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)

    @staticmethod
    def _meta(job: Job, f: dict) -> dict:
        try:
            return json.loads((job.dir / "out" / f"{f['idx']}.meta.json").read_text(encoding="utf-8"))
        except OSError:
            return {}

    def _manifest(self, job: Job) -> str:
        s = job.summary()
        return json.dumps({"job": job.id, "created": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(job.created)),
                           "client": job.cfg_dict.get("client"), "languages": job.cfg_dict.get("languages"),
                           "detectors": job.cfg_dict.get("detectors"), "masked_types": [t for t, r in job.cfg_dict.get("types", {}).items()
                                                                                          if (r if isinstance(r, str) else r.get("action")) == "mask"],
                           "files": s["files"], "records": s["records"], "masked_by_type": s["masked_by_type"],
                           "needs_check": s["needs_check"], "failed": s["failed"], "skipped": s["skipped"]}, indent=2, ensure_ascii=False)

    def _write_zip_same(self, job: Job, done: list[dict], dst: Path):
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as z:
            for f in done:
                meta, fmt = self._meta(job, f), f["fmt"]
                recs = self._iter_out(job, f)
                rel = "masked/" + f["rel"]
                if fmt == "txt":
                    z.writestr(rel, to_plain(next(recs)["data"]))
                elif fmt == "jsonl":
                    with z.open(rel, "w") as w:
                        for r in recs:
                            w.write((json.dumps(r["data"], ensure_ascii=False) + "\n").encode("utf-8"))
                elif fmt == "json":
                    data = [r["data"] for r in recs]
                    z.writestr(rel, json.dumps(data if meta.get("json_top") == "list" else (data[0] if data else None), ensure_ascii=False, indent=2))
                else:
                    buf = io.StringIO(newline="")
                    w = csv.writer(buf, delimiter=meta.get("delimiter", ","))
                    cols: list[str] = []
                    for r in recs:
                        if not cols:            # keys, not the raw header line: a header can itself hold PII
                            cols = [k for k in r["data"] if k != "_extra"]
                            w.writerow(cols)
                        w.writerow(["" if v is None else v for v in list(r["data"].values())[:len(cols)]])
                    z.writestr(rel, b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8"))
            z.writestr("report.csv", self.report_csv(job.id))
            z.writestr("manifest.json", self._manifest(job))

    def _write_zip_txt(self, job: Job, done: list[dict], dst: Path) -> bool:
        """One .txt per record. Returns True (and writes a bare .txt) when there is exactly one record."""
        total = sum(f.get("records", 0) for f in done)
        if total == 1:
            r = next(self._iter_out(job, done[0]))
            dst.write_text(to_plain(r["data"]), encoding="utf-8")
            return True
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as z:
            for f in done:
                base = str(PurePosixPath(f["rel"]).with_suffix(""))
                multi = f.get("records", 0) > 1
                for r in self._iter_out(job, f):
                    z.writestr(f"masked_text/{base}{'.' + r['id'] if multi else ''}.txt", to_plain(r["data"]))
            z.writestr("report.csv", self.report_csv(job.id))
            z.writestr("manifest.json", self._manifest(job))
        return False

    def _write_json(self, job: Job, done: list[dict], dst: Path):
        """One JSON array, streamed: [{file, record, data, found}, ...]."""
        with open(dst, "w", encoding="utf-8") as out:
            out.write("[")
            first = True
            for f in done:
                for r in self._iter_out(job, f):
                    out.write(("" if first else ",") + "\n" + json.dumps({"file": f["rel"], "record": r["id"], "data": r["data"], "found": r["found"]}, ensure_ascii=False))
                    first = False
            out.write("\n]\n")

    def _write_csv(self, job: Job, done: list[dict], dst: Path):
        """One row per record: file, record, masked_text, masked_count, types, needs_check."""
        with open(dst, "w", encoding="utf-8-sig", newline="") as out:
            w = csv.writer(out)
            w.writerow(["file", "record", "masked_text", "masked_count", "types", "needs_check"])
            for f in done:
                for r in self._iter_out(job, f):
                    d = r["data"]
                    w.writerow([f["rel"], r["id"], d if isinstance(d, str) else json.dumps(d, ensure_ascii=False),
                                sum(r["found"].values()), ";".join(sorted(r["found"])), sum(v for k, v in r["leaks"].items() if k != "LONG_NUMBER")])
