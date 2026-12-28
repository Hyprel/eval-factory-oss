# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Move recordings stored as local files into the bucket named by RECORDINGS_BUCKET.

    uv run python scripts/migrate_recordings_to_gcs.py                    # dry run: report only
    uv run python scripts/migrate_recordings_to_gcs.py --apply            # upload, and point each row at its object
    uv run python scripts/migrate_recordings_to_gcs.py --project 3       # one project only
    uv run python scripts/migrate_recordings_to_gcs.py --clear-missing   # dry run of the clear (this machine's paths)
    uv run python scripts/migrate_recordings_to_gcs.py --clear-missing --confirm
    uv run python scripts/migrate_recordings_to_gcs.py --clear-foreign   # other machines' paths too (dry run)
    uv run python scripts/migrate_recordings_to_gcs.py --clear-foreign --confirm

Reads the database in DATABASE_URL. The bucket may be Google Cloud Storage or S3 (s3://name). Rows whose recording_path
is set and not in a bucket already (gs://, s3://) are looked at. A file under this
machine's recordings folder is uploaded through the app's recording store and the row updated (one commit per row; the
local file is kept); any other path is not uploaded. Clearing is a separate run, after every machine has run --apply:
--clear-missing empties the path of ElevenLabs rows (audio on the platform) whose file should be in this machine's
folder but is not, so playing them fetches the audio again; --clear-foreign also clears other machines' paths. Running
it twice does nothing new.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from sqlalchemy import select

from app import recording_store
from app.config import settings
from app.db import session_scope
from app.models import CallLog
from app.recordings import RecordingError

SAFE_ORDER = ("every machine with recordings runs --apply first; then one run of --clear-missing (or --clear-foreign) "
              "--confirm clears what is still local")


def _prefix(path: str) -> str:
    """The folder a recording path sits in: which machine, user and checkout wrote it."""
    return os.path.dirname(path) or path


def main() -> int:
    ap = argparse.ArgumentParser(description=cast(str, __doc__).split("\n\n")[0])
    ap.add_argument("--apply", action="store_true", help="upload and update rows (default: dry run)")
    ap.add_argument("--project", type=int, help="only this project's conversations")
    ap.add_argument("--clear-missing", action="store_true",
                    help="clear the path of ElevenLabs rows whose file should be in this machine's recordings folder but is not (playback re-fetches)")
    ap.add_argument("--clear-foreign", action="store_true",
                    help="as --clear-missing, and also clear ElevenLabs rows whose path is another machine's (strands their files: run --apply there first)")
    ap.add_argument("--confirm", action="store_true", help="clear the rows --clear-missing / --clear-foreign list (default: dry run)")
    args = ap.parse_args()
    clearing = args.clear_missing or args.clear_foreign
    if clearing and args.apply:
        ap.error(f"--apply and --clear-missing/--clear-foreign cannot run together: {SAFE_ORDER}")
    if args.confirm and not clearing:
        ap.error("--confirm only applies to --clear-missing or --clear-foreign (uploads use --apply)")

    if not settings.recordings_bucket:
        print("RECORDINGS_BUCKET is not set: there is no bucket to move recordings to.", file=sys.stderr)
        return 2
    if args.apply:
        recording_store.check_startup()
    store = recording_store.get_store()
    here = recording_store.LocalStore(settings.recordings_dir)
    url = settings.database.url
    scheme, bucket = recording_store.bucket_address(settings.recordings_bucket)
    mode = "APPLY" if args.apply else "CLEAR" if clearing and args.confirm else "DRY RUN"
    print(f"{mode}: {url.host}/{url.database} -> {scheme}://{bucket}/{settings.recordings_prefix}")
    print(f"this machine's recordings folder: {here.root.resolve()}")

    stmt = (select(CallLog.id, CallLog.project_id, CallLog.recording_path, CallLog.source, CallLog.call_metadata)
            .where(CallLog.recording_path != "", *(~CallLog.recording_path.startswith(f"{s}://") for s in recording_store.BUCKET_SCHEMES)).order_by(CallLog.id))
    if args.project:
        stmt = stmt.where(CallLog.project_id == args.project)
    with session_scope() as db:
        rows = db.execute(stmt).all()

    moved, failed, outside = 0, [], []
    missing, foreign = [], []  # (id, path, refetch): ours but gone / another machine's
    for row in rows:
        path = row.recording_path
        refetch = row.source == "elevenlabs" and bool((row.call_metadata or {}).get("has_audio"))
        if not here.owns(path):
            if os.path.isfile(path):  # a file on this machine, but not in the recordings folder: not ours to upload
                outside.append((row.id, path))
                print(f"  warning: call {row.id}: {path} is outside {here.root}; skipped", file=sys.stderr)
            else:
                foreign.append((row.id, path, refetch))
            continue
        if not os.path.isfile(path):
            missing.append((row.id, path, refetch))
            continue
        if not args.apply:
            moved += 1
            continue
        try:
            uri = store.put(row.project_id, row.id, Path(path).read_bytes())
        except (OSError, RecordingError) as exc:
            failed.append((row.id, path, str(exc)))
            continue
        try:
            with session_scope() as db:
                call = db.get(CallLog, row.id)
                if call is None or call.recording_path != path:  # deleted or replaced meanwhile
                    raise LookupError
                call.recording_path = uri
        except LookupError:
            store.delete(uri)
            continue
        except Exception:
            store.delete(uri)
            raise
        moved += 1
        print(f"  call {row.id}: {path} -> {uri}")

    verb = "moved" if args.apply else "would move"
    print(f"\n{len(rows)} rows with a local path: {verb} {moved}, missing from this machine's folder {len(missing)}, "
          f"other machines' {len(foreign)}, outside the folder {len(outside)}, failed {len(failed)}")
    for cid, path, err in failed:
        print(f"  failed   call {cid}: {path}: {err}")
    for cid, path, refetch in missing:
        print(f"  missing  call {cid}: {path}" + (" (ElevenLabs audio: --clear-missing clears it)" if refetch else ""))

    to_clear = [(cid, path) for cid, path, refetch in missing if refetch]
    if foreign:
        if args.clear_foreign:
            to_clear += [(cid, path) for cid, path, refetch in foreign if refetch]
            print("\nother machines' paths (folder: rows); their ElevenLabs rows with platform audio are cleared:")
        else:
            print("\nother machines' paths, left alone (folder: rows); --clear-foreign clears their ElevenLabs rows:")
        for prefix, n in sorted(Counter(_prefix(path) for _cid, path, _r in foreign).items()):
            print(f"  {prefix}: {n}")

    cleared = 0
    if clearing:
        scope = "this machine's and other machines' paths" if args.clear_foreign else "this machine's paths only"
        print(f"\n{'clearing' if args.confirm else 'would clear'} {len(to_clear)} ElevenLabs rows ({scope})")
        if not args.confirm:
            print(f"dry run: add --confirm to clear them. Safe order: {SAFE_ORDER}")
        else:
            for cid, path in to_clear:
                with session_scope() as db:
                    call = db.get(CallLog, cid)
                    if call is not None and call.recording_path == path:  # unchanged since it was listed
                        call.recording_path = ""
                        cleared += 1
            print(f"cleared {cleared} ElevenLabs rows")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
