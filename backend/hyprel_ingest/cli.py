# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""`hyprel-connector`: check a connector file on a laptop, and run a connector's `fetch` for the server: the web process
never imports connector code (contract §7.1, §7.3), and a worker reads in a process it can kill (contract B3 §4.2).

    python -m hyprel_ingest.cli check <file.py> [--rows rows.json] [--config config.json]
    python -m hyprel_ingest.cli dry-run|list|config    # for the server: one JSON request on stdin, one answer on stdout
    python -m hyprel_ingest.cli pull                   # for a worker: a request line on stdin, a line per item on stdout
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import inspect
import json
import os
import signal
import socket
import sys
from collections.abc import Iterator, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, NoReturn

from pydantic import BaseModel, SecretStr, ValidationError

from app.connectors.base import IntakeReport, Rejection
from app.evalcore.normalize import infer_capabilities
from app.evalcore.schema import Capability, Conversation

from .discover import Discovered, _entry, describe, discover, load
from .sdk import Cursor, OtlpTraces, PullConnector
from .validate import as_json, rebuild, rejection_of, validate

_PARAMETERS = {"fetch": ["self", "config", "secrets", "cursor", "cutoff"], "build": ["self", "rows", "config"]}
_PLACEHOLDERS = {"string": "sample", "integer": 1, "number": 1, "boolean": False, "array": [], "object": {}}


class WrongFile(Exception):
    """The file or its signature is wrong: exit 2."""


def _refused(*args: Any, **kwargs: Any) -> NoReturn:
    raise OSError("check runs build with no network and no database")


@contextlib.contextmanager
def _offline() -> Iterator[None]:
    targets: list[tuple[Any, str]] = [(socket.socket, "connect"), (socket.socket, "connect_ex"), (socket, "create_connection"), (socket, "getaddrinfo")]
    with contextlib.suppress(ImportError):  # libpq opens its own sockets, past the ones above
        import psycopg

        targets += [(psycopg, "connect"), (psycopg.Connection, "connect")]
    saved = [(owner, name, owner.__dict__.get(name)) for owner, name in targets]
    try:
        for owner, name in targets:
            setattr(owner, name, _refused)
        yield
    finally:
        for owner, name, value in saved:
            if value is None:
                delattr(owner, name)  # it was inherited
            else:
                setattr(owner, name, value)


def _checked(file: Path) -> list[type[PullConnector[Any]]]:
    try:
        classes = load(file)
    except (Exception, SystemExit) as exc:
        raise WrongFile(f"{file.name} did not load: {describe(exc, file.parent)}") from None
    if not classes:
        raise WrongFile(f"{file.name} has no PullConnector subclass")
    for cls in classes:
        entry = _entry(cls, file)
        if entry.error:
            raise WrongFile(f"{cls.__name__}: {entry.error}")
        print(f"Checking {entry.display_name} ({entry.name})", file=sys.stderr)
        if cls.Config.model_config.get("extra") != "forbid":
            raise WrongFile(f'{cls.__name__}.Config must set extra="forbid"')
        if not isinstance(cls.secret_names, tuple) or not all(isinstance(n, str) for n in cls.secret_names):
            raise WrongFile(f"{cls.__name__}.secret_names must be a tuple of names")
        for method, expected in _PARAMETERS.items():
            if list(inspect.signature(getattr(cls, method)).parameters) != expected:
                raise WrongFile(f"{cls.__name__}.{method} must take ({', '.join(expected)})")
        if not isinstance(getattr(cls, "sample_rows", None), list) or not cls.sample_rows:
            raise WrongFile(f"{cls.__name__}.sample_rows must hold made-up rows")
    return classes


def _config(cls: type[PullConnector[Any]], given: Any) -> BaseModel:
    """`given`, or without --config the defaults, with a placeholder in each required setting: `build` reads rows."""
    if given is None:
        fields = cls.Config.model_json_schema()
        given = {name: _PLACEHOLDERS.get(fields["properties"][name].get("type", ""), "sample") for name in fields.get("required", [])}
    try:
        return cls.Config.model_validate(given)
    except ValidationError as exc:
        raise WrongFile(f"the config is not valid: {rejection_of(exc, 1).detail}; pass --config") from None


def _plain(item: Any) -> Any:
    """A form two runs can be compared in."""
    if isinstance(item, BaseModel):
        data = item.model_dump(mode="json", warnings=False)
        if isinstance(data.get("capabilities"), list):
            data["capabilities"] = sorted(data["capabilities"])
        return data
    return item


def _otlp_rejection(item: OtlpTraces, position: int) -> Rejection | None:
    groups = item.payload.get("resourceSpans", item.payload.get("resource_spans"))
    if isinstance(groups, list):
        return None
    return Rejection(ref=f"conversation {position}", reason_code="unparseable", detail="resourceSpans: must be a list")


def _summed(report: IntakeReport, accepted: list[Conversation]) -> IntakeReport:
    if untimed := sum(all(s.start_ms is None for s in c.steps) for c in accepted):
        report.warnings.append(f"{untimed} conversations have no turn times")
    if accepted:
        seen = frozenset().union(*(infer_capabilities(c) for c in accepted))
        report.missing_capabilities = sorted(set(Capability.__args__) - seen)  # pyright: ignore[reportAttributeAccessIssue]
    return report


def check(file: Path, rows_file: Path | None, config_file: Path | None) -> int:
    with _offline():  # before the connector's module is imported
        return _check(file, rows_file, config_file)


def _check(file: Path, rows_file: Path | None, config_file: Path | None) -> int:
    report, accepted, failed, position = IntakeReport(), [], False, 0
    classes = _checked(file)
    try:
        rows = None if rows_file is None else json.loads(rows_file.read_text(encoding="utf-8"))
        given = None if config_file is None else json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise WrongFile(f"--rows or --config could not be read: {type(exc).__name__}") from None
    for cls in classes:
        config = _config(cls, given)
        runs: list[list[Any]] = []
        for _ in range(2):
            made: list[Any] = []
            runs.append(made)
            try:
                made.extend(cls().build(copy.deepcopy(cls.sample_rows if rows is None else rows), config))
            except ValidationError as exc:
                report.rejected.append(rejection_of(exc, len(made) + 1))
                break
            except (Exception, SystemExit) as exc:  # the message may quote a row
                print(f"{cls.name}: build failed: {describe(exc, file.parent)}", file=sys.stderr)
                failed = True
                break
        if len(runs) == 2 and [_plain(i) for i in runs[0]] != [_plain(i) for i in runs[1]]:
            print(f"{cls.name}: build gave different results for the same rows", file=sys.stderr)
            failed = True
        for item in runs[0]:
            position += 1
            if isinstance(item, OtlpTraces):
                rejection = _otlp_rejection(item, position)
                report.accepted += rejection is None
                report.rejected += [rejection] if rejection else []
            elif found := validate(item, None, None, position=position):
                report.rejected.append(found[0])
            else:
                made_one = rebuild(item, position)
                assert isinstance(made_one, Conversation)
                accepted.append(made_one)
                report.accepted += 1
    if not position and not report.rejected and not failed:
        print("build made no conversation from the rows", file=sys.stderr)
        failed = True
    for r in report.rejected:
        print(f"{r.ref}: {r.reason_code}: {r.detail}", file=sys.stderr)
    print(_summed(report, accepted).model_dump_json())
    return 1 if failed or report.rejected else 0


def _of_source(item: Any, source: str, agent_id: int | None) -> Any:
    """A conversation as this source's, for its agent, whatever the connector wrote there."""
    if isinstance(item, Conversation):
        return item.model_copy(update={"source_type": source, "agent_id": agent_id})
    if isinstance(item, Mapping):
        return {**item, "source_type": source, "agent_id": agent_id}
    return item


def fetch_window(request: dict[str, Any]) -> dict[str, Any]:
    """One `fetch` for the next window: at most `limit` conversations, each through the gate. Nothing is written."""
    folder = Path(request["connectors_path"])
    entry: Discovered | None = next((d for d in discover(folder) if d.name == request["connector"]), None)
    if entry is None or entry.connector is None:
        return {"error": "ConnectorUnavailable"}
    cursor = Cursor(last_cutoff=request["last_cutoff"])
    cutoff = datetime.fromisoformat(request["cutoff"])
    report, accepted = IntakeReport(), []
    try:
        config = entry.connector.Config.model_validate(request["config"])
        secrets = {name: SecretStr(value) for name, value in request["secrets"].items()}
        for position, item in enumerate(entry.connector().fetch(config, secrets, cursor, cutoff), start=1):
            if isinstance(item, OtlpTraces):
                rejection = _otlp_rejection(item, position)
                report.accepted += rejection is None
                report.rejected += [rejection] if rejection else []
            else:
                item = _of_source(item, entry.name, request["agent_id"])
                if found := validate(item, cursor, cutoff, position=position):
                    report.rejected.append(found[0])
                else:
                    made = rebuild(item, position)
                    assert isinstance(made, Conversation)
                    accepted.append(made)
                    report.accepted += 1
            if position >= request["limit"]:
                break
    except (Exception, SystemExit) as exc:  # the message may quote a row or a password
        return {"error": describe(exc, folder)}
    return {"report": _summed(report, accepted).model_dump(mode="json"), "conversations": [c.model_dump(mode="json") for c in accepted]}


def connector_list(request: dict[str, Any]) -> dict[str, Any]:
    fields = ("name", "display_name", "custom", "description", "file", "config_schema", "secret_names", "secret_labels", "error")
    return {"connectors": [{f: getattr(d, f) for f in fields} for d in discover(Path(request["connectors_path"]))]}


def config_check(request: dict[str, Any]) -> dict[str, Any]:
    folder = Path(request["connectors_path"])
    entry = next((d for d in discover(folder) if d.name == request["connector"]), None)
    if entry is None:
        return {"error": "there is no connector of that name"}
    if entry.connector is None:
        return {"error": f"the connector cannot be used: {entry.error}"}
    try:
        entry.connector.Config.model_validate(request["config"])
    except ValidationError as exc:
        return {"error": f"config: {rejection_of(exc, 1).detail}"}
    except (Exception, SystemExit) as exc:  # a validator of the connector's own
        return {"error": f"config: {describe(exc, folder)}"}
    return {"secret_names": entry.secret_names}


def _line(item: Any, source: str, agent_id: int | None) -> str:
    """One thing `fetch` yielded, as the worker reads it. The gate is the worker's; only what has no JSON form, or is too
    large to send, is refused here."""
    if isinstance(item, OtlpTraces):
        return '{"otlp":' + json.dumps(item.payload) + "}"
    data = as_json(_of_source(item, source, agent_id))
    if isinstance(data, Rejection):
        return json.dumps({"rejected": [data.reason_code, data.detail]})
    return '{"conversation":' + data + "}"


def _end_with_parent(pipe: int, stream: int) -> None:
    """Leaves a watcher beside this process, in its group: the worker holds the other end of `pipe` and writes nothing more,
    and when it ends, however it does, the watcher kills the group, with whatever the connector started. A process, not a
    thread: code that never lets go of Python's lock would stop a thread."""
    group = os.getpgrp()
    if group != os.getpid():  # not started by a worker, which makes this a group of its own
        return
    if forked := os.fork():
        os.waitpid(forked, 0)
        os.close(pipe)
        return
    if os.fork():  # the watcher is nobody's child here: a connector that waits for its children does not wait for it
        os._exit(0)
    os.close(stream)  # the stream ends when the connector's process does
    while os.read(pipe, 4096):
        pass
    os.killpg(group, signal.SIGKILL)


def pull_window() -> int:
    """`fetch` for a worker's run: every item goes out as it comes, and the worker that reads slowly slows `fetch`. The
    last line says how it ended; without one the run failed. Nothing is written to disk."""
    request = json.loads(sys.stdin.buffer.readline())
    # The stream and the watch on the worker get descriptors of their own, before any connector code is imported: what that
    # prints, writes to 1 or reads from 0 meets nothing.
    stream, watched = os.dup(1), os.dup(0)
    with open(os.devnull, "r+b") as quiet:
        os.dup2(quiet.fileno(), 0)
        os.dup2(quiet.fileno(), 1)
    _end_with_parent(watched, stream)
    original = os.getpid()

    def send(line: str) -> None:
        if os.getpid() != original:  # a copy the connector forked: its `end` would close the stream on what is not yet read
            return
        left = memoryview(line.encode() + b"\n")
        while left:
            left = left[os.write(stream, left):]

    folder = Path(request["connectors_path"])
    try:
        entry = next((d for d in discover(folder) if d.name == request["connector"]), None)
        if entry is None or entry.connector is None:
            send(json.dumps({"error": "ConnectorUnavailable"}))
            return 0
        config = entry.connector.Config.model_validate(request["config"])
        secrets = {name: SecretStr(value) for name, value in request["secrets"].items()}
        cursor, cutoff = Cursor(last_cutoff=request["last_cutoff"]), datetime.fromisoformat(request["cutoff"])
        for item in entry.connector().fetch(config, secrets, cursor, cutoff):
            send(_line(item, entry.name, request["agent_id"]))
        send(json.dumps({"end": True}))
    except BaseException as exc:  # noqa: BLE001 - whatever it is, it ends this process only; its message may quote a row
        send(json.dumps({"error": describe(exc, folder)}))
    return 0


_SERVED = {"dry-run": fetch_window, "list": connector_list, "config": config_check}


def _serve(command: str) -> int:
    request = json.load(sys.stdin)
    answer = os.fdopen(os.dup(1), "w", encoding="utf-8")
    with open(os.devnull, "w") as quiet:
        os.dup2(quiet.fileno(), 1)  # what connector code prints must not mix into the answer
        with contextlib.redirect_stdout(quiet):
            result = _SERVED[command](request)
    json.dump(result, answer)
    answer.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hyprel-connector")
    commands = parser.add_subparsers(dest="command", required=True)
    checking = commands.add_parser("check", help="check a connector file without a network or database")
    checking.add_argument("file", type=Path)
    checking.add_argument("--rows", type=Path, help="JSON rows to build from, instead of sample_rows")
    checking.add_argument("--config", type=Path, help="JSON settings")
    for name in _SERVED:
        commands.add_parser(name, help="used by the server: request on stdin")
    commands.add_parser("pull", help="used by the worker: request on stdin")
    args = parser.parse_args(argv)
    sys.dont_write_bytecode = True
    if args.command == "pull":
        return pull_window()
    if args.command in _SERVED:
        return _serve(args.command)
    try:
        return check(args.file, args.rows, args.config)
    except WrongFile as exc:
        print(exc, file=sys.stderr)
        return 2
    except SystemExit:
        print(f"{args.file.name} called sys.exit", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
