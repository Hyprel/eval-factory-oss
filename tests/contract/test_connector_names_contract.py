# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Contract tests for track 8 (connector names), written from the frozen contract alone and through the public API.

`GET /api/v1/connectors` lists the connector files of the connectors folder. Real files in a temporary folder are found
through that route (its child process loads them), never through patched objects.

1. `display_name` (class attribute, default blank): blank, missing or spaces-only gives the name made from `name`
   (underscores to spaces, first letter capital). `secret_labels` is a label per secret name; a secret without one is
   labelled the same way. Both are plain text, trimmed, one line, at most 60 characters.
2. A value that is not text, is too long, or spans lines lists that connector with an `error` that names the attribute and
   stops no other connector. A `secret_labels` key that is not in `secret_names` is the same error. Nothing a value held
   is echoed.
3. Every answer row has `display_name` (never blank), `custom` and `secret_labels` (every secret name), an error row too.
   `custom` is false for `genesys_cloud` and `turn_pairs` only (a fixed list of names beside the SDK); a copy under another name is custom.
4. The web process never runs connector code, and no answer, error or log holds a secret.
5. Stored sources keep pointing at `name`.
6. `selfhost/compose.yaml` read as YAML with its anchors resolved: backend, worker-slow and worker-long mount
   `${CONNECTORS_DIR:-./selfhost/connectors}` at /app/connectors, read-only."""
from __future__ import annotations

import json
import logging
import os
import re
import secrets
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from app.config import settings
from app.db import session_scope
from app.main import app
from app.models import Source
from conftest import sign_in
from fastapi.testclient import TestClient
from httpx import Response
from sqlalchemy import select

ROOT = Path(__file__).resolve().parents[2]
SHIPPED = ROOT / "selfhost" / "connectors"
FIXTURE = ROOT / "e2e" / "fixtures" / "connector-names" / "answers.json"
COMPOSE = ROOT / "selfhost" / "compose.yaml"

MARK = "QA-SECRET-"
TOKEN = f"{MARK}token-N8x31"
ENTRY_KEYS = {"name", "description", "file", "config_schema", "secret_names", "error", "display_name", "custom", "secret_labels"}


@pytest.fixture(autouse=True)
def no_secret_in_any_log(caplog, capfd):
    """Whatever a test does, no log line, traceback or printed text holds a secret value."""
    caplog.set_level(logging.DEBUG)
    yield
    out = capfd.readouterr()
    assert MARK not in caplog.text + out.out + out.err, "a secret value reached a log or the output"


@pytest.fixture()
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "connectors_path", tmp_path)
    return tmp_path


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Connector names {secrets.token_hex(4)}")
        yield c


def connector_file(name: str = "patient_bigquery", *, attrs: dict[str, object] | None = None, secret_names: tuple[str, ...] = (), top: str = "") -> str:
    """A working connector. `attrs` are extra class attributes, written as Python literals; a missing one is not written."""
    lines = "".join(f"    {key} = {value!r}\n" for key, value in (attrs or {}).items())
    return f'''{top}
from pydantic import BaseModel, ConfigDict
from hyprel_ingest import Conversation, PullConnector, Turn, parse_timestamp


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: list[dict] = []


class Mine(PullConnector[Config]):
    name = {name!r}
    description = "A connector for a test"
    Config = Config
    secret_names = {secret_names!r}
{lines}    sample_rows = [{{"id": "a", "at": "2026-01-05T09:00:00+00:00", "text": "hi"}}]

    def fetch(self, config, secrets, cursor, cutoff):
        yield from self.build(config.rows, config)

    def build(self, rows, config):
        for row in rows:
            at = parse_timestamp(row["at"])
            yield Conversation(source_type={name!r}, external_id=row["id"], channel="chat", started_at=at, ended_at=at,
                               steps=[Turn(role="user", content=row["text"], start_ms=0.0)])
'''


def put(folder: Path, file: str, source: str) -> None:
    (folder / file).write_text(source, encoding="utf-8")


class Row(dict):
    """One row of the answer, which says what it lacked instead of raising a bare KeyError."""

    def __missing__(self, key):
        raise AssertionError(f"expected the /connectors row of {self.get('name')!r} to have {key!r}, got fields {sorted(self)}")


def listing(client) -> list[Row]:
    answer = client.get("/api/v1/connectors")
    assert answer.status_code == 200, f"GET /connectors: expected 200, got {answer.status_code} {answer.text[:300]}"
    return [Row(row) for row in answer.json()]


def entry_of(client, name: str) -> Row:
    found = [c for c in listing(client) if c["name"] == name]
    assert len(found) == 1, f"expected one connector named {name!r} in the list, got {[c['name'] for c in listing(client)]}"
    return found[0]


def shape_problems(entry: dict, where: str = "entry") -> list[str]:
    """What is wrong with one row of the answer: the same check is made on the mocked answers of the e2e spec."""
    out = []
    if set(entry) != ENTRY_KEYS:
        out.append(f"{where}: expected fields {sorted(ENTRY_KEYS)}, got {sorted(entry)}")
        return out
    for key, kind in (("name", str), ("description", str), ("file", str), ("error", str), ("display_name", str), ("custom", bool),
                      ("config_schema", dict), ("secret_names", list), ("secret_labels", dict)):
        if not isinstance(entry[key], kind):
            out.append(f"{where}.{key}: expected {kind.__name__}, got {type(entry[key]).__name__} {entry[key]!r}")
    if out:
        return out
    if not entry["display_name"].strip():
        out.append(f"{where}.display_name: expected a name that is never blank, got {entry['display_name']!r}")
    if set(entry["secret_labels"]) != set(entry["secret_names"]):
        out.append(f"{where}.secret_labels: expected a label for exactly {sorted(entry['secret_names'])}, got keys {sorted(entry['secret_labels'])}")
    for key, label in entry["secret_labels"].items():
        if not isinstance(label, str) or not label.strip():
            out.append(f"{where}.secret_labels[{key!r}]: expected a non-blank text, got {label!r}")
    return out


def assert_shape(entry: dict) -> None:
    problems = shape_problems(entry, entry.get("name", "entry"))
    assert not problems, "\n".join(problems)


def assert_all_shaped(client) -> list[Row]:
    rows = listing(client)
    problems = [p for row in rows for p in shape_problems(row, str(row.get("name")))]
    assert not problems, "\n".join(problems)
    return rows


def assert_same(actual, expected, what: str) -> None:
    assert actual == expected, f"{what}: expected {expected!r}, got {actual!r}"


def assert_bad(entry: dict, attribute: str) -> None:
    assert entry["error"], f"expected an error naming {attribute}, got no error (display_name {entry['display_name']!r})"
    assert attribute in entry["error"], f"expected the error to name {attribute!r}, got {entry['error']!r}"
    assert MARK not in json.dumps(entry), f"the answer echoes a value the connector held: {entry!r}"


def test_the_mocked_answers_of_the_e2e_spec_have_the_shape_of_the_real_answer(client, folder):
    """e2e/fixtures/connector-names/answers.json is what the Playwright spec mocks; it must say what the real route says."""
    put(folder, "patient_bigquery.py", connector_file(attrs={"display_name": "Patient BigQuery", "secret_labels": {"service_account_key": "Service account key"}},
                                                  secret_names=("service_account_key",)))
    put(folder, "broken_feed.py", "def (:\n")
    real = assert_all_shaped(client)
    kept = json.loads(FIXTURE.read_text())["connectors"]
    drift = [p for row in kept for p in shape_problems(row, f"mocked {row.get('name')}")]
    assert not drift, "\n".join(drift)
    assert {tuple(sorted(r)) for r in real} == {tuple(sorted(r)) for r in kept}, "the mocked rows and the real rows have different fields"


@pytest.mark.parametrize("attrs", [{}, {"display_name": ""}, {"display_name": "   "}, {"display_name": "\t \t"}], ids=["missing", "blank", "spaces-only", "tabs-only"])
def test_a_blank_or_missing_display_name_is_made_from_the_name(client, folder, attrs):
    put(folder, "patient_bigquery.py", connector_file(attrs=attrs))
    row = entry_of(client, "patient_bigquery")
    assert_same(row["display_name"], "Patient bigquery", "display_name made from name")
    assert_same(row["error"], "", "error of a blank display_name")
    assert_shape(row)


@pytest.mark.parametrize(("name", "shown"), [("a", "A"), ("warehouse_chat_v2", "Warehouse chat v2"), ("x_1", "X 1"), ("ticket_export", "Ticket export")])
def test_the_name_made_from_name_turns_underscores_into_spaces_and_capitalises_the_first_letter(client, folder, name, shown):
    put(folder, f"{name}.py", connector_file(name))
    assert_same(entry_of(client, name)["display_name"], shown, f"display_name made from {name!r}")


@pytest.mark.parametrize(("given", "shown"), [("Patient BigQuery", "Patient BigQuery"), ("  Patient BigQuery \t", "Patient BigQuery"), ("Données patients", "Données patients"),
                                              ("a" * 60, "a" * 60), ("é" * 60, "é" * 60), (f"  {'a' * 60}  ", "a" * 60)],
                         ids=["plain", "padded", "accents", "sixty", "sixty-accents", "sixty-padded"])
def test_a_given_name_is_trimmed_and_kept_as_written(client, folder, given, shown):
    put(folder, "patient_bigquery.py", connector_file(attrs={"display_name": given}))
    row = entry_of(client, "patient_bigquery")
    assert_same(row["display_name"], shown, "display_name")
    assert_same(row["error"], "", "error of a good display_name")


BAD_DISPLAY = [
    pytest.param(MARK + "x" * 70, id="61-or-more"),
    pytest.param("a" * 61, id="61"),
    pytest.param("é" * 61, id="61-accents"),
    pytest.param(f"{MARK}Patient\nBigQuery", id="newline"),
    pytest.param(f"{MARK}Patient\r\nBigQuery", id="crlf"),
    pytest.param(f"{MARK}Patient\rBigQuery", id="carriage-return"),
    pytest.param(5, id="int"),
    pytest.param(1.5, id="float"),
    pytest.param(True, id="bool"),
    pytest.param(b"Patient " + MARK.encode(), id="bytes"),
    pytest.param([MARK + "Patient"], id="list"),
    pytest.param({"a": MARK}, id="dict"),
]


@pytest.mark.parametrize("value", BAD_DISPLAY)
def test_a_display_name_that_is_not_one_line_of_text_of_at_most_60_characters_is_an_error_that_names_it(client, folder, value):
    put(folder, "good.py", connector_file("good", attrs={"display_name": "Good one"}))
    put(folder, "patient_bigquery.py", connector_file(attrs={"display_name": value}))
    rows = assert_all_shaped(client)
    bad = next(r for r in rows if r["name"] == "patient_bigquery")
    assert_bad(bad, "display_name")
    assert_same(bad["custom"], True, "custom of a connector with an error")
    good = next(r for r in rows if r["name"] == "good")
    assert_same((good["error"], good["display_name"]), ("", "Good one"), "the other connector, not stopped by the bad one")


def test_a_display_name_of_none_is_not_text(client, folder):
    """Read literally: None is not text. (Ambiguity: a connector author might mean it as blank.)"""
    put(folder, "patient_bigquery.py", connector_file(attrs={"display_name": None}))
    assert_bad(entry_of(client, "patient_bigquery"), "display_name")


def test_labels_are_used_trimmed_and_a_secret_without_one_is_labelled_from_its_name(client, folder):
    put(folder, "patient_bigquery.py", connector_file(secret_names=("dsn", "api_token", "service_account_key"),
                                                  attrs={"secret_labels": {"dsn": "  Connection string \t", "service_account_key": "Key file (JSON)"}}))
    row = entry_of(client, "patient_bigquery")
    assert_same(row["error"], "", "error")
    assert_same(row["secret_labels"], {"dsn": "Connection string", "api_token": "Api token", "service_account_key": "Key file (JSON)"}, "secret_labels")
    assert_same(row["secret_names"], ["dsn", "api_token", "service_account_key"], "secret_names, unchanged")


def test_no_labels_at_all_labels_every_secret_from_its_name(client, folder):
    put(folder, "patient_bigquery.py", connector_file(secret_names=("service_account_key", "user")))
    assert_same(entry_of(client, "patient_bigquery")["secret_labels"], {"service_account_key": "Service account key", "user": "User"}, "secret_labels")


def test_a_connector_with_no_secrets_has_an_empty_label_map(client, folder):
    put(folder, "patient_bigquery.py", connector_file())
    assert_same(entry_of(client, "patient_bigquery")["secret_labels"], {}, "secret_labels")


@pytest.mark.parametrize("label", ["", "  \t "], ids=["blank", "spaces-only"])
def test_a_blank_label_is_a_missing_label(client, folder, label):
    """Read as for display_name: blank means none, so the secret is labelled from its name. (Ambiguity: the contract says
    'a name without one' and does not say a blank text is an error.)"""
    put(folder, "patient_bigquery.py", connector_file(secret_names=("api_token",), attrs={"secret_labels": {"api_token": label}}))
    row = entry_of(client, "patient_bigquery")
    assert_same((row["error"], row["secret_labels"]), ("", {"api_token": "Api token"}), "a blank label")


@pytest.mark.parametrize("label", ["Token " * 11, MARK + "t" * 70, "é" * 61], ids=["66-chars", "61-or-more", "61-accents"])
def test_a_label_over_60_characters_is_an_error_that_names_secret_labels(client, folder, label):
    put(folder, "good.py", connector_file("good"))
    put(folder, "patient_bigquery.py", connector_file(secret_names=("api_token",), attrs={"secret_labels": {"api_token": label}}))
    rows = assert_all_shaped(client)
    assert_bad(next(r for r in rows if r["name"] == "patient_bigquery"), "secret_labels")
    assert_same(next(r for r in rows if r["name"] == "good")["error"], "", "the other connector's error")


def test_a_label_of_exactly_60_characters_is_fine(client, folder):
    put(folder, "patient_bigquery.py", connector_file(secret_names=("api_token",), attrs={"secret_labels": {"api_token": "k" * 60}}))
    row = entry_of(client, "patient_bigquery")
    assert_same((row["error"], row["secret_labels"]), ("", {"api_token": "k" * 60}), "a 60-character label")


@pytest.mark.parametrize("label", [f"{MARK}one\ntwo", f"{MARK}one\r\ntwo", 7, [MARK], {"a": MARK}, b"x" + MARK.encode(), True],
                         ids=["newline", "crlf", "int", "list", "dict", "bytes", "bool"])
def test_a_label_that_is_not_one_line_of_text_is_an_error_that_names_secret_labels(client, folder, label):
    put(folder, "patient_bigquery.py", connector_file(secret_names=("api_token", "user"), attrs={"secret_labels": {"api_token": "Fine", "user": label}}))
    bad = entry_of(client, "patient_bigquery")
    assert_bad(bad, "secret_labels")
    assert_shape(bad)


def test_a_secret_labels_key_that_is_not_a_secret_name_is_an_error(client, folder):
    put(folder, "good.py", connector_file("good"))
    put(folder, "patient_bigquery.py", connector_file(secret_names=("api_token",), attrs={"secret_labels": {"api_token": "Fine", "not_a_secret": "Extra"}}))
    rows = assert_all_shaped(client)
    assert_bad(next(r for r in rows if r["name"] == "patient_bigquery"), "secret_labels")
    assert_same(next(r for r in rows if r["name"] == "good")["error"], "", "the other connector's error")


@pytest.mark.parametrize("value", [["api_token"], "api_token", 5], ids=["list", "text", "int"])
def test_secret_labels_that_is_not_a_map_is_an_error_that_names_it(client, folder, value):
    """Read as the same kind of error as a bad value. (Ambiguity: the contract names bad label values and bad keys.)"""
    put(folder, "patient_bigquery.py", connector_file(secret_names=("api_token",), attrs={"secret_labels": value}))
    assert_bad(entry_of(client, "patient_bigquery"), "secret_labels")


def test_a_bad_display_name_and_a_bad_label_both_stay_listed_with_their_name(client, folder):
    put(folder, "patient_bigquery.py", connector_file(secret_names=("api_token",), attrs={"display_name": 5, "secret_labels": {"api_token": 5}}))
    row = entry_of(client, "patient_bigquery")
    assert row["error"], "expected an error"
    assert_shape(row)


OLD_FILE = '''
from pydantic import BaseModel, ConfigDict
from hyprel_ingest import Conversation, PullConnector, Turn, parse_timestamp


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    queue: str = ""


class OldStyle(PullConnector[Config]):
    name = "ticket_export"
    description = "Tickets from a help desk export"
    Config = Config
    secret_names = ("token",)
    sample_rows = [{"id": "a", "at": "2026-01-05T09:00:00+00:00", "text": "hi"}]

    def fetch(self, config, secrets, cursor, cutoff):
        yield from self.build([], config)

    def build(self, rows, config):
        for row in rows:
            at = parse_timestamp(row["at"])
            yield Conversation(source_type="ticket_export", external_id=row["id"], channel="chat", started_at=at, ended_at=at,
                               steps=[Turn(role="user", content=row["text"], start_ms=0.0)])
'''


def test_an_old_file_with_none_of_the_new_fields_keeps_working_and_keeps_its_old_fields(client, folder):
    put(folder, "ticket_export.py", OLD_FILE)
    row = entry_of(client, "ticket_export")
    assert_same(row["name"], "ticket_export", "name")
    assert_same(row["description"], "Tickets from a help desk export", "description")
    assert_same(row["file"], "ticket_export.py", "file")
    assert_same(row["secret_names"], ["token"], "secret_names")
    assert_same(row["error"], "", "error")
    assert_same(sorted(row["config_schema"]["properties"]), ["queue"], "config_schema properties")


def test_an_old_file_gets_every_new_field_made_from_its_names(client, folder):
    put(folder, "ticket_export.py", OLD_FILE)
    row = entry_of(client, "ticket_export")
    assert_shape(row)
    assert_same(row["display_name"], "Ticket export", "display_name made from name")
    assert_same(row["custom"], True, "custom")
    assert_same(row["secret_labels"], {"token": "Token"}, "secret_labels made from the secret name")


def test_the_shipped_connector_has_its_readable_name_and_label_and_is_not_custom(client, monkeypatch):
    monkeypatch.setattr(settings, "connectors_path", SHIPPED)
    rows = assert_all_shaped(client)
    assert_same(sorted(r["name"] for r in rows), ["genesys_cloud", "turn_pairs"], "the connectors HypRel ships (selfhost/connectors)")
    by_name = {r["name"]: r for r in rows}
    for name, expected in (
        ("genesys_cloud", ("Genesys Cloud CX", False, {"client_id": "OAuth Client ID", "client_secret": "OAuth Client Secret"}, ["client_id", "client_secret"], "")),
        ("turn_pairs", ("Postgres table", False, {"dsn": "Connection string"}, ["dsn"], "")),
    ):
        row = by_name[name]
        assert_same((row["display_name"], row["custom"], row["secret_labels"], row["secret_names"], row["error"]), expected, name)


def test_a_renamed_copy_of_the_shipped_connector_is_custom_and_the_shipped_one_is_not(client, folder):
    source = (SHIPPED / "turn_pairs.py").read_text(encoding="utf-8")
    assert 'name = "turn_pairs"' in source, "the shipped file changed how it sets its name: this test needs updating"
    put(folder, "turn_pairs.py", source)
    put(folder, "my_pairs.py", source.replace('name = "turn_pairs"', 'name = "my_pairs"'))
    shipped, copy = entry_of(client, "turn_pairs"), entry_of(client, "my_pairs")
    assert_same((shipped["custom"], shipped["display_name"], shipped["error"]), (False, "Postgres table", ""), "the shipped connector")
    assert_same((copy["custom"], copy["error"]), (True, ""), "the renamed copy")
    assert_same((copy["display_name"], copy["secret_labels"]), ("Postgres table", {"dsn": "Connection string"}), "the renamed copy keeps what the file says")


def test_a_connector_of_the_customer_is_custom_whatever_its_name_says(client, folder):
    put(folder, "turn_pairs_v2.py", connector_file("turn_pairs_v2"))
    put(folder, "patient_bigquery.py", connector_file(attrs={"display_name": "Postgres table"}))
    assert_same(entry_of(client, "turn_pairs_v2")["custom"], True, "custom of turn_pairs_v2")
    assert_same(entry_of(client, "patient_bigquery")["custom"], True, "custom of a connector that borrows the shipped display name")


def broken_beside_good(folder: Path) -> None:
    put(folder, "good.py", connector_file("good", attrs={"display_name": "Good one"}, secret_names=("token",)))
    put(folder, "syntax.py", "def (:\n")
    put(folder, "raises.py", f"\nraise RuntimeError('password {TOKEN}')\n")
    put(folder, "badname.py", connector_file("Bad Name"))
    put(folder, "twice_a.py", connector_file("twice"))
    put(folder, "twice_b.py", connector_file("twice"))


def test_a_broken_file_beside_a_good_one_is_listed_with_its_error_and_stops_nothing(client, folder):
    broken_beside_good(folder)
    rows = listing(client)
    good = [r for r in rows if r["name"] == "good"]
    assert len(good) == 1 and good[0]["error"] == "", f"expected the good connector listed once with no error, got {good}"
    broken = [r for r in rows if r["name"] != "good"]
    assert len(broken) == 5, f"expected the five broken or odd files listed beside the good one, got {[r['name'] for r in rows]}"
    for row in broken:
        assert row["error"], f"expected an error for {row['name']!r}, got none"
    assert TOKEN not in json.dumps(list(rows)), "the answer holds a secret a broken file raised with"


def test_broken_and_good_connectors_alike_have_the_new_fields(client, folder):
    broken_beside_good(folder)
    rows = assert_all_shaped(client)
    good = next(r for r in rows if r["name"] == "good")
    assert_same((good["display_name"], good["custom"], good["secret_labels"]), ("Good one", True, {"token": "Token"}), "the good connector")
    for row in rows:
        if row["name"] != "good":
            assert_same(row["custom"], True, f"custom of {row['name']!r}")


def test_the_web_process_never_runs_connector_code(client, folder):
    marker = folder / "ran.log"
    top = f"import os\nwith open({str(marker)!r}, 'a') as f:\n    f.write(str(os.getpid()) + '\\n')\n"
    put(folder, "patient_bigquery.py", connector_file(attrs={"display_name": "Patient BigQuery"}, top=top))
    assert_same(entry_of(client, "patient_bigquery")["error"], "", "error")
    assert marker.exists(), "the connector file was never run, so its names cannot have been read"
    ran = {int(p) for p in marker.read_text().split()}
    assert os.getpid() not in ran, f"expected connector code to run in a child process only; it also ran in the web process {os.getpid()} (pids {ran})"
    loaded = [m for m in sys.modules if m.startswith("hyprel_connector_")]
    assert not loaded, f"expected the web process to import no connector file, got modules {loaded}"


def test_no_answer_holds_a_secret_that_a_source_stored(client, folder):
    put(folder, "patient_bigquery.py", connector_file(secret_names=("service_account_key",), attrs={"display_name": "Patient BigQuery"}))
    made = client.post("/api/v1/sources", json={"name": "Patient chats", "connector": "patient_bigquery", "config": {},
                                                "new_credential": {"name": f"key-{secrets.token_hex(3)}", "secret": {"service_account_key": TOKEN}}})
    assert made.status_code == 201, f"POST /sources: expected 201, got {made.status_code} {made.text}"
    for path in ("/api/v1/connectors", "/api/v1/sources", "/api/v1/credentials"):
        answer = client.get(path)
        assert answer.status_code == 200, f"GET {path}: expected 200, got {answer.status_code}"
        assert TOKEN not in answer.text, f"GET {path} holds the stored secret"
    assert TOKEN not in made.text, "POST /sources echoes the stored secret"


def stored_connectors(client) -> list[str]:
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        return list(db.scalars(select(Source.connector).where(Source.project_id == pid).order_by(Source.id)))


def make_source(client, name: str) -> Response:
    return client.post("/api/v1/sources", json={"name": name, "connector": "patient_bigquery", "config": {},
                                                "new_credential": {"name": f"key-{secrets.token_hex(3)}", "secret": {"service_account_key": "k"}}})


def test_a_stored_source_keeps_pointing_at_the_name_whatever_the_display_name_becomes(client, folder):
    put(folder, "patient_bigquery.py", connector_file(secret_names=("service_account_key",), attrs={"display_name": "Patient BigQuery"}))
    made = make_source(client, "Patient chats")
    assert made.status_code == 201, f"POST /sources: expected 201, got {made.status_code} {made.text}"
    assert_same(made.json()["connector"], "patient_bigquery", "the connector a new source stores")
    assert_same(stored_connectors(client), ["patient_bigquery"], "connector column in the database")

    put(folder, "patient_bigquery.py", connector_file(secret_names=("service_account_key",), attrs={"display_name": "Patient BigQuery (renamed)"}))
    listed = client.get("/api/v1/sources").json()
    assert_same([s["connector"] for s in listed], ["patient_bigquery"], "connector of the stored source after the display name changed")
    assert_same(stored_connectors(client), ["patient_bigquery"], "connector column after the display name changed")
    again = make_source(client, "More chats")
    assert again.status_code == 201, f"a second source with the same name: expected 201, got {again.status_code} {again.text}"


def test_a_changed_display_name_shows_in_the_list_at_once(client, folder):
    put(folder, "patient_bigquery.py", connector_file(attrs={"display_name": "Patient BigQuery"}))
    assert_same(entry_of(client, "patient_bigquery")["display_name"], "Patient BigQuery", "display_name")
    put(folder, "patient_bigquery.py", connector_file(attrs={"display_name": "Patient BigQuery (renamed)"}))
    assert_same(entry_of(client, "patient_bigquery")["display_name"], "Patient BigQuery (renamed)", "display_name after the file changed")


def test_a_display_name_is_not_a_connector_name(client, folder):
    put(folder, "patient_bigquery.py", connector_file(secret_names=("service_account_key",), attrs={"display_name": "Patient BigQuery"}))
    refused = client.post("/api/v1/sources", json={"name": "Patient chats", "connector": "Patient BigQuery", "config": {},
                                                   "new_credential": {"name": f"key-{secrets.token_hex(3)}", "secret": {"service_account_key": "k"}}})
    assert 400 <= refused.status_code < 500, f"expected a refusal (4xx) for a source made with the display name, got {refused.status_code} {refused.text[:200]}"
    assert_same(stored_connectors(client), [], "sources stored after the refusal")


def run_cli(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL")}
    env["PYTHONPATH"] = str(ROOT / "backend")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run([sys.executable, "-m", "hyprel_ingest.cli", *args], input=stdin, capture_output=True, text=True, env=env, cwd=ROOT, timeout=120, check=False)


def test_the_cli_list_gives_the_new_fields(tmp_path):
    put(tmp_path, "patient_bigquery.py", connector_file(attrs={"display_name": "Patient BigQuery"}))
    put(tmp_path, "plain.py", connector_file("plain_one"))
    done = run_cli("list", stdin=json.dumps({"connectors_path": str(tmp_path)}))
    assert done.returncode == 0, f"cli list: expected exit 0, got {done.returncode}: {done.stderr[-300:]}"
    rows = {r["name"]: Row(r) for r in json.loads(done.stdout)["connectors"]}
    assert_same(rows["patient_bigquery"]["display_name"], "Patient BigQuery", "cli list display_name")
    assert_same(rows["plain_one"]["display_name"], "Plain one", "cli list display_name made from name")


@pytest.mark.parametrize(("attrs", "shown"), [({"display_name": "Patient BigQuery"}, "Patient BigQuery"), ({}, "Patient bigquery")], ids=["given", "made-from-name"])
def test_the_cli_check_shows_the_readable_name(tmp_path, attrs, shown):
    """Read as: the readable name appears in what `check` prints (stdout or stderr). The contract does not say where."""
    put(tmp_path, "patient_bigquery.py", connector_file(attrs=attrs))
    done = run_cli("check", str(tmp_path / "patient_bigquery.py"))
    assert done.returncode == 0, f"cli check: expected exit 0, got {done.returncode}: {done.stderr[-300:]}"
    assert shown in done.stdout + done.stderr, f"expected check to show {shown!r}, got stdout {done.stdout[:300]!r} stderr {done.stderr[:300]!r}"


def test_the_cli_check_shows_the_shipped_connectors_readable_name():
    done = run_cli("check", str(SHIPPED / "turn_pairs.py"))
    assert "Postgres table" in done.stdout + done.stderr, f"expected check to show 'Postgres table', got stdout {done.stdout[:300]!r} stderr {done.stderr[:300]!r}"


def compose() -> dict:
    """compose.yaml with its anchors (&backend-volumes, &worker) and merge keys (<<) resolved, as a loader sees it."""
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


def mounts_of(service: str) -> list[dict]:
    """The service's volumes as dicts {source, target, read_only}, from the short (src:dst[:mode]) or the long form."""
    out = []
    for item in compose()["services"][service].get("volumes", []):
        if isinstance(item, dict):
            out.append({"source": str(item.get("source", "")), "target": item.get("target", ""), "read_only": bool(item.get("read_only", False))})
        else:
            found = re.fullmatch(r"(?P<source>.+?):(?P<target>/[^:]*)(?::(?P<mode>[a-z,]+))?", item)
            assert found, f"{service}: cannot read the volume {item!r}"
            out.append({"source": found["source"], "target": found["target"], "read_only": "ro" in (found["mode"] or "").split(",")})
    return out


@pytest.mark.parametrize("service", ["backend", "worker-slow", "worker-long"])
def test_the_compose_file_mounts_the_connectors_folder_read_only_on_the_services_that_load_connectors(service):
    mounts = [m for m in mounts_of(service) if m["target"] == "/app/connectors"]
    assert len(mounts) == 1, f"{service}: expected one mount at /app/connectors, got {len(mounts)} among {[m['target'] for m in mounts_of(service)]}"
    assert_same(mounts[0]["source"], "${CONNECTORS_DIR:-./selfhost/connectors}", f"{service}: where /app/connectors comes from")
    assert mounts[0]["read_only"], f"{service}: expected /app/connectors to be read-only, got {mounts[0]}"


def resolve(text: str, env: dict[str, str]) -> str:
    return re.sub(r"\$\{(\w+):-([^}]*)\}", lambda m: env.get(m[1]) or m[2], text)


def test_the_connectors_default_resolves_like_its_neighbours_to_a_folder_with_the_shipped_file():
    """`./selfhost/clickhouse/...` and SECRETS_DIR's default are both read from the repository root (the compose project
    directory); the connectors default must be too, and name the folder that holds turn_pairs.py."""
    sources = {m["target"]: m["source"] for m in mounts_of("backend")}
    neighbour = sources["/run/voice-bench"]
    assert neighbour.startswith("${SECRETS_DIR:-./selfhost/"), f"the neighbour mount changed: {neighbour!r}"
    default = resolve(sources.get("/app/connectors", ""), {})
    assert default.startswith("./selfhost/"), f"expected the default to be written from the repository root like ./selfhost/secrets, got {default!r}"
    assert (ROOT / default).is_dir() and (ROOT / default / "turn_pairs.py").is_file(), f"expected {default!r} to be the folder with turn_pairs.py"
    assert_same(resolve(sources.get("/app/connectors", ""), {"CONNECTORS_DIR": "/srv/our-connectors"}), "/srv/our-connectors", "the folder mounted when CONNECTORS_DIR is set")


def test_the_three_services_share_one_connectors_source():
    seen = {s: [m["source"] for m in mounts_of(s) if m["target"] == "/app/connectors"] for s in ("backend", "worker-slow", "worker-long")}
    assert all(len(v) == 1 for v in seen.values()), f"expected exactly one connectors mount on each of the three, got {seen}"
    assert len({tuple(v) for v in seen.values()}) == 1, f"expected the same connectors mount on all three, got {seen}"


def test_connectors_dir_is_in_the_env_example_with_a_line_of_help():
    lines = (ROOT / "selfhost" / ".env.example").read_text(encoding="utf-8").splitlines()
    at = [i for i, line in enumerate(lines) if re.match(r"#?\s*CONNECTORS_DIR=", line)]
    assert at, "expected a CONNECTORS_DIR= line (commented or not) in selfhost/.env.example, got none"
    above = lines[at[0] - 1] if at[0] else ""
    assert above.startswith("#") and len(above.strip("# ")) > 10, f"expected a line of help right above CONNECTORS_DIR, got {above!r}"


def test_the_offline_bundle_carries_the_connectors_folder():
    script = (ROOT / "selfhost" / "scripts" / "save-images.sh").read_text(encoding="utf-8")
    assert "selfhost/connectors" in script, "expected save-images.sh to copy selfhost/connectors into the bundle, got no mention of it"


@pytest.mark.parametrize("doc", ["docs/self-hosting/configuration.md"])
def test_the_docs_say_where_to_put_a_file_and_what_to_restart(doc):
    """Text presence only: the folder variable, and the three services within reach of the word restart."""
    text = (ROOT / doc).read_text(encoding="utf-8")
    assert "CONNECTORS_DIR" in text, f"expected {doc} to name CONNECTORS_DIR, got no mention"
    windows = [text[max(0, m.start() - 500):m.end() + 500] for m in re.finditer(r"restart", text, re.IGNORECASE)]
    assert any(all(s in w for s in ("backend", "worker-slow", "worker-long")) for w in windows), \
        f"expected {doc} to say to restart backend, worker-slow and worker-long near the word restart, got none"
