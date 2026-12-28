# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A connector's readable name and its secret labels (contract track 8), and the connectors folder in the self-hosted Compose file."""
from __future__ import annotations

import secrets
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from app.config import settings
from app.main import app
from conftest import sign_in
from fastapi.testclient import TestClient
from hyprel_ingest import discover
from hyprel_ingest.cli import connector_list

ROOT = Path(__file__).resolve().parents[1]

TEMPLATE = '''
from pydantic import BaseModel, ConfigDict
from hyprel_ingest import PullConnector

class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

class Made(PullConnector[Config]):
    name = "{name}"
    Config = Config
    secret_names = {secret_names}
    sample_rows = [{{"id": "a"}}]
{extra}
    def fetch(self, config, secrets, cursor, cutoff):
        yield from self.build([], config)

    def build(self, rows, config):
        return iter(())
'''


def write(folder: Path, name: str, extra: str = "", secret_names: str = '("dsn", "api_token")') -> None:
    body = "".join(f"    {line}\n" for line in extra.splitlines())
    (folder / f"{name}.py").write_text(TEMPLATE.format(name=name, secret_names=secret_names, extra=body))


def found(folder: Path) -> dict:
    return {d.name: d for d in discover(folder)}


def test_without_either_attribute_the_names_are_made_from_the_name(tmp_path):
    write(tmp_path, "patient_bigquery")
    entry = found(tmp_path)["patient_bigquery"]
    assert entry.error == ""
    assert entry.display_name == "Patient bigquery"
    assert entry.secret_labels == {"dsn": "Dsn", "api_token": "Api token"}
    assert entry.custom is True


def test_given_names_are_trimmed_and_a_secret_without_a_label_is_made_from_its_name(tmp_path):
    write(tmp_path, "patient_bigquery", 'display_name = "  Patient BigQuery  "\nsecret_labels = {"dsn": " Connection string "}')
    entry = found(tmp_path)["patient_bigquery"]
    assert entry.error == ""
    assert entry.display_name == "Patient BigQuery"
    assert entry.secret_labels == {"dsn": "Connection string", "api_token": "Api token"}


@pytest.mark.parametrize(("extra", "attribute"), [
    ('display_name = "x" * 61', "display_name"),
    ("display_name = 7", "display_name"),
    ('display_name = "two\\nlines"', "display_name"),
    ('secret_labels = {"dsn": "x" * 61}', "secret_labels"),
    ('secret_labels = {"dsn": 3}', "secret_labels"),
    ('secret_labels = {"dsn": "a\\nb"}', "secret_labels"),
    ('secret_labels = {"password": "Password"}', "secret_labels"),
    ('secret_labels = ["dsn"]', "secret_labels"),
])
def test_a_bad_name_or_label_lists_that_connector_with_an_error_and_stops_no_other(tmp_path, extra, attribute):
    write(tmp_path, "bad_one", extra)
    write(tmp_path, "good_one", 'display_name = "Good one"')
    entries = found(tmp_path)
    bad = entries["bad_one"]
    assert bad.connector is None and attribute in bad.error
    assert bad.display_name == "Bad one" and bad.custom is True and bad.secret_labels == {}
    assert entries["good_one"].error == "" and entries["good_one"].display_name == "Good one"


@pytest.mark.parametrize("blank", ["   ", "\\n\\t", "\\u200b", "\\u200b \\ufeff\\u2060", "\\u3164", "\\ufe0f", "\\u200b" * 61, "\\u200b\\n\\u200b"],
                         ids=["spaces", "line-ends", "zero-width", "mixed", "filler", "selector", "many", "two-lines"])
def test_a_name_that_shows_nothing_is_made_from_the_code_name(tmp_path, blank):
    write(tmp_path, "patient_bigquery", f'display_name = "{blank}"\nsecret_labels = {{"dsn": "{blank}"}}')
    entry = found(tmp_path)["patient_bigquery"]
    assert entry.error == ""
    assert entry.display_name == "Patient bigquery" and entry.secret_labels == {"dsn": "Dsn", "api_token": "Api token"}


def test_a_name_is_trimmed_before_it_has_to_be_one_line(tmp_path):
    write(tmp_path, "patient_bigquery", 'display_name = "Name\\n"\nsecret_labels = {"dsn": "\\r\\n Connection string \\n"}')
    entry = found(tmp_path)["patient_bigquery"]
    assert entry.error == "" and entry.display_name == "Name" and entry.secret_labels["dsn"] == "Connection string"


@pytest.mark.parametrize("extra", ['display_name = "\\ud83d"', 'secret_labels = {"dsn": "a \\udc00"}', 'description = "\\ud83d"'],
                         ids=["display_name", "label", "description"])
def test_half_a_surrogate_pair_is_that_connectors_error_and_the_list_still_answers(tmp_path, monkeypatch, extra):
    write(tmp_path, "bad_one", extra)
    write(tmp_path, "good_one")
    monkeypatch.setattr(settings, "connectors_path", tmp_path)
    with TestClient(app) as client:
        sign_in(client, f"Surrogates {secrets.token_hex(4)}")
        answer = client.get("/api/v1/connectors")
    assert answer.status_code == 200
    listed = {c["name"]: c for c in answer.json()}
    assert listed["bad_one"]["error"] and not listed["good_one"]["error"]


@pytest.mark.parametrize(("name", "secret_names"), [("\\ud83d", '("dsn",)'), ("bad_one", '("\\ud83d",)')], ids=["name", "secret"])
def test_half_a_surrogate_pair_in_a_code_name_does_not_reach_the_list(tmp_path, name, secret_names):
    (tmp_path / "bad_one.py").write_text(TEMPLATE.format(name=name, secret_names=secret_names, extra=""))
    [entry] = discover(tmp_path)
    assert entry.error and entry.connector is None
    f"{entry.name}{entry.display_name}{entry.secret_labels}{entry.error}".encode()


def test_sixty_characters_are_allowed(tmp_path):
    write(tmp_path, "long_one", 'display_name = "x" * 60\nsecret_labels = {"dsn": "y" * 60}')
    entry = found(tmp_path)["long_one"]
    assert entry.error == "" and len(entry.display_name) == 60 and len(entry.secret_labels["dsn"]) == 60


def test_only_what_we_ship_is_not_custom(tmp_path):
    shipped = (ROOT / "selfhost" / "connectors" / "turn_pairs.py").read_text()
    (tmp_path / "turn_pairs.py").write_text(shipped)
    (tmp_path / "turn_pairs_copy.py").write_text(shipped.replace('name = "turn_pairs"', 'name = "turn_pairs_copy"'))
    entries = found(tmp_path)
    assert entries["turn_pairs"].custom is False and entries["turn_pairs_copy"].custom is True
    assert entries["turn_pairs"].display_name == "Postgres table"
    assert entries["turn_pairs"].secret_labels == {"dsn": "Connection string"}


def test_the_list_command_carries_the_new_fields_for_a_connector_with_an_error_too(tmp_path):
    write(tmp_path, "fine_one")
    write(tmp_path, "bad_one", 'display_name = "x" * 61')
    answer = {c["name"]: c for c in connector_list({"connectors_path": str(tmp_path)})["connectors"]}
    for entry in answer.values():
        assert entry["display_name"] and isinstance(entry["custom"], bool) and isinstance(entry["secret_labels"], dict)
    assert answer["fine_one"]["secret_labels"] == {"dsn": "Dsn", "api_token": "Api token"}
    assert "display_name" in answer["bad_one"]["error"]


def test_check_says_the_readable_name(tmp_path):
    write(tmp_path, "patient_bigquery", 'display_name = "Patient BigQuery"')
    ran = subprocess.run([sys.executable, "-m", "hyprel_ingest.cli", "check", str(tmp_path / "patient_bigquery.py")], cwd=ROOT,
                         env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT / "backend")}, capture_output=True, text=True, timeout=120)
    assert "Checking Patient BigQuery (patient_bigquery)" in ran.stderr, ran.stdout + ran.stderr


def test_the_connectors_answer_has_a_name_for_every_connector_and_secret(tmp_path, monkeypatch):
    write(tmp_path, "patient_bigquery", 'display_name = "Patient BigQuery"\nsecret_labels = {"dsn": "Connection string"}')
    write(tmp_path, "bad_one", 'display_name = 5')
    (tmp_path / "broken.py").write_text("def (:\n")
    monkeypatch.setattr(settings, "connectors_path", tmp_path)
    with TestClient(app) as client:
        sign_in(client, f"Names {secrets.token_hex(4)}")
        listed = {c["file"]: c for c in client.get("/api/v1/connectors").json()}
    good = listed["patient_bigquery.py"]
    assert (good["display_name"], good["custom"], good["name"]) == ("Patient BigQuery", True, "patient_bigquery")
    assert good["secret_labels"] == {"dsn": "Connection string", "api_token": "Api token"}
    for entry in listed.values():
        assert entry["display_name"].strip() and set(entry["secret_names"]) == set(entry["secret_labels"])
    assert "display_name" in listed["bad_one.py"]["error"]
    assert listed["broken.py"]["display_name"] == "Broken" and listed["broken.py"]["error"]


def mounts(service: str) -> list[str]:
    compose = yaml.safe_load((ROOT / "selfhost" / "compose.yaml").read_text())  # anchors and merges resolved
    return compose["services"][service]["volumes"]


@pytest.mark.parametrize("service", ["backend", "worker-slow", "worker-long"])
def test_the_connectors_folder_is_mounted_read_only_where_connectors_run(service):
    assert "${CONNECTORS_DIR:-./selfhost/connectors}:/app/connectors:ro" in [v.split("  #")[0] for v in mounts(service)]


def test_the_folder_is_set_in_env_example_and_carried_in_the_offline_bundle():
    assert "\nCONNECTORS_DIR=\n" in (ROOT / "selfhost" / ".env.example").read_text()
    assert "selfhost/connectors" in (ROOT / "selfhost" / "scripts" / "save-images.sh").read_text()
