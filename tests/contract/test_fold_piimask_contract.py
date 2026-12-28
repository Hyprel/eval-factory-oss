# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract: piimask lives in packages/piimask (no vendored wheel), and a verification tool's
`arguments.code` (or otp, passcode, pin, token) is stored as a [SECRET_<10hex>] tag, other tools' codes untouched."""
import gzip
import importlib.metadata
import json
import os
import re
import secrets
import subprocess
import sys
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlsplit

import piimask
import pytest
import yaml
from app import intake_mask
from app.config import settings
from app.db import session_scope
from app.main import app
from app.models import CallLog
from app.services import scoring as calls_router
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "packages" / "piimask"
EXPORT = ROOT / "scripts" / "oss" / "export.py"
private_repo = pytest.mark.skipif(not EXPORT.is_file(), reason="release files of the private repo are not in this build")

SECRET_TAG = re.compile(r"\[SECRET_[0-9a-f]{10}\]")
EXAMPLES = {"saas-01-2fa-lockout": "419072", "saas-05-cancel-respected": "770318"}
VERIFY_TOOLS = ("check_verification_code", "verify_otp", "confirm_2fa_code", "validate_mfa_pin", "verify_passcode",
                "check_security_code")
CODES = {"code": "583920", "otp": "274619", "passcode": "805173", "pin": "4826", "token": "661942"}
OTHER_CALLS = (("lookup_country", "IN"), ("http_request", 404), ("get_error_details", "ERR_TIMEOUT"),
               ("apply_promo", "SAVE20"), ("book_airport", "SFO"))


def code_lines(path: Path) -> list[str]:
    text = path.read_text().replace("\\\n", " ")
    return [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]


def test_the_vendored_wheel_is_gone():
    assert not (ROOT / "vendor").exists()
    assert not list(ROOT.glob("vendor/piimask-*.whl"))


def test_pyproject_takes_piimask_from_packages():
    text = (ROOT / "pyproject.toml").read_text()
    assert "vendor/" not in text
    config = tomllib.loads(text)
    assert any(re.match(r"piimask\b", d) for d in config["project"]["dependencies"])
    uv = config["tool"]["uv"]
    source = uv["sources"]["piimask"]
    if source.get("workspace"):
        assert any(PACKAGE in ROOT.glob(member) for member in uv["workspace"]["members"])
    else:
        assert (ROOT / source["path"]).resolve() == PACKAGE.resolve()
    assert (PACKAGE / "pyproject.toml").is_file()
    assert (PACKAGE / "piimask" / "__init__.py").is_file()


def test_the_imported_piimask_is_the_bundled_one():
    dist = importlib.metadata.distribution("piimask")
    assert dist.version == "0.4.0"
    module = Path(piimask.__file__).resolve()
    if not module.is_relative_to(PACKAGE.resolve()):
        origin = json.loads(dist.read_text("direct_url.json") or "{}").get("url", "")
        assert Path(unquote(urlsplit(origin).path)).resolve() == PACKAGE.resolve(), f"{module} installed from {origin!r}"


def test_the_bundled_package_tests_pass():
    assert (PACKAGE / "tests").is_dir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PIIMASK_", "PYTEST_"))}
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "packages/piimask/tests"],
                         cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    tail = run.stdout[-4000:] + run.stderr[-2000:]
    assert run.returncode == 0, tail
    summary = run.stdout.strip().splitlines()[-1]
    passed = re.search(r"(\d+) passed", summary)
    assert passed and int(passed[1]) >= 450, tail
    assert not re.search(r"\d+ (failed|error)", summary), tail


def test_the_image_copies_the_package_and_not_vendor():
    lines = code_lines(ROOT / "Dockerfile")
    assert any(re.match(r"COPY\s+(--\S+\s+)*packages/piimask/?\s", line) for line in lines)
    assert not [line for line in lines if "vendor/" in line]


@private_repo
def test_the_export_allowlist_lists_the_package_and_not_vendor():
    lines = code_lines(ROOT / "scripts" / "oss" / "allowlist.txt")
    assert "packages/piimask/" in lines
    assert not [line for line in lines if line.startswith("vendor")]


@private_repo
def test_the_strict_oss_export_ships_the_package(tmp_path):
    """--strict also fails on uncommitted exported files: commit before running this."""
    out = tmp_path / "export"
    run = subprocess.run([sys.executable, str(EXPORT), "--strict", "--out", str(out)],
                         cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "BLOCKING findings: 0" in run.stdout, run.stdout
    assert (out / "packages" / "piimask" / "piimask" / "__init__.py").is_file()
    assert not (out / "vendor").exists()


@private_repo
def test_ci_runs_the_package_tests():
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    commands = [line for job in workflow["jobs"].values() for step in job.get("steps", [])
                for line in step.get("run", "").replace("\\\n", " ").splitlines() if not line.strip().startswith("#")]
    assert [line for line in commands if "pytest" in line and "packages/piimask/tests" in line]


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", True)
    monkeypatch.setattr(settings, "piimask_tag_key", "pii-test-key")
    monkeypatch.setattr(settings, "piimask_config", "")

    async def score(call_id):
        return None

    monkeypatch.setattr(calls_router, "_score_and_alert", score)
    with TestClient(app) as c:
        sign_in(c, f"OTP {secrets.token_hex(3)}")
        yield c


def example(name: str) -> dict:
    return json.loads((ROOT / "selfhost" / "examples" / "calls" / f"{name}.json").read_text())


def assert_no_otp(turns: list[dict], code: str) -> None:
    assert code not in json.dumps(turns)
    spoken = re.compile(r"\W*".join(code))
    assert not [t["content"] for t in turns if spoken.search(t["content"])]
    checks = [t["data"] for t in turns if (t.get("data") or {}).get("name") == "check_verification_code"]
    assert len(checks) == 1
    assert SECRET_TAG.fullmatch(checks[0]["arguments"]["code"]), checks[0]["arguments"]


@pytest.mark.parametrize("name", EXAMPLES)
def test_an_example_delivery_holds_no_otp(client, name):
    out = intake_mask.mask_delivery(0, "observe", example(name))[0]
    assert_no_otp(out["transcript"], EXAMPLES[name])


@pytest.mark.parametrize("name", EXAMPLES)
def test_an_example_record_and_its_turns_hold_no_otp(client, name):
    call = example(name)
    record = intake_mask.mask_record(0, {"external_id": call["external_id"], "transcript": call["transcript"]})
    assert_no_otp(record["transcript"], EXAMPLES[name])
    assert_no_otp(intake_mask.mask_turns(0, call["transcript"]), EXAMPLES[name])


@pytest.mark.parametrize("name", EXAMPLES)
def test_an_example_added_over_http_is_stored_without_its_otp(client, name):
    call = example(name)
    external_id = f"otp-contract-{name}"
    r = client.post("/api/v1/calls/add", data={"transcript": json.dumps(call["transcript"]), "external_id": external_id})
    assert r.status_code == 200, r.text
    with session_scope() as db:
        rows = db.scalars(select(CallLog).where(CallLog.external_id == external_id)).all()
        assert rows
        for row in rows:
            assert_no_otp(row.transcript, EXAMPLES[name])
            assert EXAMPLES[name] not in json.dumps([row.call_metadata, row.dynamic_variables], default=str)
    for path in (settings.data_dir / "raw").rglob("*.gz"):
        assert EXAMPLES[name] not in gzip.decompress(path.read_bytes()).decode("utf-8", "replace")


def data_turn(name: str, arguments) -> dict:
    return {"role": "tool_call", "content": "", "data": {"id": "tc_1", "name": name, "arguments": arguments}}


def function_turn(name: str, arguments) -> dict:
    call = {"id": "tc_1", "type": "function", "function": {"name": name, "arguments": arguments}}
    return {"role": "assistant", "content": "", "tool_calls": [call]}


def delivered(turns: list[dict]) -> list[dict]:
    return intake_mask.mask_delivery(0, "observe", {"call_id": "otp-shapes", "transcript": turns})[0]["transcript"]


def assert_one_tag(values: list) -> str:
    assert all(isinstance(v, str) and SECRET_TAG.fullmatch(v) for v in values), values
    assert len(set(values)) == 1, values
    return values[0]


@pytest.mark.parametrize("key", CODES)
@pytest.mark.parametrize("tool", VERIFY_TOOLS)
def test_a_verification_tool_argument_is_tagged_in_every_shape(client, tool, key):
    values = (CODES[key], int(CODES[key]))
    turns = [data_turn(tool, {key: v}) for v in values] + [data_turn(tool, json.dumps({key: v})) for v in values]
    out = delivered(turns)
    args = [t["data"]["arguments"] for t in out]
    tag = assert_one_tag([args[0][key], args[1][key], json.loads(args[2])[key], json.loads(args[3])[key]])
    assert [t["data"]["name"] for t in out] == [tool] * 4
    assert delivered(turns) == out
    again = intake_mask.mask_turns(0, turns[:1])[0]["data"]["arguments"][key]
    assert again == tag


@pytest.mark.parametrize("tool", VERIFY_TOOLS)
def test_a_function_style_tool_call_is_tagged_too(client, tool):
    values = (CODES["code"], int(CODES["code"]))
    out = delivered([function_turn(tool, json.dumps({"code": v})) for v in values]
                    + [function_turn(tool, {"code": v}) for v in values])
    args = [t["tool_calls"][0]["function"]["arguments"] for t in out]
    assert_one_tag([json.loads(args[0])["code"], json.loads(args[1])["code"], args[2]["code"], args[3]["code"]])


@pytest.mark.parametrize(("tool", "code"), OTHER_CALLS)
def test_another_tools_code_is_left_alone(client, tool, code):
    turns = [data_turn(tool, {"code": code}), data_turn(tool, json.dumps({"code": code})),
             function_turn(tool, json.dumps({"code": code}))]
    for out in (delivered(turns), intake_mask.mask_turns(0, turns),
                intake_mask.mask_record(0, {"external_id": "otp-other", "transcript": turns})["transcript"]):
        assert out[0]["data"]["arguments"] == {"code": code}
        assert type(out[0]["data"]["arguments"]["code"]) is type(code)
        assert json.loads(out[1]["data"]["arguments"]) == {"code": code}
        assert json.loads(out[2]["tool_calls"][0]["function"]["arguments"]) == {"code": code}
