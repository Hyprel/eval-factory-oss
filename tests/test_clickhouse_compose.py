# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The hosted release carries the ClickHouse settings inside its compose.yaml; they stay the self-host bundle's two
files. And only the backend waits for a ClickHouse that publishes no port."""
from pathlib import Path
from xml.etree import ElementTree

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name, file", [("clickhouse_config", "config.xml"), ("clickhouse_users", "users.xml")])
def test_the_release_carries_the_same_clickhouse_settings(name, file):
    deployed = yaml.safe_load((ROOT / "deploy" / "compose.yaml").read_text())["configs"][name]["content"]
    assert deployed.strip() == (ROOT / "selfhost" / "clickhouse" / file).read_text().strip()


def test_the_small_pool_leaves_room_for_mutations():
    """A mutation waits for a slot: the pool size times this ratio. With 4 x 2 a delete over many parts waits between rounds."""
    server = ElementTree.parse(ROOT / "selfhost" / "clickhouse" / "config.xml").getroot()
    pool, ratio = (server.findtext(n) for n in ("background_pool_size", "background_merges_mutations_concurrency_ratio"))
    assert pool and ratio and int(pool) * int(ratio) >= 16


@pytest.mark.parametrize("compose, backend", [("selfhost/compose.yaml", "backend"), ("the compose file", "app"), ("e2e/compose.e2e.yaml", "backend")])
def test_the_backend_waits_for_clickhouse_which_publishes_no_port(compose, backend):
    services = yaml.safe_load((ROOT / compose).read_text())["services"]
    assert "ports" not in services["clickhouse"] and "26.3-alpine" in services["clickhouse"]["image"]
    assert services[backend]["depends_on"]["clickhouse"] == {"condition": "service_healthy"}


def test_ci_gives_the_provider_stub_check_a_clickhouse():
    """It starts the app without tests/conftest.py, so the job's TEST_CLICKHOUSE_URL does not reach it."""
    steps = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())["jobs"]["backend"]["steps"]
    stub = [s for s in steps if "e2e/provider-stub/test_app.py" in s.get("run", "")]
    assert stub and all(s["env"]["CLICKHOUSE_URL"].startswith("http://") for s in stub)


def test_ci_runs_its_own_clickhouse_and_removes_it():
    """The Mac mini runner has no `services:` blocks: each job starts and removes its containers itself."""
    job = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())["jobs"]["backend"]
    assert "services" not in job
    steps = {s.get("name"): s for s in job["steps"]}
    start, stop = steps["Start ClickHouse"]["run"], steps["Stop ClickHouse"]
    assert "clickhouse/clickhouse-server:26.3-alpine" in start and '--query "SELECT 1"' in start
    assert stop["if"] == "always()" and "docker rm -f" in stop["run"]


def test_ci_clickhouse_shares_no_port_and_removes_no_other_job_s_container():
    """Two jobs run side by side on the Mac mini."""
    job = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())["jobs"]["backend"]
    steps = {s.get("name"): s for s in job["steps"]}
    start = steps["Start ClickHouse"]["run"]
    assert "-p 127.0.0.1::8123" in start and "docker ps" not in start and "8123" not in str(job.get("env", {}))


@pytest.mark.skipif(not (ROOT / ".github" / "workflows" / "images.yml").is_file(), reason="images.yml is not in the public repository")
def test_the_offline_install_untags_only_this_job_s_clickhouse_image():
    text = (ROOT / ".github" / "workflows" / "images.yml").read_text()
    assert 'echo "VOICE_BENCH_CLICKHOUSE_IMAGE=$image" >> "$GITHUB_ENV"' in text and "voice-bench-ci/clickhouse:${VOICE_BENCH_VERSION}" in text
