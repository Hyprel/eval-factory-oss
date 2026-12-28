# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A genuine signed recording link is not blanked because its hex signature holds a card-like number. The number in a
comment is its point in the contract. Every value is fixed and synthetic."""
from collections.abc import Iterator

import pytest
from app import intake_mask
from app.config import settings
from app.main import app
from conftest import sign_in
from fastapi.testclient import TestClient

FAIL = "18177a938cf6fa57ffeb1994a4b045656d230a7d445856121923132407b38a0d"  # holds a card-like digit run
CLEAN = "9f8a76b5c4d3e2f1a0987654321098765432abcdef0123456789abcdef012345"
LETTERS = "abcdefacebdfcafebeadfaceabedcfdaebcfadbecfaedbac"  # 48, no padding
S3 = "https://my-bucket.s3.ap-south-1.amazonaws.com/calls/rec.wav"
QUERY = ("X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=EXAMPLEKEY%2F20261201%2Fap-south-1%2Fs3%2Faws4_request"
         "&X-Amz-Date=20261201T101010Z&X-Amz-Expires=900&X-Amz-SignedHeaders=host")
REDACTED = "[URL_REDACTED]"


def signed(sig: str, base: str = S3, name: str = "X-Amz-Signature") -> str:
    return f"{base}?{QUERY}&{name}={sig}"


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with TestClient(app) as c:  # app start migrates: masking reads the project's policy
        sign_in(c, "Signed link contract")
        yield c


@pytest.fixture(autouse=True)
def masking(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "pii_masking", True)
    monkeypatch.setattr(settings, "piimask_tag_key", "pii-test-key")
    monkeypatch.setattr(settings, "piimask_config", "")


def masked(url: str) -> str:
    return intake_mask.mask_delivery(0, "observe", {"voice_recording_url": url})[0]["voice_recording_url"]


@pytest.mark.parametrize("url", [  # 1
    signed(FAIL),
    *(signed(FAIL, f"https://{host}/b/rec.wav") for host in (
        "amazonaws.com", "s3.amazonaws.com", "s3.amazonaws.com:443", "amazonaws.com.cn", "b.s3.cn-north-1.amazonaws.com.cn",
        "storage.googleapis.com", "b.storage.googleapis.com")),
    *(signed(FAIL * n, "https://storage.googleapis.com/b/rec.wav", "X-Goog-Signature") for n in (1, 2, 4, 8)),
    signed(FAIL.upper()),
    signed(FAIL, name="x-amz-signature"),
    signed(FAIL, name="X-AMZ-SIGNATURE"),
    f"{signed(FAIL)}&X-Amz-Signature={FAIL}",
])
def test_genuine_signed_link_stays(url: str):
    assert masked(url) == url


def test_the_intake_route_keeps_the_link(client: TestClient):  # 1
    url = signed(FAIL)
    r = client.post("/observability/v1/observe/", json={"call_id": "signed-link-1", "voice_recording_url": url,
                                                       "transcript": [{"role": "user", "content": "Hello"}]})
    assert r.status_code == 201, r.text
    assert client.get(f"/api/v1/calls/{r.json()['id']}").json()["recording_url"] == url


@pytest.mark.parametrize("sig", [  # 2
    "4111111111111111" + "a" * 48,          # padding, and a card
    "4111111111111111" + LETTERS,           # one change between digits and letters
    LETTERS[:24] + "4111111111111111" + LETTERS[24:],  # two changes
    "9876501234" + LETTERS + LETTERS[:6],   # a mobile number
    "4532015112830366" + LETTERS,           # a card only the "at most twice" rule catches
    FAIL[:-8] + "a" * 8,                    # padding alone: one character eight times
    FAIL[:-12] + "1b2c" * 3,                # padding alone: one block three times
])
def test_a_signature_typed_around_a_number_is_refused(sig: str):
    assert masked(signed(sig)) == REDACTED


@pytest.mark.parametrize("base", [  # 3
    "https://r.example.com/",
    "https://amazonaws.com.evil.test/rec.wav",
    "https://notamazonaws.com/rec.wav",
    "https://s3-amazonaws.com/rec.wav",
    "https://evilstorage.googleapis.com/rec.wav",
    "https://googleapis.com/rec.wav",
    "https://storage.googleapis.com.evil.test/rec.wav",
    "https://r.example.com/s3.amazonaws.com/rec.wav",
    "https://s3.amazonaws.com@evil.test/rec.wav",
    "https://s3.amazonaws.com:443@evil.test/rec.wav",
    "https://user@s3.amazonaws.com/rec.wav",
    "https://evil.test:s3.amazonaws.com/rec.wav",
    "http://s3.amazonaws.com/b/rec.wav",
])
def test_other_hosts_and_schemes_are_as_before(base: str):
    assert masked(signed(FAIL, base)) == REDACTED


@pytest.mark.parametrize("url", [  # 4
    signed(FAIL[:-1]),                       # 63
    signed(FAIL + "b"),                      # 65
    signed(FAIL + FAIL[:32]),                # 96
    signed(FAIL[31:63]),                     # 32, with the digit run
    signed(FAIL[:-1] + "g"),                 # not hex
    signed(FAIL.replace("4458", "%34458", 1)),  # a digit percent-encoded
    signed("%34" + "%31" * 15 + LETTERS),    # a card, percent-encoded
    f"{signed(FAIL)}&X-Amz-Signature={'4111111111111111' + LETTERS}",
    f"{signed('4111111111111111' + LETTERS)}&X-Amz-Signature={FAIL}",
    f"{signed(FAIL)}&X-Goog-Signature={'4111111111111111' + LETTERS}",
])
def test_anything_but_an_exact_signature_is_judged_as_before(url: str):
    assert masked(url) == REDACTED


@pytest.mark.parametrize("url", [  # 5
    signed(FAIL, "https://s3.amazonaws.com/b/9876501299/rec.wav"),
    f"{signed(FAIL)}&caller=9876501299",
    f"{signed(FAIL)}#9876501299",
    signed(CLEAN, "https://s3.amazonaws.com/b/9876501299/rec.wav"),
])
def test_the_rest_of_the_link_is_still_judged(url: str):
    assert masked(url) == REDACTED


@pytest.mark.parametrize(("value", "suspect"), [  # 6
    (FAIL, True),
    (CLEAN, False),
    ("4111111111111111" + "a" * 48, True),
    (FAIL * 2, False),
    ("78255d6807923986", True),                  # span ids
    ("ab9876501234cdef", True),
    ("1a2b3c4d5e6f7a8b", False),
    ("abcdef9876501234fedcbaacebdfcafe", True),  # trace ids, id tokens, names in paths
    ("7a1f3c9e5b2d8a4c6f0e1d2c3b4a5968", False),
    ("4532015112830366a000000000000000", True),
])
def test_suspect_hex_answers_as_before(value: str, suspect: bool):
    assert intake_mask._suspect_hex(value) is suspect


def test_a_hex_name_in_a_path_is_judged_as_before():  # 6
    assert masked(f"https://s3.amazonaws.com/b/{FAIL}.wav") == REDACTED
    assert masked(f"https://s3.amazonaws.com/b/{CLEAN}.wav") != REDACTED
