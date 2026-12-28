# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Google Vertex AI with a service-account key: what the key says, and the short-lived OAuth token it is traded for.

Nothing raised or logged here holds the private key, the key file or a token.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import jwt
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from .. import netguard
from ..config import settings

DEFAULT_TOKEN_URI = "https://oauth2.googleapis.com/token"
DEFAULT_LOCATION = "global"
SCOPE = "https://www.googleapis.com/auth/cloud-platform"
REFRESH_BEFORE_S = 300.0
TIMEOUT_S = 15.0

_PROJECT_ID = re.compile(r"[a-z][a-z0-9-]{4,28}[a-z0-9]")
_MULTI_REGIONS = ("us", "eu")
_LOCATION = re.compile(r"global|us|eu|[a-z]+-[a-z]+[0-9]+")

_tokens: dict[str, tuple[str, float]] = {}  # (token, time.monotonic() at which it expires)
# a lock belongs to the event loop it is used on, and a worker starts one loop per job. A contended lock holds its loop,
# so closed loops are dropped by hand (a weak dictionary would never let them go).
_locks: dict[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]] = {}
# parsing a PEM takes tens of milliseconds on the event loop; by the PEM's digest, never the PEM itself
_keys: dict[str, RSAPrivateKey] = {}
MAX_KEYS = 64


class VertexAuthError(ValueError):
    pass


@dataclass
class ServiceAccount:
    client_email: str
    project_id: str
    location: str
    token_uri: str
    endpoint_base: str  # a test stub in place of Google's endpoint; always "" on a hardened server
    private_key: str = field(repr=False)
    signing_key: RSAPrivateKey = field(repr=False)

    @property
    def base_url(self) -> str:
        """The OpenAI-compatible endpoint of this project and location."""
        if self.endpoint_base:
            return self.endpoint_base
        if self.location in _MULTI_REGIONS:
            host = f"aiplatform.{self.location}.rep.googleapis.com"
        elif self.location == "global":
            host = "aiplatform.googleapis.com"
        else:
            host = f"{self.location}-aiplatform.googleapis.com"
        return f"https://{host}/v1beta1/projects/{self.project_id}/locations/{self.location}/endpoints/openapi"


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _signing_key(pem: str) -> RSAPrivateKey | None:
    """The PEM's RSA key, parsed once; None when it is no such key."""
    try:
        data = pem.encode()
        digest = hashlib.sha256(data).hexdigest()
        if cached := _keys.get(digest):
            return cached
        key = load_pem_private_key(data, password=None)
    except Exception:  # whatever the reason, the answer is the same and must not quote the key
        return None
    if not isinstance(key, RSAPrivateKey):
        return None
    while len(_keys) >= MAX_KEYS:
        _keys.pop(next(iter(_keys)), None)
    _keys[digest] = key
    return key


def service_account(secret: str, meta: Mapping[str, Any] | None = None) -> ServiceAccount:
    """The key file and the credential's details, checked. VertexAuthError with a sentence that quotes neither."""
    meta = meta or {}
    try:
        info = json.loads(secret)
    except (ValueError, RecursionError):
        info = None
    if not isinstance(info, dict):
        raise VertexAuthError("The secret must be the service-account JSON key file, a JSON object")
    if info.get("type") != "service_account":
        raise VertexAuthError('The JSON is not a service-account key: its "type" must be "service_account"')
    email = _text(info.get("client_email"))
    if "@" not in email or not email.isprintable():
        raise VertexAuthError("The service-account JSON has no valid client_email")
    pem = info.get("private_key")
    key = _signing_key(pem) if isinstance(pem, str) else None
    if not isinstance(pem, str) or key is None:
        raise VertexAuthError("The service-account JSON has no valid RSA private_key")
    project_id = _text(meta.get("project_id")) or _text(info.get("project_id"))
    if not _PROJECT_ID.fullmatch(project_id):
        raise VertexAuthError("project_id: a GCP project ID is required (6 to 30 lowercase letters, digits and '-')")
    location = _text(meta.get("location")) or DEFAULT_LOCATION
    if not _LOCATION.fullmatch(location):
        raise VertexAuthError("location: use global, us, eu, or a region such as us-central1")
    token_uri = _text(info.get("token_uri")) or DEFAULT_TOKEN_URI
    if settings.hardened and not token_uri.lower().startswith("https://"):
        raise VertexAuthError("token_uri must start with https://")
    endpoint_base = "" if settings.hardened else _text(meta.get("endpoint_base")).rstrip("/")
    return ServiceAccount(email, project_id, location, token_uri, endpoint_base, pem, key)


def _private_allowed() -> bool | None:
    """A hardened server signs in at public addresses only, whatever ALLOW_PRIVATE_PROVIDER_URLS says."""
    return False if settings.hardened else None


def check_urls(account: ServiceAccount) -> None:
    """VertexAuthError when an address the key or the details name may not be called. Blocks on DNS."""
    for label, url in (("token_uri", account.token_uri), ("endpoint_base", account.endpoint_base)):
        if not url:
            continue
        try:
            netguard.check(url, allow_private=_private_allowed(), https_unless_private=True)
        except netguard.UnsafeURL as exc:
            raise VertexAuthError(f"{label} is refused: {exc}") from None


def redact(text: str, token: str) -> str:
    """`text` without the token, for an answer that repeats what it was sent."""
    return text.replace(token, "***") if len(token) >= 8 else text


def _cache_key(account: ServiceAccount) -> str:
    joined = "\0".join((account.client_email, account.private_key, account.token_uri))
    return hashlib.sha256(joined.encode("utf-8", "surrogatepass")).hexdigest()


def _cached(key: str) -> str:
    token, expires_at = _tokens.get(key, ("", 0.0))
    return token if expires_at - time.monotonic() >= REFRESH_BEFORE_S else ""


def forget(account: ServiceAccount, token: str) -> None:
    """Drop a token the endpoint refused, unless another caller has already replaced it."""
    key = _cache_key(account)
    if _tokens.get(key, ("", 0.0))[0] == token:
        del _tokens[key]


def _drop_closed_loops() -> None:
    for loop in [loop for loop in list(_locks) if loop.is_closed()]:
        _locks.pop(loop, None)


async def access_token(account: ServiceAccount) -> str:
    _drop_closed_loops()
    key = _cache_key(account)
    if token := _cached(key):
        return token
    async with _locks.setdefault(asyncio.get_running_loop(), {}).setdefault(key, asyncio.Lock()):
        if token := _cached(key):
            return token
        asked_at = time.monotonic()
        token, lifetime = await _mint(account)
        _tokens[key] = (token, asked_at + lifetime)
        return token


async def _mint(account: ServiceAccount) -> tuple[str, float]:
    now = int(time.time())
    assertion = jwt.encode({"iss": account.client_email, "scope": SCOPE, "aud": account.token_uri, "iat": now, "exp": now + 3600},
                           account.signing_key, algorithm="RS256")
    try:
        resp = await netguard.request("POST", account.token_uri, data={"grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer", "assertion": assertion},
                                      timeout=TIMEOUT_S, allow_private=_private_allowed(), https_unless_private=True)
    except netguard.UnsafeURL as exc:
        raise VertexAuthError(f"token_uri is refused: {exc}") from None
    except Exception as exc:
        raise VertexAuthError(f"Could not reach the Google token endpoint: connection error ({type(exc).__name__})") from None
    try:
        body = resp.json()
    except ValueError:
        body = None
    body = body if isinstance(body, dict) else {}
    if resp.status_code != 200:
        # the error code only: the rest of the body may repeat what was sent
        code = body.get("error")
        said = f": {code}" if isinstance(code, str) and re.fullmatch(r"[a-z_]{1,64}", code) else ""
        raise VertexAuthError(f"Google refused the service-account key (token endpoint answered {resp.status_code}{said}). "
                              "Check that the key is active and this server's clock is right.")
    token = body.get("access_token")
    if not isinstance(token, str) or not re.fullmatch(r"[\x21-\x7e]+", token):  # a header the client refuses is quoted in its error
        raise VertexAuthError("The token endpoint answered without a usable access token")
    lifetime = body.get("expires_in")
    return token, float(lifetime) if isinstance(lifetime, (int, float)) else 3600.0
