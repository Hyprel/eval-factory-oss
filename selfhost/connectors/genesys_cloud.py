# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Genesys Cloud CX: the voice calls a human rep took, with Genesys's transcript and recording (docs/network.md).

The credential holds     {"client_id": "...", "client_secret": "..."} of an OAuth client with the Client Credentials grant,
                         allowed to read conversation analytics, transcripts, recordings and queues.

A call with no transcript in Genesys is handed over with its recording only, and Eval Factory transcribes it.
"""
from __future__ import annotations

import ipaddress
import os
import socket
import time
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime, timedelta, timezone
from typing import Any, Literal
from urllib.parse import quote, urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from hyprel_ingest import Conversation, Cursor, PullConnector, Turn, parse_timestamp

REGIONS = ("mypurecloud.com", "mypurecloud.ie", "mypurecloud.de", "mypurecloud.jp", "mypurecloud.com.au", "aps1.pure.cloud",
           "apne2.pure.cloud", "cac1.pure.cloud", "euw2.pure.cloud", "mec1.pure.cloud", "sae1.pure.cloud", "usw2.pure.cloud",
           "use2.us-gov-pure.cloud")
PAGE_SIZE = 100
MAX_INTERVAL = timedelta(days=31)  # the longest span one analytics query takes
RETRIES = 3
WAIT_S = 5.0  # for a recording still being prepared, or a rate limit that names no time
MAX_WAIT_S = 60.0


class GenesysError(RuntimeError):
    """Its message names a step and a status, never a secret, a token or an answer."""


def _hardened() -> bool:
    return os.environ.get("ENV", "").strip().lower() in ("production", "selfhost") or os.environ.get("HARDENED", "").strip().lower() == "true"


def _private_allowed() -> bool:
    return os.environ.get("ALLOW_PRIVATE_PROVIDER_URLS", "").strip().lower() not in ("false", "0", "no")


def _strict() -> bool:
    """Whether only public addresses may be called: a hardened server, or one that says no private ones."""
    return _hardened() or not _private_allowed()


def _public(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.is_global and not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified)


def _private_host(host: str) -> bool:
    """`localhost` or a literal address that is not public; a name is judged when it is looked up."""
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return not _public(host)
    except ValueError:
        return False


def _safe_url(url: str) -> bool:
    """https, or plain http to a private address where a developer's machine allows it."""
    parts = urlsplit(url)
    if not parts.hostname:
        return False
    return parts.scheme == "https" or (parts.scheme == "http" and not _strict() and _private_host(parts.hostname))


def _pinned(url: str) -> tuple[str, str, str]:
    """The URL with its host replaced by an address just checked, so that a second lookup cannot lead elsewhere; the Host
    header and the TLS name to keep. Refused unless https and every address of the host is public."""
    try:
        parts = urlsplit(url)
        host, port = parts.hostname or "", parts.port or 443
    except ValueError:
        raise GenesysError("connect: the address is not valid") from None
    if parts.scheme != "https" or not host:
        raise GenesysError("connect: the address is not https")
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        addresses = [str(info[4][0]).split("%")[0] for info in found]
        public = bool(addresses) and all(_public(a) for a in addresses)
    except (OSError, UnicodeError, ValueError):
        raise GenesysError("connect: the host does not resolve") from None
    if not public:
        raise GenesysError("connect: the host is not a public address")
    address = min(addresses, key=lambda a: ":" in a)  # IPv4 first: the server may have no IPv6

    def netloc(name: str) -> str:
        name = f"[{name}]" if ":" in name else name
        return name if port == 443 else f"{name}:{port}"

    return urlunsplit((parts.scheme, netloc(address), parts.path, parts.query, "")), netloc(host), host


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    region: str = "aps1.pure.cloud"
    queue_ids: list[str] = Field(default_factory=list, description="Genesys queue ids, separated with commas. Empty: every queue.")
    agent_channel: Literal["auto", "left", "right"] = Field(default="auto", description="The rep's side of a stereo recording.")
    include_recordings: bool = True
    api_base_url: str = ""  # a test stub; refused on a hardened server
    auth_base_url: str = ""

    @field_validator("region")
    @classmethod
    def _known_region(cls, value: str) -> str:
        if value not in REGIONS:
            raise ValueError("not a Genesys Cloud region")
        return value

    @field_validator("queue_ids")
    @classmethod
    def _queues(cls, value: list[str]) -> list[str]:
        return [q.strip() for q in value if q.strip()]

    @field_validator("api_base_url", "auth_base_url")
    @classmethod
    def _custom_address(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if value and (_hardened() or not _safe_url(value) or (_strict() and _private_host(urlsplit(value).hostname or ""))):
            raise ValueError("a custom address is not allowed here")
        return value


class _Api:
    def __init__(self, config: Config, http: httpx.Client, secrets: Mapping[str, SecretStr]):
        self.http = http
        self.base = config.api_base_url or f"https://api.{config.region}"
        login = config.auth_base_url or f"https://login.{config.region}"
        answer = self._send("POST", f"{login}/oauth/token", "sign in", data={"grant_type": "client_credentials"},
                            auth=(secrets["client_id"].get_secret_value(), secrets["client_secret"].get_secret_value()))
        token = self._json(answer, "sign in").get("access_token")
        if not token:
            raise GenesysError("sign in: no token in the answer")
        self._headers = {"Authorization": f"Bearer {token}"}

    def _send(self, method: str, url: str, step: str, **kwargs: Any) -> httpx.Response:
        if _strict():  # every request: the signed links come from an answer, and a name can point anywhere
            url, host, name = _pinned(url)
            kwargs["headers"] = {**kwargs.get("headers", {}), "Host": host}
            kwargs["extensions"] = {"sni_hostname": name}
        for attempt in range(RETRIES + 1):
            answer = self.http.request(method, url, **kwargs)
            if answer.status_code != 429 or attempt == RETRIES:
                return answer
            try:
                wait = float(answer.headers.get("retry-after", WAIT_S))
            except ValueError:
                wait = WAIT_S
            time.sleep(min(max(wait, 0.0), MAX_WAIT_S))
        raise GenesysError(f"{step}: no answer")

    def _json(self, answer: httpx.Response, step: str) -> Any:
        if answer.status_code != 200:
            raise GenesysError(f"{step}: HTTP {answer.status_code}")
        return answer.json()

    def call(self, method: str, path: str, step: str, **kwargs: Any) -> httpx.Response:
        return self._send(method, f"{self.base}{path}", step, headers=self._headers, **kwargs)

    def conversations(self, config: Config, since: datetime, until: datetime) -> Iterator[dict[str, Any]]:
        start = since
        while start < until:
            end = min(start + MAX_INTERVAL, until)
            page = 1
            while True:
                body: dict[str, Any] = {"interval": f"{_iso(start)}/{_iso(end)}", "order": "asc", "orderBy": "conversationStart",
                                        "paging": {"pageSize": PAGE_SIZE, "pageNumber": page}}
                if config.queue_ids:
                    body["segmentFilters"] = [{"type": "or", "predicates": [{"dimension": "queueId", "value": q} for q in config.queue_ids]}]
                found = self._json(self.call("POST", "/api/v2/analytics/conversations/details/query", "list conversations", json=body),
                                   "list conversations").get("conversations") or []
                yield from found
                if len(found) < PAGE_SIZE:
                    break
                page += 1
            start = end

    def queue_name(self, queue_id: str, known: dict[str, str]) -> str:
        if queue_id not in known:
            answer = self.call("GET", f"/api/v2/routing/queues/{queue_id}", "read a queue")
            known[queue_id] = str(answer.json().get("name") or "") if answer.status_code == 200 else ""
        return known[queue_id]

    def transcript(self, conversation_id: str, communication_ids: list[str]) -> dict[str, Any]:
        """Genesys's transcript of the first call leg that has one; {} when none does."""
        for communication_id in communication_ids:
            answer = self.call("GET", f"/api/v2/speechandtextanalytics/conversations/{conversation_id}/communications/{communication_id}/transcripturl",
                               "find a transcript")
            if answer.status_code == 404:
                continue
            url = str(self._json(answer, "find a transcript").get("url") or "")
            if not _safe_url(url):
                raise GenesysError("find a transcript: the address is not https")
            # a signed link to storage: our token does not go with it
            return self._json(self._send("GET", url, "read a transcript"), "read a transcript")
        return {}

    def _recording(self, path: str, **params: str) -> httpx.Response | None:
        """One recordings request, asked again while Genesys prepares the audio; None when it still does."""
        for attempt in range(RETRIES + 1):
            answer = self.call("GET", path, "find a recording", params={"formatId": "WAV", **params})
            if answer.status_code != 202:
                return answer
            if attempt < RETRIES:
                time.sleep(WAIT_S)
        return None

    def _combined(self, path: str) -> str | None:
        """The one file with both sides of a recording that is listed side by side; "" when there is none."""
        answer = self._recording(path, download="true")
        if answer is None:
            return None
        if answer.status_code == 404:
            return ""
        media = (self._json(answer, "find a recording") or {}).get("mediaUris") or {}
        uris = _uris(media)
        if "S" in uris:
            return uris["S"]
        return next(iter(uris.values())) if len(uris) == 1 and not {"0", "1"} <= set(media) else ""

    def recording_url(self, conversation_id: str) -> str | None:
        """A link to the call's audio with both sides; "" when there is none; None when Genesys is still preparing it."""
        path = f"/api/v2/conversations/{conversation_id}/recordings"
        answer = self._recording(path)
        if answer is None:
            return None
        if answer.status_code == 404:
            return ""
        for recording in self._json(answer, "find a recording") or []:
            if recording.get("media") not in (None, "audio"):
                continue
            media = recording.get("mediaUris") or {}
            uris = _uris(media)
            if "S" in uris:  # stereo
                return uris["S"]
            if len(uris) == 1 and not {"0", "1"} <= set(media):
                return next(iter(uris.values()))
            # a file per side: never one of them alone, which would drop what the other person said
            if uris and (recording_id := str(recording.get("id") or "")):
                url = self._combined(f"{path}/{quote(recording_id, safe='')}")
                if url is None or url:
                    return url
        return ""


def _uris(media: Mapping[str, Any]) -> dict[str, str]:
    return {key: url for key, value in media.items() if (url := str((value or {}).get("mediaUri") or ""))}


def _iso(at: datetime) -> str:
    return at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _legs(row: Mapping[str, Any]) -> tuple[dict[str, Any] | None, list[str], str]:
    """The rep who took a voice call (None when nobody did), its call legs (the caller's first) and its queue."""
    rep, queue_id = None, ""
    legs: dict[str, list[str]] = {"customer": [], "external": [], "agent": []}
    for participant in row.get("participants") or []:
        purpose = participant.get("purpose")
        for session in participant.get("sessions") or []:
            for segment in session.get("segments") or []:
                if segment.get("queueId") and (purpose == "agent" or not queue_id):
                    queue_id = str(segment["queueId"])
            if session.get("mediaType") != "voice" or purpose not in legs:
                continue
            legs[purpose].append(str(session.get("sessionId") or ""))
            if purpose == "agent":
                rep = participant  # the last rep of a transferred call
    return rep, [s for s in (*legs["customer"], *legs["external"], *legs["agent"]) if s], queue_id


def _turns(transcript: Mapping[str, Any], started_at: datetime) -> list[Turn]:
    phrases = [p for t in transcript.get("transcripts") or [] for p in t.get("phrases") or []]
    start_ms = started_at.timestamp() * 1000
    turns: list[Turn] = []
    for phrase in sorted(phrases, key=lambda p: p.get("startTimeMs") or 0):
        purpose = phrase.get("participantPurpose")
        text = str(phrase.get("text") or "").strip()
        if purpose not in ("internal", "external") or not text:
            continue
        role = "assistant" if purpose == "internal" else "user"  # "assistant" is the side that is judged: here the rep
        at = phrase.get("startTimeMs")
        begin = None if at is None else max(float(at) - start_ms, 0.0)
        length = (phrase.get("duration") or {}).get("milliseconds")
        turns.append(Turn(role=role, content=text, start_ms=begin, end_ms=None if begin is None or length is None else begin + float(length)))
    return turns


class GenesysCloud(PullConnector[Config]):
    name = "genesys_cloud"
    display_name = "Genesys Cloud CX"
    description = "Voice calls taken by your contact center's reps, with their transcripts and recordings"
    Config = Config
    secret_names = ("client_id", "client_secret")
    secret_labels = {"client_id": "OAuth Client ID", "client_secret": "OAuth Client Secret"}
    sample_rows = [
        {"conversation_id": "demo-1", "started_at": "2026-01-05T10:00:00Z", "ended_at": "2026-01-05T10:03:00Z",
         "queue_id": "queue-demo", "queue_name": "Meridian Support", "human_rep_name": "Priya Nair", "human_rep_id": "rep-demo",
         "recording_url": "",
         "transcript": {"transcripts": [{"phrases": [
             {"participantPurpose": "internal", "text": "Thank you for calling Meridian Support.", "startTimeMs": 1767607201000,
              "duration": {"milliseconds": 2000}},
             {"participantPurpose": "external", "text": "My card has not arrived.", "startTimeMs": 1767607204000,
              "duration": {"milliseconds": 1500}}]}]}},
    ]

    def fetch(self, config: Config, secrets: Mapping[str, SecretStr], cursor: Cursor, cutoff: datetime) -> Iterator[Conversation]:
        verify = os.environ.get("REQUESTS_CA_BUNDLE") or True  # EXTRA_CA_FILE's bundle
        options: dict[str, Any] = {}
        if _strict():
            # no proxy from the environment, which would look the name up again; and no connection kept, which would carry
            # one name's TLS over to another name on the same address
            options = {"trust_env": False, "limits": httpx.Limits(max_keepalive_connections=0)}
        with httpx.Client(timeout=30.0, follow_redirects=False, verify=verify, **options) as http:
            api = _Api(config, http, secrets)
            yield from self.build(self._rows(api, config, cursor.last_cutoff, cutoff), config)

    def _rows(self, api: _Api, config: Config, since: datetime, cutoff: datetime) -> Iterator[dict[str, Any]]:
        queues: dict[str, str] = {}
        seen: set[str] = set()
        for found in api.conversations(config, since, cutoff):
            conversation_id = str(found.get("conversationId") or "")
            if not conversation_id or conversation_id in seen or not found.get("conversationEnd"):  # still going on
                continue
            seen.add(conversation_id)
            if not since < parse_timestamp(found["conversationEnd"]) <= cutoff:
                continue
            rep, legs, queue_id = _legs(found)
            if rep is None:  # no person took it
                continue
            transcript = api.transcript(conversation_id, legs)
            url = api.recording_url(conversation_id) if config.include_recordings else ""
            if not _turns(transcript, parse_timestamp(found["conversationStart"])):
                if url is None:  # nothing to store yet: fail the run, so that the call is read again
                    raise GenesysError("find a recording: still being prepared")
                if not url:  # neither words nor audio
                    continue
            yield {"conversation_id": conversation_id, "started_at": found["conversationStart"], "ended_at": found["conversationEnd"],
                   "queue_id": queue_id, "queue_name": api.queue_name(queue_id, queues) if queue_id else "",
                   "human_rep_name": str(rep.get("participantName") or ""), "human_rep_id": str(rep.get("userId") or ""),
                   "recording_url": url or "", "transcript": transcript}

    def build(self, rows: Iterable[Mapping[str, Any]], config: Config) -> Iterator[Conversation]:
        for row in rows:
            started_at = parse_timestamp(row["started_at"])
            metadata = {"genesys_conversation_id": row["conversation_id"], "queue_id": row["queue_id"], "queue_name": row["queue_name"],
                        "human_rep_name": row["human_rep_name"], "human_rep_id": row["human_rep_id"]}
            if config.agent_channel != "auto":
                metadata["agent_channel"] = config.agent_channel
            yield Conversation(source_type=self.name, external_id=row["conversation_id"], channel="voice", environment="production",
                               started_at=started_at, ended_at=parse_timestamp(row["ended_at"]), recording_url=row["recording_url"],
                               metadata=metadata, steps=list(_turns(row["transcript"], started_at)))
