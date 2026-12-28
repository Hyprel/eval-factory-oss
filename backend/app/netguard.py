# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Outbound URLs that users choose (a provider credential's base_url, an alert webhook, a recording link) must point at
the internet, or at a private address the operator listed.

Without this check a project admin could aim the server at its own neighbours (the auth server, the app, the metric
sandbox, the cloud metadata server, anything on a private network) and read the answer back. A URL passes when it is
http(s), its host is not one of the compose service names, and every address its name resolves to is public: not
loopback, private (RFC 1918, IPv6 ULA), link-local (169.254/16, fe80::/10, so not the metadata server), CGNAT
(100.64/10), multicast, reserved or unspecified.

ALLOWED_PRIVATE_HOSTS lists the private hosts that may be called all the same: names, IPs and CIDR ranges, each with an
optional port. It opens private addresses only (PRIVATE_NETS). Whatever it says, these stay closed: the metadata
server and all of link-local, our own services (by name and by the addresses they have now), and loopback, except one
exact loopback IP with its port (a model proxy beside the app). A name opens what it resolves to, never those.

On a laptop (anything but ENV=production or selfhost), or with ALLOW_PRIVATE_PROVIDER_URLS=true, every private and
loopback target is allowed, for a local model proxy such as http://127.0.0.1:3456/v1.

The check holds at the moment of the call: the connection goes to the very address that was checked (the URL's host is
swapped for the IP; the Host header and TLS SNI keep the name), so a DNS answer that changes in between (DNS
rebinding) cannot redirect it. `request` does this for one call, `client` for a whole httpx client, which is what the
model SDKs get (providers/llm.py). Redirects are never followed; a caller that follows them itself is checked per hop.

Through a company proxy (outbound.py) the proxy is asked for the checked address too, not for the name: it would look the
name up again, and a proxy that opens TLS itself hides from us that the answer was another. TLS and Host keep the name.
Only a listed host or a provider we ship (PROVIDER_HOSTS) goes by name, which also covers names only the proxy can look
up. Any other host gets https on port 443 and nothing else. An address that is private from here is called directly,
never handed to the proxy.

A model address gets the key and the conversations, so its callers pass `https_unless_private`: plain http then goes only
to an address that is private from here, also with the switch above on. A name that cannot be looked up here (only the
proxy knows it) cannot be told to be private, so it needs https even when listed.
"""
from __future__ import annotations

import asyncio
import ipaddress
import socket
import threading
import time
from collections.abc import Callable, Collection
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit

import httpx

from . import outbound
from .config import settings
from .database_url import SettingProblem
from .private_hosts import (
    BLOCKED_HOSTS,
    IP,
    METADATA_IPS,
    OWN_PORTS,
    OWN_SERVICES,
    PRIVATE_NETS,
    allowed_hosts,
    host_name,
    literal,
    plain,
)
from .private_hosts import not_public as _blocked_ip

# The providers' own hosts, fixed in our code (tests keep this in step). The proxy gets these by name, as it gets the
# listed ones.
PROVIDER_HOSTS = frozenset({
    "api.openai.com", "api.anthropic.com", "openrouter.ai", "api.groq.com", "agents.kore.ai", "apps.sarvam.ai",
    "oauth2.googleapis.com", "aiplatform.googleapis.com", "aiplatform.us.rep.googleapis.com", "aiplatform.eu.rep.googleapis.com",
})
OWN_TTL_S = 10.0


class UnsafeURL(ValueError):
    pass


class Unresolved(UnsafeURL):
    """The name has no address here."""


class NotEncrypted(UnsafeURL):
    """Plain http to a public model address."""


class TooLarge(ValueError):
    """The answer is longer than the caller takes. What was left of it was not read."""


class ProxyRefused(UnsafeURL):
    """Fine as an address, but it may not go through the company proxy like this."""


@dataclass
class Target:
    url: str
    scheme: str
    host: str
    port: int
    ips: list[str]
    proxy: Optional[str] = field(default=None, repr=False)  # may hold a password
    by_name: bool = False  # the proxy is asked for the name; else for ips[0], the address that was checked


# our own services


def _endpoints() -> list[tuple[str, int]]:
    """(host, port) of the services the settings name: sign-in, the sandbox, the database."""
    out = []
    for url in (settings.auth_url, settings.sandbox_url):
        try:
            parts = urlsplit(url.strip())
            if parts.hostname:
                out.append((host_name(parts.hostname), parts.port or (443 if parts.scheme == "https" else 80)))
        except ValueError:
            continue
    try:
        database = settings.database
        out.append((host_name(database.host), database.port))
    except (SettingProblem, ValueError):  # said at start
        pass
    return out


def _own_ports() -> frozenset[int]:
    local = {port for host, port in _endpoints() if host == "localhost" or ((ip := literal(host)) and ip.is_loopback)}
    return OWN_PORTS | local


def _addresses(host: str) -> set[IP]:
    try:
        return {plain(ipaddress.ip_address(ip)) for ip in _resolve(host, 0)}
    except UnsafeURL:
        return set()


_own_lock = threading.Lock()
_own_cache: dict[tuple[Any, ...], tuple[float, set[tuple[IP, Optional[int]]]]] = {}


def _own() -> set[tuple[IP, Optional[int]]]:
    """Where our own services are right now, as (address, port); port None is every port. Kept for a few seconds: only a
    call to a listed private address asks."""
    endpoints = _endpoints()
    key = tuple(endpoints)
    with _own_lock:
        hit = _own_cache.get(key)
        if hit and time.monotonic() - hit[0] < OWN_TTL_S:
            return hit[1]
    wanted: list[tuple[str, Collection[Optional[int]]]] = [(name, [None]) for name in OWN_SERVICES]
    wanted += [(host, [port]) for host, port in endpoints]
    wanted.append((socket.gethostname(), _own_ports()))
    with ThreadPoolExecutor(len(wanted)) as pool:
        found = list(pool.map(_addresses, [host for host, _ in wanted]))
    out = {(ip, port) for (_, ports), ips in zip(wanted, found) for ip in ips if not ip.is_loopback for port in ports}
    with _own_lock:
        _own_cache.clear()
        _own_cache[key] = (time.monotonic(), out)
    return out


def _listed(host: str, port: int) -> bool:
    """Is this very name in ALLOWED_PRIVATE_HOSTS, for this port?"""
    return any(a.name == host and a.port in (None, port) for a in allowed_hosts(settings.allowed_private_hosts) if a.name)


def _in_a_listed_net(ip: IP, port: int) -> bool:
    return any(a.net is not None and ip.version == a.net.version and ip in a.net and a.port in (None, port)
               for a in allowed_hosts(settings.allowed_private_hosts))


def _permitted(ip: IP, host: str, port: int) -> bool:
    """May a call to `host` go to this address, which is not public?"""
    ip = plain(ip)
    if ip in METADATA_IPS:
        return False
    if ip.is_loopback:  # typed as an IP and listed as that IP and port; never through a name
        return literal(host) == ip and port not in _own_ports() and _in_a_listed_net(ip, port)
    if not any(ip.version == net.version and ip in net for net in PRIVATE_NETS):
        return False
    if not (_listed(host, port) or _in_a_listed_net(ip, port)):
        return False
    own = _own()
    return (ip, None) not in own and (ip, port) not in own


# the check


def _parse(url: str, allow_private: bool) -> tuple[str, str, int]:
    try:
        parts = urlsplit((url or "").strip())
        port = parts.port
        raw = parts.hostname or ""
        host = host_name(raw) if raw else ""
    except ValueError as exc:
        raise UnsafeURL("The URL is not valid") from exc
    scheme = (parts.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise UnsafeURL("The URL must start with http:// or https://")
    if not host:
        raise UnsafeURL("The URL has no host")
    if not allow_private and (host in BLOCKED_HOSTS or host.endswith(".localhost")):
        raise UnsafeURL(f"{host} is an internal address")
    return scheme, host, port or (443 if scheme == "https" else 80)


def _resolve(host: str, port: int) -> list[str]:
    if literal(host) is not None:
        return [host]
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError) as exc:
        raise Unresolved(f"{host} does not resolve") from exc
    ips = list(dict.fromkeys(str(info[4][0]).split("%")[0] for info in infos))
    ips.sort(key=lambda ip: ":" in ip)  # IPv4 first: the pinned request uses the first, and the VM may have no IPv6
    if not ips:
        raise Unresolved(f"{host} does not resolve")
    return ips


def _resolve_plain(host: str, port: int) -> list[str]:
    """The addresses of a host that is called over plain http with a key: every one must be private."""
    why = "plain http:// would send the key and the conversations unencrypted"
    try:
        ips = _resolve(host, port)
    except Unresolved as exc:
        raise Unresolved(f"{exc} from this server, so it cannot be told to be private, and {why}. Use https://, or a name or IP address this server can look up") from exc
    if any(not _blocked_ip(ipaddress.ip_address(ip)) for ip in ips):
        raise NotEncrypted(f"{host} is a public address, and {why}. Use https://; http:// is only for a private address this server may call (ALLOWED_PRIVATE_HOSTS)")
    return ips


def _open_check(url: str, scheme: str, host: str, port: int, plain_http: bool) -> Target:
    """Every private address allowed: nothing to refuse, so nothing to pin, except plain http to a model (`plain_http`),
    which must stay on the private address. With a proxy, one lookup keeps private addresses away from it."""
    if plain_http:
        ips = _resolve_plain(host, port)
        return Target(url=url.strip(), scheme=scheme, host=host, port=port, ips=[] if host == "localhost" else ips)
    proxy = outbound.proxy_for(scheme, host, port)
    if proxy:
        try:
            if any(_blocked_ip(ipaddress.ip_address(ip)) for ip in _resolve(host, port)):
                proxy = None
        except Unresolved:
            pass  # the proxy may know it
    return Target(url=url.strip(), scheme=scheme, host=host, port=port, ips=[], proxy=proxy, by_name=bool(proxy))


def check(url: str, *, allow_private: bool | None = None, https_unless_private: bool = False) -> Target:
    """The URL's resolved target when it is allowed; UnsafeURL (a ValueError) with a sentence otherwise. Blocks on DNS."""
    allow = settings.private_urls_allowed if allow_private is None else allow_private
    scheme, host, port = _parse(url, allow)
    plain_http = https_unless_private and scheme == "http"
    if allow:
        return _open_check(url, scheme, host, port, plain_http)
    listed = _listed(host, port)
    proxy = outbound.proxy_for(scheme, host, port)
    web = scheme == "https" and port == 443
    by_name = bool(proxy) and (listed or (web and host in PROVIDER_HOSTS))
    inside = host.endswith((".internal", ".local"))
    try:
        ips = _resolve_plain(host, port) if plain_http else _resolve(host, port)
    except Unresolved as exc:
        if plain_http:
            raise
        if by_name:
            return Target(url=url.strip(), scheme=scheme, host=host, port=port, ips=[], proxy=proxy, by_name=True)
        if proxy:
            raise Unresolved(f"{exc} from this server. If only the company proxy can look it up, add it to ALLOWED_PRIVATE_HOSTS") from exc
        raise
    private = False
    for text in ips:
        ip = ipaddress.ip_address(text)
        if _blocked_ip(ip):
            private = True
            if not _permitted(ip, host, port):
                raise UnsafeURL(f"{host} resolves to a private or reserved address ({text}); only public addresses are allowed, "
                                "and private ones the server's ALLOWED_PRIVATE_HOSTS lists")
        elif inside and not listed:
            raise UnsafeURL(f"{host} is an internal address")
    if private:
        proxy, by_name = None, False  # inside this network: straight to the address just checked
    elif proxy and not by_name:
        if not web:
            raise ProxyRefused(f"{host}: only https on port 443 may go through the company proxy. For anything else add the host to ALLOWED_PRIVATE_HOSTS")
        if ":" in ips[0]:  # httpx writes an IPv6 address into CONNECT without brackets, which proxies misread
            raise ProxyRefused(f"{host} has only an IPv6 address, which cannot be asked of the company proxy. Add the host to ALLOWED_PRIVATE_HOSTS")
    return Target(url=url.strip(), scheme=scheme, host=host, port=port, ips=ips, proxy=proxy, by_name=by_name)


async def check_async(url: str, *, allow_private: bool | None = None, https_unless_private: bool = False) -> Target:
    return await asyncio.to_thread(check, url, allow_private=allow_private, https_unless_private=https_unless_private)


# the call


def _pinned(target: Target) -> tuple[str, dict[str, str], dict[str, str]]:
    """The URL with its host replaced by the checked address, the Host header and the TLS name to keep. A target that
    goes to the proxy by name keeps it, in the one spelling that was checked."""
    parts = urlsplit(target.url)
    to = target.host if target.by_name else target.ips[0]
    default = 443 if target.scheme == "https" else 80

    def netloc(host: str) -> str:
        host = f"[{host}]" if ":" in host else host
        return host if target.port == default else f"{host}:{target.port}"

    url = urlunsplit((parts.scheme, netloc(to), parts.path, parts.query, ""))
    extensions = {"sni_hostname": target.host} if target.scheme == "https" else {}
    return url, {"host": netloc(target.host)}, extensions


async def request(method: str, url: str, *, headers: dict[str, str] | None = None, timeout: float = 15.0,
                  allow_private: bool | None = None, https_unless_private: bool = False, max_bytes: int | None = None, **kwargs: Any) -> httpx.Response:
    """One request to a user-chosen URL: checked, sent to the checked address, redirects not followed. A client of its
    own per call, so a pooled connection made for one name is never reused for another name on the same address.
    With `max_bytes`, a longer answer is TooLarge and is not read to its end, and a compressed one is refused unread: a
    few hundred bytes can unpack to gigabytes before anything could count them."""
    target = await check_async(url, allow_private=allow_private, https_unless_private=https_unless_private)
    if max_bytes is not None:
        headers = {**(headers or {}), "accept-encoding": "identity"}
    async with httpx.AsyncClient(transport=outbound.transport(target.proxy, reuse=False, pinned=True), trust_env=False, follow_redirects=False,
                                 timeout=httpx.Timeout(timeout, connect=min(timeout, 10.0))) as client:
        if target.ips or target.proxy:
            pinned, host, extensions = _pinned(target)
            req = client.build_request(method, pinned, headers={**(headers or {}), **host}, extensions=extensions, **kwargs)
        else:  # private addresses allowed (a laptop): sent as given
            req = client.build_request(method, target.url, headers=headers, **kwargs)
        if max_bytes is None:
            return await client.send(req, follow_redirects=False)
        response = await client.send(req, follow_redirects=False, stream=True)
        try:
            if response.headers.get("content-encoding", "identity").strip().lower() != "identity":
                raise httpx.DecodingError("a compressed answer that was not asked for", request=req)
            body = bytearray()
            async for chunk in response.aiter_raw():
                body += chunk
                if len(body) > max_bytes:
                    raise TooLarge(f"the answer is longer than {max_bytes} bytes")
        finally:
            await response.aclose()
        kept = [(k, v) for k, v in response.headers.multi_items() if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")]
        return httpx.Response(response.status_code, headers=kept, content=bytes(body), request=req)


class Guarded(httpx.AsyncBaseTransport):
    """Checks and pins every request of a client, so one that resolves on its own (a model SDK) cannot be led elsewhere.
    `allow_private` may be a function of the URL. Connections are not kept: see `request`."""

    def __init__(self, allow_private: bool | None | Callable[[str], bool] = None, lib: Any = httpx, https_unless_private: bool = False) -> None:
        self._allow, self._lib, self._https = allow_private, lib, https_unless_private
        self._routes = outbound.Routes(reuse=False, lib=lib, pinned=True)

    async def handle_async_request(self, request: Any) -> Any:
        url = str(request.url)
        target = await check_async(url, allow_private=self._allow(url) if callable(self._allow) else self._allow, https_unless_private=self._https)
        if target.ips or target.proxy:
            pinned, host, extensions = _pinned(target)
            headers = request.headers.copy()
            headers.update(host)
            request = self._lib.Request(request.method, pinned, headers=headers, stream=request.stream,
                                        extensions={**request.extensions, **extensions})
        return await self._routes.way(target.proxy).handle_async_request(request)

    async def aclose(self) -> None:
        await self._routes.aclose()


def client(*, allow_private: bool | None | Callable[[str], bool] = None, lib: Any = httpx, https_unless_private: bool = False, **kw: Any) -> Any:
    """An httpx client for an address someone typed: every request is checked and pinned, redirects are not followed."""
    return lib.AsyncClient(transport=Guarded(allow_private, lib, https_unless_private), trust_env=False, follow_redirects=False, **kw)
