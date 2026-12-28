# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""How calls leave this server: through the company proxy (HTTP_PROXY, HTTPS_PROXY, NO_PROXY), trusting the company's
certificate authorities as well as the public ones (EXTRA_CA_FILE). docs/network.md is the operator's page.

Two kinds of client, and nothing in the backend builds an httpx client of its own:

- `client()` for the outside world. It picks the proxy per request.
- `internal_client()` for our own services (sign-in, the metric sandbox). It has no proxy, whatever the settings or the
  environment say: those requests carry session cookies and tokens.

Addresses that people type in go through `netguard`, which builds on `transport()` here.

`apply()` runs once, when config.py has loaded the settings, so for every process that imports the app: the server,
`python -m app.migrate`, the scripts. It stops the start on a bad value, and writes the settings to the process
environment in the form other libraries read (requests for GCS and Langfuse, botocore for S3), so that a client this
module does not build behaves the same."""
from __future__ import annotations

import ipaddress
import os
import ssl
import tempfile
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Optional
from urllib.parse import urlsplit

import httpx
import httpx2

from .private_hosts import BadSetting, Network, allowed_hosts, shown, split_port

if TYPE_CHECKING:
    from .config import Settings

BUNDLE = "ca-bundle.pem"  # in DATA_DIR: the public authorities and EXTRA_CA_FILE's, rewritten at every start
# The variables that name a CA file for requests (GCS, Langfuse) and botocore (S3). Not SSL_CERT_FILE: OpenSSL itself
# reads that one, so libpq would too, and the database connection trusts DATABASE_CA_FILE only.
CA_VARIABLES = ("REQUESTS_CA_BUNDLE", "AWS_CA_BUNDLE")
_settings: Settings | None = None  # config.py hands them over (`apply`), so this module imports none of the app's state
_bundle = ""  # the combined file's path once `apply` has written it
# Never through a proxy, whatever NO_PROXY says: this machine, and where cloud libraries get their credentials.
NEVER_PROXIED = ("localhost", "127.0.0.0/8", "::1", "169.254.0.0/16", "metadata.google.internal", "fd00:ec2::254", "fd00:ec2::23")

# the proxy


@lru_cache(maxsize=16)
def proxy_url(name: str, value: str) -> str:
    """The proxy's address as httpx takes it, or "" when unset. `proxy:3128` without http:// is refused: the sign-in
    service reads the same variable, and Node cannot start with it."""
    value = value.strip()
    if not value:
        return ""
    try:
        parts = urlsplit(value)
        ok = parts.scheme.lower() in ("http", "https") and parts.hostname and parts.port != 0 and parts.path in ("", "/")
        ok = ok and not parts.query and not parts.fragment and not any(c.isspace() for c in value)
        httpx.URL(value)
    except (ValueError, httpx.InvalidURL):
        ok = False
    if not ok:
        raise BadSetting(f"{name} is not a proxy address: write it like http://proxy.example.com:3128 (http or https, "
                         "SOCKS is not supported; percent-encode special characters in a user name or password)")
    return value.rstrip("/")


class Bypass(NamedTuple):
    """One NO_PROXY entry: a name (and everything under it) or a network, and the port it is limited to."""
    name: str
    net: Optional[Network]
    port: Optional[int]


@lru_cache(maxsize=16)
def no_proxy(value: str) -> tuple[Bypass, ...]:
    out = []
    for position, entry in enumerate((e.strip().lower() for e in value.split(",")), 1):
        if not entry:
            continue
        try:
            host, port = split_port(entry)
            if "/" in host:
                out.append(Bypass("", ipaddress.ip_network(host, strict=False), port))
                continue
            try:
                out.append(Bypass("", ipaddress.ip_network(host), port))
                continue
            except ValueError:
                pass
            name = host if host == "*" else host.removeprefix("*").strip(".")
            if not name or any(c.isspace() or c in "@:" or (c == "*" and name != "*") for c in name):
                raise ValueError("not a host")
        except ValueError:
            raise BadSetting(f"NO_PROXY has an entry that is not a host name, an IP or a CIDR range: {shown(entry, position, value)} "
                             "(separate entries with commas, without http://)") from None
        out.append(Bypass(name, None, port))
    return tuple(out)


def _excepted(host: str, port: int, entries: tuple[Bypass, ...]) -> bool:
    try:
        ip = ipaddress.ip_address(host.split("%")[0])
    except ValueError:
        ip = None
    for entry in entries:
        if entry.port is not None and entry.port != port:
            continue
        if entry.net is not None:
            if ip is not None and ip in entry.net:
                return True
        elif entry.name == "*" or host == entry.name or (ip is None and host.endswith("." + entry.name)):
            return True
    return False


def proxy_for(scheme: str, host: str, port: int) -> Optional[str]:
    """The proxy a call to this address goes through, or None for a direct one. ws and wss follow http and https."""
    if _settings is None:  # nothing imports the app without its settings; without them no call may leave unnoticed
        raise RuntimeError("The settings are not loaded: import app.config first")
    settings = _settings
    secure = scheme.lower() in ("https", "wss")
    proxy = proxy_url("HTTPS_PROXY", settings.https_proxy) if secure else proxy_url("HTTP_PROXY", settings.http_proxy)
    if not proxy:
        return None
    host = host.rstrip(".").lower()
    direct = _excepted(host, port, no_proxy(",".join(NEVER_PROXIED))) or _excepted(host, port, no_proxy(settings.no_proxy))
    return None if direct else proxy


# certificates


@lru_cache(maxsize=4)
def _context(bundle: str, cert_file: str, cert_dir: str) -> ssl.SSLContext:
    if bundle:
        return ssl.create_default_context(cafile=bundle)
    return httpx.create_ssl_context()  # reads the two variables itself; without them, the public authorities (certifi)


def ssl_context() -> ssl.SSLContext:
    """What every client here verifies certificates with. Shared: building one reads a few hundred certificates."""
    return _context(_bundle, os.environ.get("SSL_CERT_FILE", ""), os.environ.get("SSL_CERT_DIR", ""))


def write_bundle(extra: str, data_dir: Path) -> Path:
    """The public authorities plus those in `extra`, as one PEM file. Only certificates are copied: a private key that
    was left in the file goes nowhere."""
    import certifi
    from cryptography import x509
    from cryptography.hazmat.primitives.serialization import Encoding

    try:
        found = x509.load_pem_x509_certificates(Path(extra).expanduser().read_bytes())
    except OSError as exc:
        raise BadSetting(f"EXTRA_CA_FILE cannot be read ({exc.strerror or type(exc).__name__}): name a PEM file this server can open") from None
    except ValueError:
        raise BadSetting("EXTRA_CA_FILE holds no certificate that can be read: it must be a PEM file, with -----BEGIN CERTIFICATE----- lines") from None
    text = Path(certifi.where()).read_text().rstrip() + "\n\n# EXTRA_CA_FILE\n" + "".join(c.public_bytes(Encoding.PEM).decode() for c in found)
    target = data_dir / BUNDLE
    try:
        fd, tmp = tempfile.mkstemp(dir=data_dir, prefix=BUNDLE)
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, target)  # another process reads the old file or the new one, never half of one
    except OSError as exc:
        raise BadSetting(f"EXTRA_CA_FILE: the combined certificate file cannot be written to DATA_DIR ({exc.strerror or type(exc).__name__})") from None
    return target.resolve()


# clients


# The OpenAI and Anthropic SDKs take clients of `httpx2`, a separate copy of httpx with the same API, and refuse httpx's.
# `lib` is which of the two a client is for.


class _Sent(httpx2.AsyncByteStream):
    def __init__(self, stream: Any) -> None:
        self._stream = stream

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for part in self._stream:
            yield part


class _Body(httpx.AsyncByteStream):
    def __init__(self, stream: Any) -> None:
        self._stream = stream

    async def __aiter__(self) -> AsyncIterator[bytes]:
        with _httpx_errors():
            async for part in self._stream:
                yield part

    async def aclose(self) -> None:
        await self._stream.aclose()


@contextmanager
def _httpx_errors() -> Iterator[None]:
    """httpx2's errors as httpx's of the same name, which is what callers catch."""
    try:
        yield
    except httpx2.HTTPError as exc:
        raise getattr(httpx, type(exc).__name__, httpx.TransportError)(str(exc)) from exc


class _ViaProxy(httpx.AsyncBaseTransport):
    """An httpx transport through a proxy that sends with httpx2: httpx itself ignores `sni_hostname` inside a tunnel and
    checks the certificate against the host in the URL, which for a pinned request is an IP."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        with _httpx_errors():
            got = await self._inner.handle_async_request(httpx2.Request(
                request.method, str(request.url), headers=request.headers.raw, stream=_Sent(request.stream), extensions=request.extensions))
        return httpx.Response(got.status_code, headers=got.headers.raw, stream=_Body(got.stream), extensions=got.extensions)

    async def aclose(self) -> None:
        await self._inner.aclose()


def transport(proxy: Optional[str] = None, *, reuse: bool = True, lib: Any = httpx, pinned: bool = False) -> Any:
    """Connections straight out, or through `proxy`; never by the environment's own variables. `reuse=False` closes
    each connection after its answer. `pinned`: requests name an IP, and the extension `sni_hostname` the TLS name."""
    if pinned and proxy and lib is httpx:
        return _ViaProxy(transport(proxy, reuse=reuse, lib=httpx2))
    limits = lib.Limits(max_connections=100, max_keepalive_connections=20 if reuse else 0)
    via = lib.Proxy(proxy, ssl_context=ssl_context() if proxy.lower().startswith("https:") else None) if proxy else None
    return lib.AsyncHTTPTransport(verify=ssl_context(), trust_env=False, proxy=via, limits=limits)


def url_port(url: Any) -> int:
    return url.port or (443 if url.scheme in ("https", "wss") else 80)


class Routes(httpx.AsyncBaseTransport):
    """One transport per way out, opened when first used."""

    def __init__(self, *, reuse: bool = True, lib: Any = httpx, pinned: bool = False) -> None:
        self._reuse, self._lib, self._pinned = reuse, lib, pinned
        self._open: dict[Optional[str], Any] = {}

    def way(self, proxy: Optional[str]) -> Any:
        if proxy not in self._open:
            self._open[proxy] = transport(proxy, reuse=self._reuse, lib=self._lib, pinned=self._pinned)
        return self._open[proxy]

    async def handle_async_request(self, request: Any) -> Any:
        url = request.url
        return await self.way(proxy_for(url.scheme, url.host, url_port(url))).handle_async_request(request)

    async def aclose(self) -> None:
        while self._open:
            await self._open.popitem()[1].aclose()


def client(*, lib: Any = httpx, reuse: bool = True, **kw: Any) -> Any:
    """A client for fixed outside addresses (a provider's own API). An address someone typed needs netguard instead."""
    return lib.AsyncClient(transport=Routes(lib=lib, reuse=reuse), trust_env=False, **kw)


def internal_client(**kw: Any) -> httpx.AsyncClient:
    """A client for our own services: never a proxy."""
    return httpx.AsyncClient(verify=ssl_context(), trust_env=False, **kw)


def websocket_options(url: str) -> dict[str, Any]:
    """What `websockets.connect` needs for the same proxy and certificates."""
    parts = httpx.URL(url)
    proxy = proxy_for(parts.scheme, parts.host, url_port(parts))
    options: dict[str, Any] = {"proxy": proxy}
    if parts.scheme == "wss":
        options["ssl"] = ssl_context()
    if proxy and proxy.lower().startswith("https:"):
        options["proxy_ssl"] = ssl_context()
    return options


# at start


def _own_hosts(s: Settings) -> list[str]:
    out = []
    for url in (s.auth_url, s.sandbox_url):
        try:
            host = urlsplit(url.strip()).hostname
        except ValueError:
            host = None
        if host:
            out.append(host)
    return out


def _export_proxy(s: Settings) -> None:
    proxies = {"http_proxy": proxy_url("HTTP_PROXY", s.http_proxy), "https_proxy": proxy_url("HTTPS_PROXY", s.https_proxy)}
    entries = no_proxy(s.no_proxy)
    if not any(proxies.values()):
        return
    # Other libraries know fewer forms than `_excepted`: "*" must stand alone, and httpx's own reading of an IPv6 range
    # is an error at every client it builds.
    if any(e.name == "*" and e.port is None for e in entries):
        skip = "*"
    else:
        given = [e.strip() for e in s.no_proxy.split(",") if e.strip() and not ("/" in e and e.count(":") > 1)]
        plain = ["localhost", "127.0.0.1", "::1", "169.254.169.254", "169.254.170.2", "169.254.170.23", "metadata.google.internal", "fd00:ec2::254", "fd00:ec2::23"]
        skip = ",".join(dict.fromkeys([*plain, *_own_hosts(s), *given]))
    for name, value in {**proxies, "no_proxy": skip}.items():
        for variable in (name, name.upper()):
            if value:
                os.environ[variable] = value
            else:
                os.environ.pop(variable, None)


def _use_authorities(s: Settings, folder: Path) -> None:
    global _bundle
    if s.extra_ca_file.strip():
        _bundle = str(write_bundle(s.extra_ca_file.strip(), folder))
        for variable in CA_VARIABLES:
            os.environ[variable] = _bundle


def hand_over(s: Settings, folder: Path) -> list[str]:
    """Check the network settings and hand them to the libraries that read the environment; the combined certificate file
    goes in `folder`. Answers a sentence for each bad value."""
    global _settings
    _settings = s
    problems = []
    for step in (lambda: allowed_hosts(s.allowed_private_hosts), lambda: proxy_url("HTTP_PROXY", s.http_proxy),
                 lambda: proxy_url("HTTPS_PROXY", s.https_proxy), lambda: no_proxy(s.no_proxy), lambda: _use_authorities(s, folder)):
        try:
            step()
        except BadSetting as exc:
            problems.append(str(exc))
    if not problems:
        _export_proxy(s)
    return problems


def apply(s: Settings) -> None:
    """`hand_over`, at start: one line and out on a bad value."""
    if problems := hand_over(s, s.data_dir):
        raise SystemExit(f"voice-bench: refusing to start: {'; '.join(problems)}")
