# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Hosts, addresses and the ALLOWED_PRIVATE_HOSTS setting as plain values, with no DNS and no settings: what netguard.py
decides with, and what the settings are checked with at start. Imports nothing from the app, so config.py can use it."""
from __future__ import annotations

import ipaddress
import socket
import unicodedata
from functools import lru_cache
from typing import NamedTuple, Optional

Network = ipaddress.IPv4Network | ipaddress.IPv6Network
IP = ipaddress.IPv4Address | ipaddress.IPv6Address

# Our own services: the self-host compose names (selfhost/compose.yaml).
OWN_SERVICES = ("auth", "backend", "clickhouse", "postgres", "sandbox", "web")
# With those of the compose file and the metadata server's names: never a provider, wherever they resolve.
BLOCKED_HOSTS = {
    *OWN_SERVICES, "app", "cloudflared", "cloud-sql-proxy", "localhost", "metadata", "metadata.google.internal",
    "metadata.goog", "instance-data", "instance-data.ec2.internal",
}
CGNAT = ipaddress.ip_network("100.64.0.0/10")
NAT64 = ipaddress.ip_network("64:ff9b::/96")
# What ALLOWED_PRIVATE_HOSTS can open. Everything else that is not public (link-local, multicast, ...) stays closed.
PRIVATE_NETS = tuple(ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "fc00::/7"))
# Metadata servers outside link-local: AWS over IPv6 (instance, pod credentials), Alibaba, Azure's host agent (a public address).
METADATA_IPS = frozenset(ipaddress.ip_address(a) for a in ("169.254.169.254", "fd00:ec2::254", "fd00:ec2::23", "100.100.100.200", "168.63.129.16"))
# The ports our services listen on: closed on loopback, and on this machine's own addresses.
OWN_PORTS = frozenset({8765, 3001, 8780, 8123})


class BadSetting(ValueError):
    """A setting's value that stops the start. The text names the setting and the fix, and never repeats a password."""


def shown(entry: str, position: int, value: str) -> str:
    """A wrong entry as a message may show it: by its position when the setting holds an @, which may follow a password
    (and a comma inside one splits it over two entries)."""
    return f"entry {position}" if "@" in value else repr(entry[:80])


def split_port(entry: str) -> tuple[str, Optional[int]]:
    """`host:port`, `[v6]:port`, `v4/8:port`, `[v6/64]:port`, or any of them without the port. ValueError on a bad port."""
    if entry.startswith("["):
        host, bracket, rest = entry[1:].partition("]")
        if not bracket or (rest and not rest.startswith(":")):
            raise ValueError("unbalanced brackets")
        port = rest[1:] if rest else None
    elif entry.count(":") == 1:
        host, _, port = entry.partition(":")
    else:
        host, port = entry, None
    if port is None:
        return host, None
    if not (port.isascii() and port.isdigit() and 0 < int(port) < 65536):
        raise ValueError("bad port")
    return host, int(port)


def plain(ip: IP) -> IP:
    """The address behind an IPv6 spelling of an IPv4 one (mapped, NAT64), without a zone."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            return ip.ipv4_mapped
        if ip in NAT64:
            return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if ip.scope_id:
            return ipaddress.IPv6Address(int(ip))
    return ip


def not_public(ip: IP) -> bool:
    ip = plain(ip)
    if ip.version == 4 and ip in CGNAT:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.is_site_local:  # fec0::/10, retired but still routed inside some networks
        return True
    return (ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_multicast or ip.is_unspecified
            or ip.is_reserved or not ip.is_global or ip in METADATA_IPS)


def host_name(raw: str) -> str:
    """One spelling per host: lower case, no trailing dot, full-width and other look-alike characters folded as DNS folds
    them, and every way to write an IP (2130706433, 0x7f.1, 127.1) as the plain one. ValueError if it cannot be one."""
    host = raw.rstrip(".").lower()
    if not host.isascii():
        host = unicodedata.normalize("NFKC", host).encode("idna").decode("ascii").rstrip(".").lower()
    try:
        return str(plain(ipaddress.ip_address(host)))
    except ValueError:
        pass
    if any(c.isspace() or c in "/\\@?#%:[]" for c in host):
        raise ValueError("not a host name")
    last = host.rpartition(".")[2]
    if last.isdigit() or (last.startswith("0x") and all(c in "0123456789abcdef" for c in last[2:])):  # ends in a number: an IP or nothing
        try:
            return str(ipaddress.IPv4Address(socket.inet_aton(host)))
        except OSError:
            raise ValueError("not an address") from None
    return host


def literal(host: str) -> Optional[IP]:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


class Allowed(NamedTuple):
    """One entry: a name or a network, and the port it is limited to."""
    name: str
    net: Optional[Network]
    port: Optional[int]


def _entry(entry: str) -> Allowed:
    """ValueError with the reason when the entry is wrong or could never open anything."""
    if "://" in entry:
        raise ValueError("leave out http:// and the path")
    try:
        host, port = split_port(entry)
    except ValueError:
        raise ValueError("write it as host, host:port, or [IPv6]:port with a port from 1 to 65535") from None
    if "*" in host:
        raise ValueError("wildcards are not supported; list each name, or a CIDR range")
    if "/" in host:
        try:
            net = ipaddress.ip_network(host)
        except ValueError:
            raise ValueError("it is not a CIDR range such as 10.20.0.0/16 (the part after the prefix must be zero)") from None
    else:
        try:
            name = host_name(host)
        except ValueError:
            raise ValueError("it is not a host name or an IP address") from None
        ip = literal(name)
        if ip is None:
            if not name:
                raise ValueError("it has no host")
            if name in BLOCKED_HOSTS or name.endswith(".localhost"):
                raise ValueError("this name is never allowed (this machine, one of Eval Factory's own services, or a cloud metadata server)")
            return Allowed(name, None, port)
        net = ipaddress.ip_network(ip)
    single = net.num_addresses == 1
    first = net.network_address
    if single and first in METADATA_IPS or first.is_link_local:
        raise ValueError("cloud metadata servers and link-local addresses are never allowed")
    if first.is_loopback:
        if not single or port is None:
            raise ValueError("a loopback address is allowed only as one IP with its port, such as 127.0.0.1:11434")
        if port in OWN_PORTS:
            raise ValueError("that port belongs to one of Eval Factory's own services")
        return Allowed("", net, port)
    private = any(net.version == p.version and net.subnet_of(p) for p in PRIVATE_NETS)  # pyright: ignore[reportArgumentType]
    if not private and (not single or not_public(first)):
        raise ValueError("a range must lie inside 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16, 100.64.0.0/10 or fc00::/7")
    return Allowed("", net, port)


@lru_cache(maxsize=16)
def allowed_hosts(value: str) -> tuple[Allowed, ...]:
    out = []
    for position, entry in enumerate((e.strip() for e in value.split(",")), 1):
        if entry:
            try:
                out.append(_entry(entry))
            except ValueError as exc:
                raise BadSetting(f"ALLOWED_PRIVATE_HOSTS: {shown(entry, position, value)} cannot be used: {exc}") from None
    return tuple(out)
