# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What DATABASE_URL and DATABASE_CA_FILE mean. The sign-in service reads the same two settings with another driver
(auth/database-url.js), and node-postgres and libpq disagree on `sslmode`, so neither driver is left to interpret them:
both services apply the rules here. tests/fixtures/database_settings.json holds the cases both are tested with.

sslmode      | encrypted                 | server's certificate
disable      | no                        | -
prefer       | when the server offers it | not checked (the default without a CA file)
require      | yes                       | not checked; with a CA file, as verify-ca
verify-ca    | yes                       | signed by the CA file (needed)
verify-full  | yes                       | the same, and made out to the host name. Without a CA file: the public CAs
                                           (the default with a CA file)
"""
from __future__ import annotations

import re
import ssl
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qsl, unquote

import certifi
from sqlalchemy.engine import URL

from .secret_files import at, unusable

SSL_MODES = ("disable", "prefer", "require", "verify-ca", "verify-full")
# What both drivers understand; anything else would work in one service and be ignored or refused in the other.
OPTIONS = ("host", "application_name", "connect_timeout", "options", "channel_binding")
SHAPE = re.compile(
    r"postgres(?:ql)?(?:\+\w+)?://(?:(?P<user>[^@/?#\s:]*)(?::(?P<password>[^@/?#\s]*))?@)?"
    r"(?P<host>\[[0-9A-Fa-f:.]+\]|[^@/?#\s:%\[\]]*)(?::(?P<port>\d{1,5}))?(?:/(?P<name>[^/?#\s]*))?(?:\?(?P<query>[^#\s]*))?", re.I)
UNREADABLE = ("cannot be read: write it as postgresql://USER:PASSWORD@HOST:5432/DATABASE, with special characters in the "
              "password percent-encoded (@ is %40, / is %2F, % is %25)")


class SettingProblem(Exception):
    """One sentence for the person who set it: names the setting and the fix, never the value."""


@dataclass(frozen=True)
class Database:
    """Where the database is and how to connect. `connect` holds the password: never print it."""

    host: str
    port: int
    name: str
    sslmode: str
    setting: str  # the setting it came from, for messages
    connect: dict[str, Any] = field(repr=False)

    @property
    def tls(self) -> dict[str, Any]:
        return {k: v for k, v in self.connect.items() if k.startswith("ssl")}

    @property
    def url(self) -> URL:
        """For SQLAlchemy; the TLS settings go beside it (`tls`)."""
        extra = {k: str(self.connect[k]) for k in OPTIONS if k != "host" and k in self.connect}
        return URL.create("postgresql+psycopg", self.connect.get("user"), self.connect.get("password"), self.host, self.port, self.name or None, extra)


def _decoded(text: str | None) -> str | None:
    if text is None:
        return None
    if re.search(r"%(?![0-9A-Fa-f]{2})", text):
        raise ValueError
    return unquote(text, errors="strict")


def _tls(mode: str, ca_file: str, setting: str) -> dict[str, str]:
    if mode and mode not in SSL_MODES:
        raise SettingProblem(f"sslmode in {setting} must be one of {', '.join(SSL_MODES)}")
    mode = mode or ("verify-full" if ca_file else "prefer")
    if not ca_file:
        if mode == "verify-ca":
            raise SettingProblem(f"sslmode=verify-ca in {setting} needs DATABASE_CA_FILE, the certificate of the authority that signed the database's")
        # a file, not libpq's "system": the certificates are then the same wherever this runs
        return {"sslmode": mode, "sslrootcert": certifi.where()} if mode == "verify-full" else {"sslmode": mode}
    if mode in ("disable", "prefer"):
        raise SettingProblem(f"DATABASE_CA_FILE is set, but sslmode={mode} in {setting} checks no certificate: use sslmode=verify-full, or unset DATABASE_CA_FILE")
    path = at(ca_file)
    try:
        if "-----BEGIN CERTIFICATE-----" not in path.read_text(encoding="utf-8"):
            raise ValueError
        ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).load_verify_locations(cafile=str(path))
    except ssl.SSLError:
        raise SettingProblem(unusable("DATABASE_CA_FILE", ca_file, "{} holds no valid PEM certificate")) from None
    except OSError as exc:
        raise SettingProblem(unusable("DATABASE_CA_FILE", ca_file, f"cannot read {{}} ({(exc.strerror or 'error').lower()})")) from None
    except ValueError:
        raise SettingProblem(unusable("DATABASE_CA_FILE", ca_file, "{} holds no valid PEM certificate")) from None
    return {"sslmode": "verify-ca" if mode == "require" else mode, "sslrootcert": str(path)}


def read_database(url: str, ca_file: str = "", setting: str = "DATABASE_URL", own_password: str = "") -> Database:
    """Raises SettingProblem when the settings cannot be used. `own_password` is given beside the URL, as it is."""
    url = url.strip()
    if not re.match(r"postgres(ql)?(\+\w+)?://", url, re.I):
        raise SettingProblem(f"{setting} must be a Postgres URL (postgresql://USER:PASSWORD@HOST:5432/DATABASE)")
    found = SHAPE.fullmatch(url)
    try:
        if not found:
            raise ValueError
        user, password, name = (_decoded(found[part]) for part in ("user", "password", "name"))
        options = dict(parse_qsl(found["query"] or "", keep_blank_values=True))
        port = int(found["port"] or 5432)
        timeout = int(options.get("connect_timeout") or 0)
        if not 0 < port < 65536 or timeout < 0:
            raise ValueError
    except ValueError:
        raise SettingProblem(f"{setting} {UNREADABLE}") from None
    password = own_password or password
    mode = options.pop("sslmode", "").strip()
    url_ca = options.pop("sslrootcert", "").strip()
    if unknown := sorted(set(options) - set(OPTIONS)):
        raise SettingProblem(f"{setting} has an option that is not supported: {', '.join(unknown)} (supported: sslmode, sslrootcert, {', '.join(OPTIONS)})")
    host = options.pop("host", "") or (found["host"] or "").strip("[]")
    if not host:
        raise SettingProblem(f"{setting} names no host: write it as postgresql://USER:PASSWORD@HOST:5432/DATABASE")
    if url_ca and ca_file.strip():
        raise SettingProblem(f"DATABASE_CA_FILE and sslrootcert in {setting} are both set: keep one of them")
    tls = _tls(mode, ca_file.strip() or url_ca, setting)
    connect: dict[str, Any] = {k: v for k, v in options.items() if v}
    if timeout:
        connect["connect_timeout"] = timeout
    connect |= {"host": host, "port": port} | tls
    connect |= {k: v for k, v in (("user", user), ("password", password), ("dbname", name)) if v}
    return Database(host=host, port=port, name=name or user or "", sslmode=tls["sslmode"], setting=setting, connect=connect)
