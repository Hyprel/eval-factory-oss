# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Can the app run on this database? Asked at start, before anything is created, and answered in one sentence that says
what to do. auth/database-check.js asks the same with the same words."""
from __future__ import annotations

import re

import psycopg

from .config import refuse_to_start, settings
from .database_url import Database

# The oldest release the Postgres project still maintains (14 ended in November 2026). Tested on 18.
MIN_VERSION = 15
CONNECT_SECONDS = 10

QUESTIONS = """SELECT current_setting('server_version_num')::int, current_setting('server_encoding'),
    current_setting('transaction_read_only') = 'on', current_schema() IS NOT NULL,
    coalesce(has_schema_privilege(current_schema(), 'CREATE'), false)"""


def _why(error: str) -> str:
    """The driver's own reason, on one line."""
    lowered = error.lower()
    if "connection refused" in lowered:
        return "connection refused"
    if "failed to resolve" in lowered or "could not translate host name" in lowered:
        return "the host name was not found"
    if "timeout" in lowered:
        return "no answer"
    return re.split(r"\bfailed: ", error)[-1].strip().split("\n")[0].removeprefix("FATAL:").strip()


def connect_problem(error: str, db: Database) -> str:
    """What a failed connection means. libpq gives no error code for one, only text."""
    if password := db.connect.get("password"):
        error = error.replace(password, "***")
    where = f"the database at {db.host}:{db.port}"
    if "password authentication failed" in error or re.search(r'role ".*" does not exist', error) or "no password supplied" in error:
        if db.setting == "POSTGRES_PASSWORD":
            return f"{where} refused the password in POSTGRES_PASSWORD: the bundled database keeps the password of its first start, so put that one back"
        return f"{where} refused the user name or password in {db.setting} (special characters must be percent-encoded, @ as %40)"
    if re.search(r'database ".*" does not exist', error):
        return f"{where} has no database named {db.name}: create it with encoding UTF8, or correct {db.setting}"
    if "does not support SSL" in error:
        return f"{where} does not offer TLS, which sslmode={db.sslmode} needs: turn it on there, or change sslmode in {db.setting}"
    if "no pg_hba.conf entry" in error:
        tls = "; it may accept TLS connections only: add ?sslmode=require" if "no encryption" in error else ""
        return f"{where} does not accept this user from this address (pg_hba.conf){tls}"
    if "does not match host name" in error:
        return f"{where} has a certificate made out to another name: use the name in the certificate in {db.setting}, or sslmode=verify-ca with DATABASE_CA_FILE"
    # libpq usually says "certificate verify failed". On some OpenSSL builds, or when the authority was renewed under the
    # same name, it only gives OpenSSL's words for a signature that does not fit ("data too large for modulus" is one);
    # with verify-ca / verify-full that is still the certificate.
    if "certificate verify failed" in error or (
        db.sslmode in ("verify-ca", "verify-full")
        and any(token in error.lower() for token in ("invalid padding", "bad signature", "signature failure", "bad record mac", "decryption failed", "decrypt error", "data too large for modulus"))
    ):
        return f"{where} has a certificate that is not signed by a trusted authority, or has expired: put the certificate of the authority that signed it in DATABASE_CA_FILE"
    return f"cannot connect to {where} ({_why(error)}): check the address in {db.setting}, and that this server may reach it"


def problem(db: Database) -> str:
    """Why the app cannot run on this database, or ""."""
    try:
        with psycopg.connect(**{"connect_timeout": CONNECT_SECONDS, **db.connect, "client_encoding": "utf8"}) as conn:
            row = conn.execute(QUESTIONS).fetchone()
    except psycopg.Error as exc:
        return connect_problem(str(exc), db)
    assert row is not None
    version, encoding, read_only, schema, may_create = row
    if version < MIN_VERSION * 10000:
        return f"the database runs Postgres {version // 10000}: version {MIN_VERSION} or newer is needed"
    if encoding != "UTF8":
        return f"the database {db.name} is encoded as {encoding}, not UTF8: create one with CREATE DATABASE ... ENCODING 'UTF8' TEMPLATE template0 and use it in {db.setting}"
    if read_only:
        return f"the database {db.name} is read-only (a replica?): use the primary server in {db.setting}"
    if not schema:
        return f"the user in {db.setting} has no schema to work in: none on its search_path exists or is open to it"
    if not may_create:
        return f"the user in {db.setting} may not create tables: run GRANT CREATE, USAGE ON SCHEMA <schema> TO <user>, or make it the owner of the database {db.name}"
    return ""


def check_startup() -> None:
    if why := problem(settings.database):
        refuse_to_start(settings, why)
