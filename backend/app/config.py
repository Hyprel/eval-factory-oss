# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import ipaddress
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import SplitResult, urlsplit

from pydantic import Field, PrivateAttr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from . import outbound, startup
from .database_url import Database, SettingProblem, read_database
from .secret_files import from_file

ROOT = Path(__file__).resolve().parents[2]
LOCAL_DATABASE = "postgresql://voicebench:voicebench@127.0.0.1:5432/voicebench"
PROVIDER_BASE_NAMES = ("vapi", "elevenlabs", "bolna")


def url_origin(parts: SplitResult) -> tuple[str, str, int]:
    """(scheme, host, port) of a split URL, the host lower-cased and a missing port filled in (80/443)."""
    scheme = parts.scheme.lower()
    try:
        port = parts.port
    except ValueError:  # a port that is not a number: an origin nothing matches
        port = -1
    return scheme, (parts.hostname or "").lower(), port if port is not None else (443 if scheme == "https" else 80)


def provider_base_problem(value: str) -> str:
    """Why a *_API_BASE value is refused, or "" if it is usable. Only http(s) with a host; plain http only to an
    address that cannot be a real provider's (a private or loopback IP, localhost, or a single-label name such as a
    compose service), so a typo like http://api.vapi.ai never sends real keys in cleartext."""
    parts = urlsplit(value)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.hostname:
        return "it is not an http:// or https:// address"
    if parts.query or parts.fragment or parts.username or parts.password:
        return "it must not carry a query, fragment or user name"
    if url_origin(parts)[2] < 0:
        return "its port is not a number"
    if scheme == "http":
        host = parts.hostname.lower()
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            local = host == "localhost" or "." not in host
        else:
            local = ip.is_private or ip.is_loopback
        if not local:
            return "plain http is only allowed to a private or loopback address, localhost or a single-label host"
    return ""


def http_host(url: str) -> str:
    """The host of a plain http:// address, lower-cased; "" for any other address."""
    if not url.startswith("http://"):
        return ""
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


LOOPBACK = ("localhost", "127.0.0.1", "::1")


def public_url_ok(url: str, allow_loopback_http: bool, allow_any_http: bool = False) -> bool:
    """An address a hardened server may serve and trust: https; with ENV=selfhost also plain http to this machine, for a
    trial on localhost (allow_loopback_http), or to any host with ALLOW_INSECURE_HTTP=true (allow_any_http). Same rule as
    auth/server.js publicUrlOk."""
    if url.startswith("https://"):
        return True
    host = http_host(url)
    return bool(host) and (allow_any_http or (allow_loopback_http and host in LOOPBACK))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    app_name: str = "Eval Factory"
    # "production" on Hyprel's deployed server: secrets, CORS_ORIGINS and an https APP_URL must come
    # from the environment, nothing is generated on disk, and Cloudflare Access must be in front.
    # "selfhost": hardened the same way, but with no Cloudflare Access (the app's own sign-in is the gate), user-written
    # metric code only in the sandbox service, neutral defaults, and VAULT_KEY generated into data/vault.key on first
    # start when unset. Anything else is a developer machine.
    env: str = ""
    # IANA time zone a new project's days run in. Empty: UTC with ENV=selfhost, Asia/Kolkata otherwise.
    default_timezone: str = ""
    app_url: str = ""  # public address of the app; checked in production (the auth server reads the same variable)
    # ENV=selfhost only: APP_URL and CORS_ORIGINS may be plain http on any host, for a private network without TLS. What
    # people send, passwords included, then crosses that network readable. The auth server reads the same variable.
    allow_insecure_http: bool = False

    @field_validator("allow_insecure_http", mode="before")
    @classmethod
    def _yes_words(cls, value: object) -> bool:
        """The words auth/config.js takes for yes; anything else, blank included, is no: the two services must agree."""
        return str(value).strip().lower() in ("1", "true", "yes", "on")

    # Header that carries the real client address, set by the proxy in front (Cloudflare: cf-connecting-ip). The
    # /api/auth proxy passes it to the auth server for per-user rate limits. Empty: cf-connecting-ip in production,
    # the socket peer elsewhere (a header any caller can set must not be trusted on a laptop).
    client_ip_header: str = ""
    # Cloudflare Access in front of the app: every request must carry a valid Access JWT
    # (Cf-Access-Jwt-Assertion header, or the CF_Authorization cookie) issued by this team for this application.
    # Required and enforced with ENV=production; elsewhere enforced only when both are set (backend/app/cf_access.py).
    # Only requests from loopback (the container's own healthcheck) are let through without one.
    cf_access_team_domain: str = ""  # <team>.cloudflareaccess.com
    cf_access_aud: str = ""  # the Access application's AUD tag
    # Provider base URLs and alert webhooks may point at loopback or private addresses (a local proxy on a laptop).
    # Unset: allowed except in production (backend/app/netguard.py).
    allow_private_provider_urls: bool | None = None
    # The network this server sits in (docs/network.md; checked and applied at start by outbound.apply).
    # Private hosts netguard may reach all the same: names, IPs, CIDR ranges, each with an optional :port, comma-separated.
    allowed_private_hosts: str = ""
    # The company proxy for calls to the outside; never used between our own services.
    http_proxy: str = Field(default="", repr=False)  # may hold a password, like the next one
    https_proxy: str = Field(default="", repr=False)
    no_proxy: str = ""
    extra_ca_file: str = ""  # PEM: certificate authorities trusted beside the public ones (not for the database)
    data_dir: Path = ROOT / "data"
    connectors_path: Path = Path("/app/connectors")  # pull connector files (docs/backend/hyprel_ingest.md)
    # Postgres only (docs/backend/app/db.md, "Where it is"). DATABASE_URL, or a file that holds it; neither: the default,
    # which compose sets to the bundled Postgres and which is otherwise the one scripts/postgres.sh starts.
    # ClickHouse holds what was said and scored (app/analytics_store.py): http(s)://user:password@host:8123/database
    clickhouse_url: str = Field(default="", repr=False)
    clickhouse_url_file: str = ""
    clickhouse_timeout_s: float = 10
    database_url: str = Field(default="", repr=False)
    database_url_file: str = ""
    default_database_url: str = ""
    default_database_password: str = Field(default="", repr=False)  # as it is, not percent-encoded
    restore_unfinished: str = ""  # the project a restore is filling, and the number of its run; set by selfhost/scripts/restore.py (compose.yaml)
    database_url_setting: str = ""  # what whoever runs it calls DATABASE_URL, for messages (compose.yaml)
    database_ca_file: str = ""  # PEM: the authority that signed the database's certificate (database_url.py)
    vault_key: str = Field(default="", repr=False)
    vault_key_file: str = ""
    _file_problems: list[str] = PrivateAttr(default_factory=list)
    # Better Auth server (auth/server.js): accounts, sessions, projects as organizations, roles, two-factor
    auth_url: str = "http://127.0.0.1:3001"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    # OpenTelemetry intake: wait this long after the last batch for a conversation before scoring it
    otel_score_delay_s: float = 5.0
    # Run metric code that users write (custom_code metrics, code triggers). Unset: on. false: only the library's own
    # code runs. With ENV=production or selfhost and no SANDBOX_URL no metric code runs at all (eval/code_policy.py).
    allow_custom_code: bool | None = None
    # The metric-code sandbox service (sandbox/server.py, the `sandbox` compose service): http://sandbox:8780 on the
    # VM. Empty: metric code runs in a local subprocess (eval/sandbox.py), on a developer machine only. SANDBOX_TOKEN
    # is sent as X-Sandbox-Token.
    sandbox_url: str = ""
    sandbox_token: str = ""
    # A file holding the sandbox token (a compose secret), read when SANDBOX_TOKEN is unset; the sandbox reads the same.
    sandbox_token_file: str = ""
    # Trust the client address the reverse proxy in front sets (X-Real-IP, else the last X-Forwarded-For entry), from
    # a private or loopback peer only, for the auth server's per-user rate limits. Unset: on with ENV=selfhost (nginx
    # in front), off elsewhere (production trusts only Cloudflare's header, on a request with a
    # valid Access JWT).
    trust_proxy_headers: bool | None = None
    # after a root cause is found: draft its fix, replay it and send it to UAT without a click. The default for a project
    # that has not chosen; each project can switch it on or off (PATCH /loop/settings)
    loop_auto: bool = True
    # Watching the platform itself: traces go to Langfuse when both keys are set.
    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_content: bool = False  # send model inputs and outputs (they hold transcripts); off: names, timings, tokens
    observability_slow_ms: int = 1000  # a read (GET) slower than this is kept as a trace
    log_retention_days: int = 30  # system log rows and replay traces older than this are deleted daily
    # Call recordings. gs://name or a bare name: Google Cloud Storage, through
    # Application Default Credentials. s3://name: S3 or a compatible store, with the S3_* settings below. Empty keeps
    # them in data/recordings/ on this machine. Checked at startup by recording_store.check_startup().
    recordings_bucket: str = ""
    s3_endpoint_url: str = ""  # a compatible store's address (MinIO); empty: AWS
    s3_region: str = ""  # empty: AWS_REGION or AWS_DEFAULT_REGION, else us-east-1
    s3_path_style: str = ""  # true: https://host/bucket/key, false: https://bucket.host/key; empty: true with s3_endpoint_url
    # Both or neither, each as itself or in a file (NAME_FILE). Neither: the standard AWS chain (instance or pod role).
    s3_access_key_id: str = ""
    s3_access_key_id_file: str = ""
    s3_secret_access_key: str = ""
    s3_secret_access_key_file: str = ""
    # Only named in the startup hint when the credentials are missing: the service account a developer impersonates
    # (gcloud auth application-default login --impersonate-service-account=...). None: no account is suggested.
    gcs_service_account: str | None = None
    recordings_prefix: str = "recordings"
    # With a bucket: this machine's read-through copy of the recordings it wrote or played (safe to delete anytime).
    # Empty dir means data/recordings-cache/; 0 MB turns the cache off (every read goes to the bucket).
    recordings_cache_dir: str = ""
    recordings_cache_max_mb: int = 2048
    # The provider payloads saved before parsing (docs/backend/app/raw_payloads.md): in the same bucket under this prefix,
    # or in data/raw/ without one; rows and objects older than this many days are deleted daily.
    raw_payloads_prefix: str = "raw"
    raw_payload_days: int = 30

    @field_validator("raw_payloads_prefix", mode="before")
    @classmethod
    def _raw_prefix(cls, value: Any) -> str:
        return str(value).strip() or "raw"

    @field_validator("recordings_prefix", mode="before")
    @classmethod
    def _blank_prefix(cls, value: object) -> str:
        """Blank is unset, as for every setting; "/" keeps recordings at the top of the bucket."""
        return str(value).strip() or "recordings"

    @field_validator("recordings_cache_max_mb", mode="before")
    @classmethod
    def _whole_mb(cls, value: object) -> int:
        text = str(value).strip()
        if text and not text.isdecimal():
            raise SystemExit("voice-bench: refusing to start: RECORDINGS_CACHE_MAX_MB must be a whole number of megabytes (0 turns the cache off)")
        return int(text) if text else 2048

    # PII masking at intake (backend/app/intake_mask.py). Off only for tests; production refuses to start without it.
    pii_masking: bool = True
    allow_audio_judging: bool = True  # false: a call's recording is never sent to an audio model
    piimask_config: str = ""  # a piimask YAML naming the detectors; empty: rules only
    piimask_tag_key: str = ""  # secret that makes a value get the same tag everywhere; required while masking is on
    piimask_tag_key_file: str = ""
    # Provider keys: imported into the vault at startup when present.
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    openrouter_api_key: str = ""
    groq_api_key: str = ""
    # Any OpenAI-compatible endpoint (base URL and model are required, and go on the credential)
    custom_openai_api_key: str = ""
    custom_openai_base_url: str = ""
    custom_openai_model: str = ""
    # Google Vertex AI: the service-account key file's JSON. project_id empty: the one in the key.
    vertex_ai_service_account_json: str = ""
    vertex_ai_project_id: str = ""
    vertex_ai_location: str = "global"
    vertex_ai_model: str = "google/gemini-3.8-flash"
    # provider[/model], e.g. custom_openai/syn:small:vision: the judge for a project that has not chosen one
    judge_llm: str = ""
    elevenlabs_api_key: str = ""
    # Speech for voice test suites
    cartesia_api_key: str = ""
    deepgram_api_key: str = ""
    vapi_api_key: str = ""
    vapi_assistant_id: str = ""
    elevenlabs_agent_id: str = ""
    # Voice-platform API base addresses (full URL, no trailing slash), e.g. http://provider-stub:9100/elevenlabs, so an
    # end-to-end test stack can aim the integrations at a local stub. Empty: the real API. Ignored with ENV=production
    # (a warning is logged at startup when one is set there); see provider_base().
    vapi_api_base: str = ""
    elevenlabs_api_base: str = ""
    bolna_api_base: str = ""
    # GitHub's API address, to aim repository reads at a test stub. Ignored with ENV=production or selfhost, where the
    # real API is always called.
    github_api_base: str = "https://api.github.com"
    # The directory whose sub-directories may be read as an agent's code. Empty: reading local code is off.
    rca_local_repos_dir: str = ""

    @property
    def production(self) -> bool:
        return self.env.strip().lower() == "production"

    def model_post_init(self, _context: Any) -> None:
        self.database_url, no_url = from_file(self.database_url_name, self.database_url, self.database_url_file)
        self.clickhouse_url, no_clickhouse = from_file("CLICKHOUSE_URL", self.clickhouse_url, self.clickhouse_url_file)
        self.vault_key, no_key = from_file("VAULT_KEY", self.vault_key, self.vault_key_file)
        self.piimask_tag_key, no_tag = from_file("PIIMASK_TAG_KEY", self.piimask_tag_key, self.piimask_tag_key_file)
        self._file_problems = [p for p in (no_url, no_clickhouse, no_key, no_tag) if p]
        if not self.sandbox_token.strip() and self.sandbox_token_file.strip():
            try:
                self.sandbox_token = Path(self.sandbox_token_file.strip()).expanduser().read_text().strip()
            except OSError:
                pass  # left empty: a sandbox URL without a token stops a hardened start (production_problems)

    @property
    def proxy_headers_trusted(self) -> bool:
        return self.trust_proxy_headers if self.trust_proxy_headers is not None else self.selfhost

    @property
    def selfhost(self) -> bool:
        return self.env.strip().lower() == "selfhost"

    @property
    def hardened(self) -> bool:
        """production or selfhost: nothing generated on disk, no developer overrides, own database."""
        return self.production or self.selfhost

    @property
    def any_http_ok(self) -> bool:
        return self.selfhost and self.allow_insecure_http

    @property
    def insecure_http(self) -> bool:
        """The app is opened over plain http from other machines (APP_URL), so what people send can be read on the way."""
        return http_host(self.app_url.strip()) not in ("", *LOOPBACK)

    @property
    def api_docs(self) -> bool:
        """FastAPI's /docs, /redoc and /openapi.json: on a developer machine only."""
        return not self.hardened

    @property
    def timezone_default(self) -> str:
        return self.default_timezone.strip() or ("UTC" if self.selfhost else "Asia/Kolkata")

    @property
    def cf_access_enforced(self) -> bool:
        return self.production or bool(self.cf_access_team_domain.strip() and self.cf_access_aud.strip())

    @property
    def private_urls_allowed(self) -> bool:
        if self.allow_private_provider_urls is not None:
            return self.allow_private_provider_urls
        return not self.hardened

    def _provider_override(self, provider: str) -> str:
        """The usable *_API_BASE override for a provider (no trailing slash), or "": none set, production, or refused
        by provider_base_problem()."""
        override = (getattr(self, f"{provider}_api_base", "") or "").strip().rstrip("/")
        if not override or self.hardened or provider_base_problem(override):
            return ""
        return override

    def provider_base(self, provider: str, default: str) -> str:
        """The API base address for a voice platform (vapi, elevenlabs, bolna): its *_API_BASE override outside
        production, else `default`. Read at call time, so a change to the settings takes effect at once."""
        return self._provider_override(provider) or default

    def is_provider_stub_url(self, url: str, provider: str | None = None) -> bool:
        """Whether `url` lies under a *_API_BASE override in effect (only `provider`'s, if given; none in production):
        the operator's own test stub, so a recording link there may be private and plain http
        (backend/app/recordings.py). The whole origin must match (scheme, host and port, default ports filled in) and
        the path must lie under the override's path; a path with dot segments never matches."""
        try:
            parts = urlsplit(url)
        except ValueError:
            return False
        if not parts.hostname:
            return False
        segments = parts.path.split("/")
        if any(seg.lower() in (".", "..", "%2e", "%2e%2e", ".%2e", "%2e.") for seg in segments):
            return False
        origin = url_origin(parts)
        for p in (provider,) if provider else PROVIDER_BASE_NAMES:
            if not (override := self._provider_override(p)):
                continue
            base = urlsplit(override)
            prefix = base.path.rstrip("/")
            if url_origin(base) == origin and (not prefix or parts.path == prefix or parts.path.startswith(prefix + "/")):
                return True
        return False

    def rejected_provider_bases(self) -> list[str]:
        """Startup warnings for *_API_BASE overrides refused outside production (see provider_base_problem())."""
        if self.hardened:
            return []
        out = []
        for p in PROVIDER_BASE_NAMES:
            value = (getattr(self, f"{p}_api_base", "") or "").strip().rstrip("/")
            if value and (problem := provider_base_problem(value)):
                out.append(f"{p.upper()}_API_BASE={value!r} is ignored: {problem}; the real provider API is used")
        return out

    def ignored_provider_bases(self) -> list[str]:
        """The *_API_BASE variables set while ENV=production or selfhost, where they are ignored."""
        if not self.hardened:
            return []
        return [f"{p.upper()}_API_BASE" for p in PROVIDER_BASE_NAMES if (getattr(self, f"{p}_api_base", "") or "").strip()]

    @property
    def ip_header(self) -> str:
        return (self.client_ip_header or ("cf-connecting-ip" if self.production else "")).strip().lower()

    def production_problems(self) -> list[str]:
        """What stops this server starting as production or selfhost: secrets and origins must be given, never
        defaulted. Production also needs Cloudflare Access; selfhost needs the metric-code sandbox instead."""
        if not self.hardened:
            return []
        loopback_ok = self.selfhost  # a self-host trial may run on http://localhost
        any_ok = self.any_http_ok
        how = "; for plain http on a private network set ALLOW_INSECURE_HTTP=true" if self.selfhost and not any_ok else ""
        problems = []
        if any(p.startswith("VAULT_KEY") for p in self._file_problems):
            pass  # said by database_and_file_problems
        elif not self.vault_key.strip():
            # selfhost generates data/vault.key on first start, like a developer machine (security.py)
            if self.production:
                problems.append("VAULT_KEY is not set (it must be the key that encrypted the stored credentials; data/vault.key is never generated in production)")
        else:
            from cryptography.fernet import Fernet

            try:
                Fernet(self.vault_key.strip().encode())
            except ValueError:
                problems.append(f"{self.vault_key_setting} is not a valid Fernet key (32 random bytes in URL-safe base64; it must be the key that encrypted the stored credentials)")
        if not public_url_ok(self.app_url, loopback_ok, any_ok):
            problems.append(f"APP_URL must be the public https:// address, not {self.app_url or 'unset'!r}{how}")
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        if "cors_origins" not in self.model_fields_set or not origins or any(not public_url_ok(o, loopback_ok, any_ok) for o in origins):
            problems.append(f"CORS_ORIGINS must list the public https:// origins explicitly (the localhost defaults are for development){how}")
        if self.selfhost:
            # user-written metric code runs only in the sandbox service here (eval/code_policy.py); without it the
            # operator must turn custom code off on purpose
            if not self.sandbox_url.strip() and self.allow_custom_code is not False:
                problems.append("SANDBOX_URL is not set (ENV=selfhost runs user-written metric code only in the sandbox "
                                "service: start it and set SANDBOX_URL and SANDBOX_TOKEN, or set ALLOW_CUSTOM_CODE=false "
                                "to start without it, with no code metric running, the library's included)")
        if self.selfhost and self.sandbox_url.strip() and not self.sandbox_token.strip():
            problems.append("SANDBOX_URL is set but SANDBOX_TOKEN is not (set it, or SANDBOX_TOKEN_FILE to a readable file holding the token the sandbox service has)")
        if not self.production:
            return problems
        if not self.cf_access_team_domain.strip():
            problems.append("CF_ACCESS_TEAM_DOMAIN is not set (the Cloudflare Access team domain, e.g. <team>.cloudflareaccess.com)")
        if not self.cf_access_aud.strip():
            problems.append("CF_ACCESS_AUD is not set (the Access application's AUD tag)")
        if self.sandbox_url.strip() and not self.sandbox_token.strip():
            problems.append("SANDBOX_URL is set but SANDBOX_TOKEN is not")
        if not self.pii_masking:
            problems.append("PII_MASKING is off (production stores no unmasked conversations)")
        if not self.piimask_tag_key.strip():
            problems.append("PIIMASK_TAG_KEY is not set (a long random secret for PII tags)")
        return problems

    @property
    def vault_key_setting(self) -> str:
        return "VAULT_KEY_FILE" if self.vault_key_file.strip() else "VAULT_KEY"

    @property
    def database_url_name(self) -> str:
        return self.database_url_setting.strip() or "DATABASE_URL"

    @property
    def database(self) -> Database:
        """Raises SettingProblem when the settings cannot be used; check_production has said so at start."""
        if self.database_url.strip():
            return read_database(self.database_url, self.database_ca_file, f"{self.database_url_name}_FILE" if self.database_url_file.strip() else self.database_url_name)
        if self.default_database_url.strip():  # the bundled database: only its password is anyone's choice
            return read_database(self.default_database_url, "", "POSTGRES_PASSWORD", self.default_database_password)
        return read_database(LOCAL_DATABASE)

    @property
    def db_url(self) -> str:
        return self.database.url.render_as_string(hide_password=False)

    def restore_problem(self) -> list[str]:
        """selfhost/scripts/restore.py was cut off or failed: the app must not run on a part of the data."""
        project = self.restore_unfinished.strip().partition("/")[0]  # PROJECT/RUN
        return [f"the restore into {project} did not finish, so its data is not complete. Run restore.py again in the same folder: it says how to remove what was made"] if project else []

    def database_and_file_problems(self) -> list[str]:
        """Wrong in any environment: a restore that did not finish, a secret given twice or in a file that cannot be read, a
        database URL that cannot be used."""
        problems = [*self.restore_problem(), *self._file_problems]
        if not any(p.startswith(self.database_url_name) for p in problems):
            try:
                _ = self.database
            except SettingProblem as exc:
                problems.append(str(exc))
        if self.database_ca_file.strip() and not self.database_url.strip() and not problems:
            problems.append(f"DATABASE_CA_FILE is set without {self.database_url_name}: it is for your own Postgres")
        if not any(p.startswith("CLICKHOUSE_URL") for p in problems) and urlsplit(self.clickhouse_url.strip()).scheme not in ("http", "https"):
            problems.append("CLICKHOUSE_URL is not set to an http(s) address (or CLICKHOUSE_URL_FILE): conversations are kept in ClickHouse")
        return problems

    @property
    def recordings_dir(self) -> Path:
        p = self.data_dir / "recordings"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def recordings_cache_path(self) -> Path:
        return Path(self.recordings_cache_dir).expanduser() if self.recordings_cache_dir else self.data_dir / "recordings-cache"


def refuse_to_start(s: Settings, why: str) -> NoReturn:
    raise SystemExit(f"voice-bench: refusing to start{f' with ENV={s.env.strip().lower()}' if s.env.strip() else ''}: {why}")


def load() -> tuple[Settings, list[str]]:
    """The settings, and a sentence for each value that is not of its kind (a word where a number belongs). Those are at
    their defaults in the settings returned."""
    problems: list[str] = []
    instead: dict[str, Any] = {}
    while True:
        try:
            return Settings(**instead), problems
        except ValidationError as exc:
            wrong = {str(e["loc"][0]): "true or false" if e["type"].startswith("bool") else "a number" for e in exc.errors(include_input=False)}
            problems += [f"{name.upper()} must be {kind}" for name, kind in wrong.items()]
        except SystemExit as exc:  # _whole_mb
            wrong = {"recordings_cache_max_mb": ""}
            problems.append(str(exc).removeprefix(startup.REFUSING))
        if not wrong.keys() - instead.keys():  # the defaults themselves are refused: nothing left to try
            raise RuntimeError("the settings cannot be loaded")
        instead |= {name: Settings.model_fields[name].default for name in wrong}


def check_production(s: Settings) -> None:
    """Stop with one line naming every wrong or missing setting, before anything is generated or connected. The hardening
    ones only with ENV=production or ENV=selfhost."""
    if problems := s.database_and_file_problems() + s.production_problems():
        refuse_to_start(s, "; ".join(problems))


settings, _unreadable = load()
if startup.report is None:
    if _unreadable:
        refuse_to_start(settings, "; ".join(_unreadable))
    check_production(settings)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    outbound.apply(settings)  # the proxy and the certificates, for every process that loads the settings
else:  # app/doctor.py: every problem at once, nothing written to DATA_DIR, and no exit
    startup.report += _unreadable + settings.database_and_file_problems() + settings.production_problems()
    startup.report += outbound.hand_over(settings, startup.scratch)
