# Security

## Reporting a problem

Please report security problems privately, not in a public issue. On this repository's page, open the **Security** tab and choose **Report a vulnerability**. Only the maintainers see the report.

Say what you found, how to reproduce it, and what someone could do with it. Leave out real customer conversations, keys and passwords.

## Supported versions

Fixes go into the latest version. Upgrade as the [install guide](docs/self-hosting/install.md#upgrading) describes.

## Running it safely

- The port is bound to this machine only (`127.0.0.1`) unless you change `BIND_ADDRESS`. Before opening it to a network, sign up as the admin. On the internet, put a reverse proxy with TLS in front.
- Publish only the `web` service's port. The backend trusts the caller address nginx gives it, so a published backend port lets callers get around the sign-in limits.
- All metric code runs in the `sandbox` service: no network, a read-only file system, no secrets, no capability, and one process per rule under a seccomp filter. Without it no metric code runs. Keep that service running, and do not publish its port.
- Back up `vault.key` with the database, and keep it private: it decrypts the provider keys stored there.
- Personal data is masked before it is stored or sent to a model (Settings -> PII privacy). Keep `piimask.key` with your backups and private: with it, a guessed value can be matched to its tag.
- For a model server on a private address, list it in `ALLOWED_PRIVATE_HOSTS`. Leave `ALLOW_PRIVATE_PROVIDER_URLS` off: it opens every private address.
- Conversations are sent to the LLM provider you choose for scoring, and audio to ElevenLabs if you add its key.
