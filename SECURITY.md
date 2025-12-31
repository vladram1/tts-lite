# Security Policy
This project is not intended for multi-tenant or internet-facing deployments without additional hardening.

## Supported Versions
Only the latest release is supported.

## Reporting a Vulnerability
If you discover a security issue, please open a private report where possible.
If private reporting is not available, open an issue with minimal details and
request a secure contact method.

## Hardening Guidance (Recommended)
- Run behind a TLS reverse proxy.
- Bind app port to localhost (127.0.0.1) and proxy inbound traffic.
- Require API key authentication (X-API-Key).
- Restrict access by IP (allowlist your workstation).
- Enable rate limiting at the proxy.
