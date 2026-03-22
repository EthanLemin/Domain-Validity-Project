# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| latest  | ✅        |

## Reporting a Vulnerability

If you discover a security vulnerability, please do **not** open a public GitHub issue.

Instead, contact me directly at:
- **Email**: ethanlemin@gmail.com

Please include:
- A description of the vulnerability
- Steps to reproduce
- Potential impact
- Any suggested fixes (optional)

I will respond within **72 hours** and aim to release a fix within **7 days** depending on severity.

## Security Features

- API keys and secrets are stored in `config.ini` which is excluded from version control via `.gitignore`
- All external input is validated and sanitized before use
- Domain inputs are validated against RFC 1035 before processing
- External data is sanitized for prompt injection before being sent to the LLM
- HTTP requests enforce timeouts to prevent hanging connections
- Rate limiting is applied to all outbound HTTP requests

## Known Limitations

- This project runs a local LLM via Ollama — ensure your Ollama instance is not publicly exposed
- DNS, RDAP, and reputation data is fetched from third-party services — treat their responses as untrusted input
- The LLM scoring is advisory only and should not be used as the sole basis for security decisions

## Dependencies

Dependencies are listed in `requirements.txt`. It is recommended to:
- Regularly run `pip audit` to check for known vulnerabilities
- Pin dependency versions in production environments

## Disclaimer

This tool is intended for legitimate threat intelligence and domain analysis purposes only.
