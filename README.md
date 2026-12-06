# Domarbiter

A locally hosted, API-driven pipeline that assesses domain risk by correlating registration data, reputation feeds, and machine learning to produce a scored verdict - without sending data to external services.

## Features

- **RDAP/WHOIS** — domain registration and age analysis via [Verisign RDAP](https://rdap.verisign.com/com/v1/domain/)
- **Google Safe Browsing** — reputation and blocklist checks
- **Lexical ML Classifier** — [DomURLs_BERT](https://huggingface.co/amahdaouy/DomURLs_BERT)-based domain name analysis
- **Local LLM Scoring** — synthesizes all signals into a 0–100 risk score via a locally hosted Ollama model
- **Tranco Pre-filter** — skips LLM inference for known legitimate domains using the [Tranco Top-1M list](https://tranco-list.eu/top-1m.csv.zip)
- **REST API** — exposes the pipeline for integration with SOC tools, SIEM platforms, and network defense systems
- **Privacy-first** — all AI and model inference runs locally; only the queried domain is sent to reputation and registration lookups.
- **Async pipeline** — multiple domain requests processed concurrently

## Requirements

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows/macOS) or Docker Engine (Linux)

## Quick Start

Clone the repository and copy the config template:

```bash
git clone https://github.com/EthanLemin/Domain-Validity-Project.git
cd Domain-Validity-Project
cp config.ini.template config.ini
```

Fill in your API keys in `config.ini`:

```ini
[api]
google_api         = YOUR_GOOGLE_SAFE_BROWSING_KEY
huggingface_api    = YOUR_HUGGINGFACE_TOKEN

[ollama]
model    = llama3.1:8b
base_url = http://ollama:11434
```

Then start the stack:

**Linux/macOS:**
```bash
make up
```

**Windows (PowerShell):**
```powershell
.\docker-start.ps1
```

The API will be available at `http://localhost:8000` once all containers are healthy. On first run, the selected Ollama model will be pulled automatically — this may take a few minutes depending on your connection.

## Running with Docker

**Linux/macOS:**
```bash
make up       # Start everything
make down     # Stop everything
make logs     # Tail logs
```

**Windows (PowerShell):**
```powershell
.\docker-start.ps1     # Start everything
docker compose down    # Stop everything
docker compose logs -f # Tail logs
```

## API Usage

**Analyze a domain:**
```http
POST /analyze
Content-Type: application/json

{
  "domain": "example.com"
}
```

**Response:**
```json
{
  "domain": "example.com",
  "score": 23,
  "label": "Low",
  "explanation": "Domain has established registration history..."
}
```

Risk labels map to the following score ranges:

| Label    | Score Range |
|----------|-------------|
| Low      | 0 – 24      |
| Medium   | 25 – 49     |
| High     | 50 – 74     |
| Critical | 75 – 100    |

## Configuration

All configuration lives in `config.ini`. Key settings:

| Section    | Key              | Description                                        |
|------------|------------------|----------------------------------------------------|
| `ollama`   | `model`          | Ollama model to use (e.g. `llama3.1:8b`)           |
| `ollama`   | `base_url`       | Ollama endpoint                                    |
| `api`      | `google_api`     | Google Safe Browsing API key                       |
| `api`      | `huggingface_api`| HuggingFace token for the BERT encoder             |
| `caching`  | `ttl_rdap`       | RDAP cache TTL in seconds (default: 7 days)        |
| `caching`  | `ttl_dns`        | DNS cache TTL in seconds (default: 1 hour)         |
| `caching`  | `ttl_reputation` | Reputation cache TTL in seconds (default: 24 hours)|
| `caching`  | `ttl_lexical`    | Lexical cache TTL in seconds (default: 30 days)    |

## Data Sources

### APIs & Services

| Service | Purpose | Endpoint |
|---------|---------|----------|
| [Verisign RDAP](https://rdap.verisign.com/com/v1/domain/) | Domain registration & age data | `https://rdap.verisign.com/com/v1/domain/` |
| [Google Safe Browsing](https://developers.google.com/safe-browsing) | Reputation & blocklist checks | Google API |
| [Google DNS](https://dns.google/resolve) | DNS resolution | `https://dns.google/resolve` |
| [Cloudflare DNS](https://cloudflare-dns.com/dns-query) | DNS resolution (fallback) | `https://cloudflare-dns.com/dns-query` |
| [Quad9 DNS](https://dns.quad9.net/dns-query) | DNS resolution (fallback) | `https://dns.quad9.net/dns-query` |
| [Tranco Top-1M](https://tranco-list.eu/top-1m.csv.zip) | Legitimate domain pre-filter | `https://tranco-list.eu/top-1m.csv.zip` |

### Models & Datasets

| Source | Purpose |
|--------|---------|
| [DomURLs_BERT](https://huggingface.co/amahdaouy/DomURLs_BERT) | BERT encoder for lexical domain classification |
| [UNB CIC-Bell-DNS 2021](https://www.unb.ca/cic/datasets/dns-2021.html) | Labeled dataset used to train the lexical classifier |

## License

MIT
