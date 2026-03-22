from core.logger import Logger
from core.http_client import HTTPClient
from core.sanitize import validate_domain
from services.rdap import RDAPClient
from services.reputation import ReputationClient
from services.lexical import LexicalClient, DomainEncoder
from services.dns import DNSClient
from llm.scorer import OllamaScorer

import configparser
from pathlib import Path
import logging
import asyncio

async def run_pipeline(
    domain: str,
    rdap_client: RDAPClient,
    reputation_client: ReputationClient,
    dns_client: DNSClient,
    lexical_client: LexicalClient,
    ollama_scorer: OllamaScorer,
    logger: Logger,
) -> None:
    logger.info(f"Starting risk assessment for: {domain}")

    try:
        validate_domain(domain)
    except ValueError as e:
        logger.error(f"Domain validation failed: {e}")
        return

    # Fire all 3 services concurrently
    rdap_data, reputation_data, dns_data = await asyncio.gather(
        rdap_client.collect(domain),
        reputation_client.collect(domain),
        dns_client.collect(domain),
    )

    lexical_result = lexical_client.collect(domain)

    logger.info(
        f"Lexical score: {lexical_result.risk_score:.4f} "
        f"({lexical_result.predicted_label})"
    )

    logger.info("Sending data to Ollama for risk scoring...")
    try:
        result = ollama_scorer.score(
            domain,
            rdap_data=rdap_data,
            reputation_data=reputation_data,
            dns_data=dns_data,
            lexical_data=lexical_result,
        )
    except ValueError as e:
        logger.error(f"LLM scoring failed: {e}")
        return

    print(result)

    logger.info(f"Risk assessment complete for {domain} — score: {result.score} ({result.label})")


async def main() -> None:
    # --- Config ---
    config = configparser.ConfigParser()
    ini_path = Path(__file__).parent.parent / "config.ini"
    if not ini_path.exists():
        raise FileNotFoundError(f"config.ini not found at {ini_path} — copy config.ini.template and fill in your values")
    config.read(ini_path, encoding="utf-8")

    # --- Logger ---
    logger = Logger(
        log_dir=Path(config.get("logging", "log_dir")),
        level=getattr(logging, config.get("logging", "level", fallback="INFO").upper(), logging.INFO),
        name="Domain Validity",
    )

    # --- Service clients ---
    logger.info("Initializing service clients...")
    http_client = HTTPClient(
        logger=logger.get_child("HTTP"),
        timeout=10.0,
        rate_limit=10,
        max_concurrent=5,
    )

    rdap_client = RDAPClient(
        logger=logger.get_child("RDAP"),
        http=http_client,
    )

    reputation_client = ReputationClient(
        logger=logger.get_child("Reputation"),
        http=http_client,
        api_key=config.get("api", "google_api"),
    )

    dns_client = DNSClient(
        logger=logger.get_child("DNS"),
        http=http_client,
    )

    encoder = DomainEncoder(
        logger=logger.get_child("Encoder"),
        token=config.get("api", "huggingface_api"),
        max_length=128,
    )

    lexical_client = LexicalClient(
        logger=logger.get_child("Lexical"),
        encoder=encoder,
        classifier_path=f"{config.get('lexical', 'model_path')}/lexical_binary_clf.joblib",
        metadata_path=f"{config.get('lexical', 'model_path')}/lexical_binary_meta.json",
    )
    logger.info("Service clients initialized.")

    # --- LLM scorer ---
    logger.info("Initializing LLM Risk Scorer...")
    ollama_scorer = OllamaScorer(
        model=config.get("ollama", "model"),
        base_url=config.get("ollama", "base_url"),
        timeout=float(config.get("ollama", "timeout", fallback="20.0")),
    )
    logger.info("LLM Risk Scorer initialized.")

    # --- Pipeline ---
    try:
        await run_pipeline(
            domain="ethanlemin.com",
            rdap_client=rdap_client,
            reputation_client=reputation_client,
            dns_client=dns_client,
            lexical_client=lexical_client,
            ollama_scorer=ollama_scorer,
            logger=logger,
        )
    finally:
        await http_client.close()

if __name__ == "__main__":
    asyncio.run(main())