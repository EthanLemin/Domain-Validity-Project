from core.logger import Logger
from core.http_client import HTTPClient
from services.rdap import RDAPClient
from services.reputation import ReputationClient
from services.lexical import LexicalClient, DomainEncoder
from llm.scorer import OllamaScorer
import configparser
from pathlib import Path
import logging


def main() -> None:
    # --- Config ---
    config = configparser.ConfigParser()
    ini_path = Path(__file__).parent.parent / "config.ini"
    if not ini_path.exists():
        raise FileNotFoundError(
            f"config.ini not found at {ini_path} — "
            "copy config.ini.template and fill in your values"
        )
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
    )
    logger.info("LLM Risk Scorer initialized.")

    # --- Pipeline ---
    domain = "google.com"
    logger.info(f"Starting risk assessment for: {domain}")

    # RDAP — returns list, index 0 is initial, index 1+ are supplemental
    rdap_results      = rdap_client.collect(domain)
    initial_data      = rdap_results[0] if len(rdap_results) > 0 else None
    supplemental_data = rdap_results[1] if len(rdap_results) > 1 else None

    # Reputation
    reputation_data = reputation_client.collect(domain)

    # Lexical
    lexical_result = lexical_client.collect(domain)
    logger.info(
        f"Lexical score: {lexical_result.risk_score:.4f} "
        f"({lexical_result.predicted_label})"
    )

    # --- LLM risk scoring ---
    logger.info("Sending data to Ollama for risk scoring...")
    result = ollama_scorer.score(
        domain,
        initial_data=initial_data,
        supplemental_data=supplemental_data,
        reputation_data=reputation_data,
        lexical_data=lexical_result,
    )
    logger.info(f"Risk assessment complete — score: {result.score} ({result.label})")

if __name__ == "__main__":
    main()