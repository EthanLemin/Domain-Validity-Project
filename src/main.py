from __future__ import annotations

from schema import AnalyzeRequest, AnalyzeResponse
from core.logger import Logger
from core.http_client import HTTPClient
from services.rdap import RDAPClient
from services.reputation import ReputationClient
from services.lexical import LexicalClient, DomainEncoder
from services.dns import DNSClient
from llm.scorer import OllamaScorer

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException

import configparser
import logging
import asyncio

"""
AppState is a simple container for all the service clients and the logger, 
which can be passed around to different parts of the application without 
needing to re-instantiate or pass each client individually.
"""
class AppState:
    http_client: HTTPClient
    rdap_client: RDAPClient
    reputation_client: ReputationClient
    dns_client: DNSClient
    lexical_client: LexicalClient
    ollama_scorer: OllamaScorer
    logger: Logger

# Initialize the global app state
state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = configparser.ConfigParser()
    ini_path = Path(__file__).parent.parent / "config.ini"
    if not ini_path.exists():
        raise FileNotFoundError(f"config.ini not found at {ini_path} — copy config.ini.template and fill in your values")
    config.read(ini_path, encoding="utf-8")

    # --- Logger ---
    state.logger = Logger(
        log_dir=Path(config.get("logging", "log_dir")),
        level=getattr(logging, config.get("logging", "level", fallback="INFO").upper(), logging.INFO),
        name="Domain Validity",
    )

    # --- Service clients ---
    state.logger.info("Initializing service clients...")
    state.http_client = HTTPClient(
        logger=state.logger.get_child("HTTP"),
        timeout=10.0,
        rate_limit=10,
        max_concurrent=5,
    )

    state.rdap_client = RDAPClient(
        logger=state.logger.get_child("RDAP"),
        http=state.http_client,
    )

    state.reputation_client = ReputationClient(
        logger=state.logger.get_child("Reputation"),
        http=state.http_client,
        api_key=config.get("api", "google_api"),
    )

    state.dns_client = DNSClient(
        logger=state.logger.get_child("DNS"),
        http=state.http_client,
    )

    state.encoder = DomainEncoder(
        logger=state.logger.get_child("Encoder"),
        token=config.get("api", "huggingface_api"),
        max_length=128,
    )

    state.lexical_client = LexicalClient(
        logger=state.logger.get_child("Lexical"),
        encoder=state.encoder,
        classifier_path=f"{config.get('lexical', 'model_path')}/lexical_binary_clf.joblib",
        metadata_path=f"{config.get('lexical', 'model_path')}/lexical_binary_meta.json",
    )
    state.logger.info("Service clients initialized.")

    # --- LLM scorer ---
    state.logger.info("Initializing LLM Risk Scorer...")
    state.ollama_scorer = OllamaScorer(
        model=config.get("ollama", "model"),
        base_url=config.get("ollama", "base_url"),
        timeout=float(config.get("ollama", "timeout", fallback="20.0")),
    )
    state.logger.info("LLM Risk Scorer initialized.")

    state.logger.info("All clients initialized — API ready.")
    yield # Control is returned to FastAPI to start handling requests

    await state.http_client.close()
    state.logger.info("HTTP client closed — shutdown complete.")


"""
run_pipeline is the main function that orchestrates the entire risk assessment process for a given domain. It performs the following steps:
1. Validates the input domain.
2. Concurrently collects data from the RDAP, Reputation, and DNS services.
3. Collects lexical features from the LexicalClient.
4. Sends all collected data to the OllamaScorer for final risk scoring.
5. Logs the final risk score and label.
This function is designed to be called from an API endpoint or any other part of the application where a domain risk assessment is needed.
"""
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
        result = await asyncio.to_thread(
            ollama_scorer.score,
            domain,
            rdap_data=rdap_data,
            reputation_data=reputation_data,
            dns_data=dns_data,
            lexical_data=lexical_result,
        )
    except ValueError as e:
        logger.error(f"LLM scoring failed: {e}")
        return

    logger.info(f"Risk assessment complete for {domain} — score: {result.score} ({result.label})")
    return result


app = FastAPI(title="Domain Risk API", lifespan=lifespan)

@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest):
    try:
        result = await asyncio.wait_for(
            run_pipeline(
                domain=req.domain,
                rdap_client=state.rdap_client,
                reputation_client=state.reputation_client,
                dns_client=state.dns_client,
                lexical_client=state.lexical_client,
                ollama_scorer=state.ollama_scorer,
                logger=state.logger,
            ),
            timeout=60.0,
        )
    except asyncio.TimeoutError:
        state.logger.error(f"Pipeline timed out for domain: {req.domain}")
        raise HTTPException(status_code=504, detail="Pipeline timed out — try again later.")
    except Exception as e:
        state.logger.error(f"Unexpected error for domain {req.domain}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="An unexpected error occurred.")

    if result is None:
        state.logger.error(f"Pipeline returned None for domain: {req.domain}")
        raise HTTPException(status_code=500, detail="Pipeline failed — check logs.")

    return AnalyzeResponse(
        domain=result.domain,
        score=result.score,
        label=result.label,
        explaination=result.explanation,
    )
