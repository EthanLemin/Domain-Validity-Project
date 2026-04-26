from __future__ import annotations
import dataclasses

from core import cache
from schema import AnalyzeRequest, AnalyzeResponse
from core.logger import Logger
from core.http_client import HTTPClient
from core.cache import Cache
from services.rdap import RDAPClient
from services.reputation import ReputationClient
from services.lexical import LexicalClient, DomainEncoder, LexicalResult
from services.dns import DNSClient
from services.popularity import PopularityList
from llm.scorer import OllamaScorer

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request, Security
from fastapi.security.api_key import APIKeyHeader
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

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
    logger: Logger
    cache: Cache

    rdap_client: RDAPClient
    reputation_client: ReputationClient
    dns_client: DNSClient
    lexical_client: LexicalClient
    popularity_list: PopularityList
    
    ollama_scorer: OllamaScorer
    

# Initialize the global app state
state = AppState()

"""
lifespan is an async context manager that sets up the application state 
when the FastAPI app starts, and cleans up resources when it shuts down.

It performs the following tasks:
1. Reads configuration from a config.ini file.
2. Initializes the Logger and stores it in the app state.
3. Initializes all service clients (HTTP, RDAP, Reputation, DNS, Lexical) 
and stores them in the app state.
4. Initializes the OllamaScorer and stores it in the app state.
5. Yields control back to FastAPI to start handling requests.
6. On shutdown, it ensures that the HTTP client is properly closed.

This setup allows for clean initialization and teardown of resources, and 
ensures that all parts of the application have access to the necessary clients 
and logger through the shared app state.
"""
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

    # --- Cache ---
    state.cache = Cache(
        logger=state.logger.get_child("Cache"),
        cache_path=Path(config.get("caching", "cache_path", fallback="artifacts/cache")),
        ttl_lexical=float(config.get("caching", "ttl_lexical", fallback="2592000")),      # 30d
        ttl_rdap=float(config.get("caching", "ttl_rdap", fallback="604800")),             # 7d
        ttl_dns=float(config.get("caching", "ttl_dns", fallback="3600")),                 # 1h
        ttl_reputation=float(config.get("caching", "ttl_reputation", fallback="86400")),  # 24h
    )
    state.cache.open()
    state.cache.purge_expired()

    # Replaced FastAPI/Uvicorn loggers with our own to unify logging
    # for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "fastapi"):
    #     logging.getLogger(name).handlers = state.logger.underlying.handlers
    #     logging.getLogger(name).setLevel(state.logger.underlying.level)
    #     logging.getLogger(name).propagate = False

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

    state.popularity = PopularityList(
        logger=state.logger.get_child("Popularity"),
        http=state.http_client,
        cache_path=Path(config.get("popularity", "cache_path", fallback="artifacts/cache")),
        max_age_days=float(config.get("popularity", "max_age_days", fallback="7")),
    )
    await state.popularity.load()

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
    state.cache.close()
    state.logger.info("HTTP client closed — shutdown complete.")


async def _fetch_with_cache(domain, service, fetch, cache, logger):
    entry = cache.get(domain, service)
    if entry:
        logger.info(f"Cache hit: {service} for {domain}")
        return entry.data
    # Handle both async coroutines and sync callables
    if asyncio.iscoroutine(fetch):
        result = await fetch
    else:
        result = await asyncio.to_thread(fetch)
    cache.set(domain, service, result)
    return result

"""
run_pipeline is the main function that orchestrates the entire risk assessment
 process for a given domain. It performs the following steps:
1. Validates the input domain.
2. Concurrently collects data from the RDAP, Reputation, and DNS services.
3. Collects lexical features from the LexicalClient.
4. Sends all collected data to the OllamaScorer for final risk scoring.
5. Logs the final risk score and label.

This function is designed to be called from an API endpoint or any other part 
of the application where a domain risk assessment is needed.
"""
async def run_pipeline(
    domain: str,
    rdap_client: RDAPClient,
    reputation_client: ReputationClient,
    dns_client: DNSClient,
    lexical_client: LexicalClient,
    popularity: PopularityList,
    ollama_scorer: OllamaScorer,
    logger: Logger,
    cache: Cache,
) -> None:
    logger.info(f"Starting risk assessment for: {domain}")

    if popularity_result := popularity.lookup(domain):
        logger.info(f"Popularity pre-filter: {domain} matched Tranco — skipping Ollama.")
        return popularity_result

    # Fire all 3 async services concurrently
    rdap_data, reputation_data, dns_data = await asyncio.gather(
        _fetch_with_cache(domain, "rdap",       rdap_client.collect(domain),       cache, logger),
        _fetch_with_cache(domain, "reputation", reputation_client.collect(domain), cache, logger),
        _fetch_with_cache(domain, "dns",        dns_client.collect(domain),        cache, logger),
    )

    # Get Lexical results
    cached = cache.get(domain, "lexical")
    if cached:
        logger.info(f"Cache hit: lexical for {domain}")
        lexical_result = LexicalResult(**cached.data)
    else:
        lexical_result = lexical_client.collect(domain)
        cache.set(domain, "lexical", dataclasses.asdict(lexical_result))

    logger.info(
        f"Lexical score: {lexical_result.risk_score:.4f} ({lexical_result.predicted_label})"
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

# Initialize FastAPI app with the defined lifespan for setup and teardown
app = FastAPI(title="Domain Risk API", lifespan=lifespan)

# Set up rate limiting with SlowAPI
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

"""
API endpoint for analyzing domain risk. It performs the following steps:
1. Receives a POST request with a JSON body containing the domain to analyze.
2. Validates the input using the AnalyzeRequest schema.
3. Calls the run_pipeline function to perform the risk assessment.
4. Handles any exceptions that occur during processing, including timeouts and unexpected errors.
5. Returns a JSON response with the analysis results, including the domain, risk score, label, and explanation.
"""
@app.post("/analyze", response_model=AnalyzeResponse)
# @limiter.limit("5/minute") # Example rate limit: 5 requests per minute per IP
async def analyze(request: Request, req: AnalyzeRequest):
    try:
        result = await asyncio.wait_for(
            run_pipeline(
                domain=req.domain,
                rdap_client=state.rdap_client,
                reputation_client=state.reputation_client,
                dns_client=state.dns_client,
                lexical_client=state.lexical_client,
                popularity=state.popularity,
                ollama_scorer=state.ollama_scorer,
                logger=state.logger,
                cache=state.cache,
            ),
            timeout=60.0, # Overall timeout for the entire pipeline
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
        explanation=result.explanation,
    )
