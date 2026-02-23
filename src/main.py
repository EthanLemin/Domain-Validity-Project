from core.http_client import HTTPClient
from intelligence.rdap import RDAPClient
from intelligence.reputation import ReputationClient
from intelligence.lexical import LexicalClient, DomainEncoder

import os
from dotenv import load_dotenv

load_dotenv()

def main() -> None:
    domain = "google.com"

    google_api_key = os.getenv("GOOGLE_API")
    huggingface_api_key = os.getenv("HUGGINGFACE_API")
    lexical_model_path = os.getenv("LEXICAL_MODEL_PATH")

    http_client = HTTPClient(timeout=10.0)
    rdap_client = RDAPClient(http_client)
    reputation_client = ReputationClient(http_client, api_key=google_api_key)

    # build encoder + load trained LR artifacts
    encoder = DomainEncoder(token=huggingface_api_key, max_length=128)
    lexical_client = LexicalClient(
        encoder=encoder,
        classifier_path=f"{lexical_model_path}/lexical_binary_clf.joblib",
        metadata_path=f"{lexical_model_path}/lexical_binary_meta.json",
    )

    # Fetch initial WHOIS/RDAP data
    initial_data = rdap_client.lookup(domain)
    if not initial_data:
        print("Failed to fetch initial WHOIS data.")
    print(f"\nInitial Data:\n{initial_data}\n")

    # Fetch supplemental data if available
    supplemental_data = rdap_client.supplemental_lookup(initial_data)
    if not supplemental_data:
        print("No supplemental WHOIS data found.")
    print(f"\nSupplemental Data:\n{supplemental_data}\n")

    # Fetch reputation data
    reputation_data = reputation_client.lookup(domain)
    print(f"\nReputation Data:\n{reputation_data}\n")

    # Fetch lexical score
    lexical_data = lexical_client.score_domain(domain)
    print(f"\nLexical Data:\n{lexical_data}\n")

if __name__ == "__main__":
    main()