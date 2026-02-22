from components.http_client import HTTPClient
from components.data.rdap import RDAPClient
from components.data.reputation import ReputationClient

import os

def main() -> None:
    domain = "ethanlemin.com"

    google_api_key = os.getenv("GOOGLE_API")

    http_client = HTTPClient(timeout=10.0)
    rdap_client = RDAPClient(http_client)
    reputation_client = ReputationClient(http_client, api_key=google_api_key)

    # Fetch initial WHOIS/RDAP data
    initial_data = rdap_client.lookup(domain)
    if not initial_data:
        print("Failed to fetch initial WHOIS data.")
        return

    # Fetch supplemental data if available
    supplemental_data = rdap_client.supplemental_lookup(initial_data)
    if not supplemental_data:
        print("No supplemental WHOIS data found.")
    else:
        print(f"\nSupplemental Data:\n{supplemental_data}\n")

    print(f"\nInitial Data:\n{initial_data}\n")

if __name__ == "__main__":
    main()