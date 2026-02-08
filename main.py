import requests

def fetch_url(url):
    """
    Send an HTTP GET request to the specified URL and return the response.

    Args:
        url (str): The target URL.

    Returns:
        requests.Response | None: Response object on success, None on failure.
    """
    try:
        response = requests.get(url)
        response.raise_for_status()
        return response
    except requests.RequestException as e:
        print(f"Request failed: {e}")
        return None


# Registration Data Access Protocol (RDAP) API URL
rdap_api_url = 'https://rdap.verisign.com/com/v1/domain/'

# REMOVE Input domain name
domain = "ethanlemin.com"

initial_response = fetch_url(rdap_api_url + domain).json()
supplemental_response = fetch_url(initial_response['links'][1]['value']).json()

print(f"Initial\n {initial_response}\n")
print(f"Supplmental\n {supplemental_response}\n")