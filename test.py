import requests

url = "https://dracoeye.com/search/hecs.com"

resp = requests.get(url)
print(resp.text)

