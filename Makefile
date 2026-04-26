MODEL := $(shell python3 -c "import configparser; c=configparser.ConfigParser(); c.read('config.ini'); print(c.get('ollama', 'model'))")

up:
	OLLAMA_MODEL=$(MODEL) docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f