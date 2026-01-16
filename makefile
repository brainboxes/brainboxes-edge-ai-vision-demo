# Configuration
BB400_HOST ?= YOUR_BB400_IP
BB400_USER ?= bb
BB400_PATH ?= /home/bb/rock-paper-scissors

init:
	apt-get update
	apt-get install ffmpeg
	pip3 install -r requirements.txt

# Run tests locally
test:
	python3 -m pytest tests/ -v

test-quick:
	python3 -m pytest tests/ -v --ignore=tests/test_latency.py

test-latency:
	python3 -m pytest tests/test_latency.py -v -s

# Deploy to BB-400
deploy:
	rsync -avz --delete \
		--exclude '__pycache__' \
		--exclude '*.pyc' \
		--exclude '.git' \
		--exclude '.pytest_cache' \
		--exclude 'training/training_data' \
		--exclude '.env' \
		--exclude 'venv' \
		./ $(BB400_USER)@$(BB400_HOST):$(BB400_PATH)/

# Run tests on BB-400
test-bb400: deploy
	ssh $(BB400_USER)@$(BB400_HOST) "cd $(BB400_PATH) && python3 -m pytest tests/ -v"

test-bb400-quick: deploy
	ssh $(BB400_USER)@$(BB400_HOST) "cd $(BB400_PATH) && python3 -m pytest tests/ -v --ignore=tests/test_latency.py"

test-bb400-latency: deploy
	ssh $(BB400_USER)@$(BB400_HOST) "cd $(BB400_PATH) && python3 -m pytest tests/test_latency.py -v -s"

# Compare latency between local and BB-400
benchmark: 
	@echo "=== Local Latency ===" 
	python3 -m pytest tests/test_latency.py::TestLatencyRegression -v -s
	@echo ""
	@echo "=== BB-400 Latency ==="
	ssh $(BB400_USER)@$(BB400_HOST) "cd $(BB400_PATH) && python3 -m pytest tests/test_latency.py::TestLatencyRegression -v -s"

# Environment switching
env-dev:
	@ln -sf .env.development .env
	@echo "Switched to development environment (.env.development)"

env-bb400:
	@ln -sf .env.bb400 .env
	@echo "Switched to BB-400 environment (.env.bb400)"

env-bb400-alt:
	@ln -sf .env.bb400-alt .env
	@echo "Switched to BB-400 alternate environment (.env.bb400-alt)"

env-show:
	@echo "Current .env configuration:"
	@cat .env 2>/dev/null || echo "No .env file found. Run: make env-dev, make env-bb400, or make env-bb400-alt"

# SSH into BB-400
ssh-bb400:
	ssh $(BB400_USER)@$(BB400_HOST)

# Watch for changes and auto-deploy (requires fswatch: brew install fswatch)
watch:
	fswatch -o . --exclude '__pycache__' --exclude '.git' | xargs -n1 -I{} make deploy
