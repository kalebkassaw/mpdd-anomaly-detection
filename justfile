install:
    @echo "\033[1m📦 Installing dependencies...\033[0m"
    @uv sync
    @echo "\033[1m📦 Setting up directory..."
    @uv run scripts/setup.py

run image:
    @echo "\033[1m🏃 Running...\033[0m"
    @uv run scripts/inference.py {{image}} --output ./pred
    @echo "\033[1m💾 Saved outputs to\033[0m: ./pred"

lint:
    @uv run ruff check --fix
    @uv run ruff format
    @uv run ty check
