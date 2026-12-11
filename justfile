install:
    @echo "\033[1m📦 Installing dependencies...\033[0m"
    @uv sync

run:
    @echo "\033[1m🏃 Running...\033[0m"

lint:
    @uv run ruff check --fix
    @uv run ruff format
    @uv run ty check