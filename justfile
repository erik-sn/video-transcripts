# What CI runs. Run it before committing.
check: lint typecheck test

format:
    uv run ruff format .

lint:
    uv run ruff format --check .
    uv run ruff check .

typecheck:
    uv run mypy

test:
    uv run pytest

# Runs the real models on a real recording, which takes minutes.
# The sample is a media file with German speech in it.
test-end-to-end sample:
    YOUTUBE_TRANSLATE_SAMPLE={{ sample }} uv run pytest -m end_to_end -s
