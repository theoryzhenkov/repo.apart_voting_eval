default:
    @just --list

# Create .env and approve .envrc, after cloning
setup:
    [ -f .env ] || cp .env.example .env
    direnv allow .

# Validate the dataset; needs no API key
build:
    uv run build.py

# Judge the cached answers; needs OPENAI_API_KEY or OPENROUTER_API_KEY
score *args:
    uv run score.py {{ args }}

check: build
    nixfmt --check flake.nix
