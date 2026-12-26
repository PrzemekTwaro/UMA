.DEFAULT_GOAL := help
.PHONY: help setup demo random train watch grids test check-uv

RUN = cd src && uv run python -m
ARGS ?=

help: ## Pokazuje listę komend
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  make %-8s %s\n", $$1, $$2}'

check-uv:
	@command -v uv >/dev/null || { echo "Brak uv. Zainstaluj: brew install uv"; exit 1; }

setup: check-uv ## Instaluje Pythona i biblioteki
	uv sync

demo: random train watch grids ## Uruchamia wszystkie eksperymenty po kolei

random: check-uv ## Okno: losowe ruchy
	$(RUN) experiments.demo_random

train: check-uv ## Trening, wykres i zapis agenta (parametry w ARGS)
	$(RUN) experiments.demo_train $(ARGS)

watch: check-uv ## Okno: wytrenowany agent
	$(RUN) experiments.demo_watch

grids: check-uv ## Porównanie trzech siatek
	$(RUN) experiments.demo_grids

test: check-uv ## Testy
	uv run pytest
