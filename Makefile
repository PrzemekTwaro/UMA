.DEFAULT_GOAL := help
.PHONY: help setup demo random train watch grids test check-uv

RUN = cd src && uv run python -m
ARGS ?=

help: ## Pokazuje listę komend
	@grep -E '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  make %-8s %s\n", $$1, $$2}'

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

.PHONY: e1 e2 visuals

e1: check-uv ## E1: siatki i zakresy
	$(RUN) experiments.e1_discretization $(ARGS)

e2: check-uv ## E2: alfa, gamma, epsilon
	$(RUN) experiments.e2_hyperparameters $(ARGS)

visuals: check-uv ## Mapa polityki i nagrania GIF
	$(RUN) experiments.visualize

.PHONY: dqn-lr

dqn-lr: check-uv ## DQN: dobór lr
	$(RUN) experiments.dqn_lr $(ARGS)

.PHONY: e3

e3: check-uv ## E3: ablacje i parametry DQN
	$(RUN) experiments.e3_dqn $(ARGS)

.PHONY: e3-mse

e3-mse: check-uv ## E3: ablacje DQN z MSE (po e3)
	$(RUN) experiments.e3_mse $(ARGS)

.PHONY: e4

e4: check-uv ## E4: Q-Learning, własny DQN i DQN z SB3
	$(RUN) experiments.e4_comparison $(ARGS)
