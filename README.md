# UMA
UMA course project 

## Uruchomienie

Potrzebne jest [uv](https://docs.astral.sh/uv/) (`brew install uv`). Komendy uruchamiaj w głównym folderze repozytorium.

```bash
make demo     # wszystkie eksperymenty po kolei
```

Pierwsze uruchomienie samo instaluje Pythona i biblioteki. Pojedyncze komendy:

```bash
make          # lista komend
make setup    # tylko instalacja
make random   # okno: losowe ruchy
make train    # trening, wykres, zapis agenta
make watch    # okno: wytrenowany agent
make grids    # porównanie trzech siatek
make test     # testy
```

Wyniki trafiają do `results/demo/`. Parametry treningu można zmienić:

```bash
make train ARGS="--alpha 0.5 --bins 3 3 6 6"
```

## Eksperymenty z raportu

```bash
cd src
uv run python -m experiments.e1_discretization    # E1: siatki i zakresy
uv run python -m experiments.e2_hyperparameters   # E2: α, γ, ε
uv run python -m experiments.visualize            # mapa polityki i GIF-y
```

E1 i E2 to po 50 treningów i trwają po kilka minut. Opcja `--quick` robi krótką próbę i zapisuje ją w `results/demo/`.

W `results/e1` i `results/e2` są:

- `summary.csv` – średnia i odchylenie standardowe między ziarnami
- `<konfiguracja>.json` – parametry, wersje bibliotek i metryki dla każdego ziarna
- `<konfiguracja>.npz` – wyniki i liczba kroków po każdym epizodzie
- `*.png` – krzywe uczenia

`results/best_q_agent.npz` to najlepszy agent z E2, a `results/visuals` zawiera mapę polityki i nagrania.

Nową bibliotekę dodaje `uv add nazwa`.

## Struktura

- `src/environment.py` – środowisko CartPole-v1
- `src/agents/base.py` – wspólna abstrakcja `Agent`
- `src/agents/q_learning.py` – tablicowy Q-Learning
- `src/agents/dqn.py` – miejsce na DQN
- `src/discretization.py` – zamiana stanu ciągłego na komórkę tablicy
- `src/training.py` – wspólny trening i ewaluacja
- `src/experiments/` – eksperymenty
