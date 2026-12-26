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

Nową bibliotekę dodaje `uv add nazwa`.

## Struktura

- `src/environment.py` – środowisko CartPole-v1
- `src/agents/base.py` – wspólna abstrakcja `Agent`
- `src/agents/q_learning.py` – tablicowy Q-Learning
- `src/agents/dqn.py` – miejsce na DQN
- `src/discretization.py` – zamiana stanu ciągłego na komórkę tablicy
- `src/training.py` – wspólny trening i ewaluacja
- `src/experiments/` – eksperymenty
