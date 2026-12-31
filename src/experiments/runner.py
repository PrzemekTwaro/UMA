"""Uruchamia konfiguracje na kilku ziarnach, liczy metryki i zapisuje wyniki.

Działa z każdym agentem, więc nadaje się też do DQN. Dla każdej konfiguracji
powstają: <nazwa>.json (parametry, wersje, metryki) i <nazwa>.npz (krzywe).
"""

import argparse
import csv
import json
import os
import platform
import shutil
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from agents.base import Agent
from experiments.common import DEMO_DIR, RESULTS_DIR, moving_average
from training import History, evaluate, train

SEEDS = (0, 1, 2, 3, 4)
SOLVED_SCORE = 475
WINDOW = 100
LIBRARIES = ("gymnasium", "numpy", "matplotlib", "torch", "stable-baselines3")


@dataclass(frozen=True)
class Config:
    name: str  # nazwa plików z wynikami
    label: str  # opis na wykresie
    params: dict = field(default_factory=dict)


@dataclass
class Result:
    config: Config
    runs: list[dict]  # metryki dla każdego ziarna
    curves: list[np.ndarray]  # wyniki kolejnych epizodów dla każdego ziarna
    steps: list[np.ndarray] = field(default_factory=list)  # suma kroków po epizodzie

    @property
    def scores(self) -> list[float]:
        return [run["eval_mean"] for run in self.runs]


def first_solved(returns, threshold=SOLVED_SCORE, window=WINDOW) -> int | None:
    """Numer pierwszego epizodu, w którym średnia z ostatnich `window`
    epizodów osiąga próg. None, jeśli nigdy."""
    means = moving_average(returns, window)[window - 1 :]
    hits = np.flatnonzero(means >= threshold)
    return int(hits[0]) + window if len(hits) else None


def run_seed(make_agent, params, seed, episodes, max_steps, agent_path, train_fn=train):
    agent = make_agent(params, seed)
    config = agent.config()  # przed treningiem, bo epsilon i alfa maleją
    start = time.perf_counter()
    history = train_fn(agent, episodes, seed, max_steps)
    train_time = time.perf_counter() - start
    scores = evaluate(agent, seed)
    agent.save(agent_path)

    solved = first_solved(history.returns)
    run = {
        "seed": seed,
        "eval_mean": float(np.mean(scores)),
        "eval_std": float(np.std(scores)),
        "last_100_mean": float(np.mean(history.returns[-WINDOW:])),
        "solved_episode": solved,
        "solved_step": history.steps[solved - 1] if solved else None,
        "total_steps": history.steps[-1],
        "train_time_s": round(train_time, 2),
    }
    return config, run, history


def run_experiment(
    configs: list[Config],
    make_agent: Callable[[dict, int], Agent],
    out_dir: Path,
    episodes: int,
    max_steps: int | None = None,
    seeds=SEEDS,
    jobs: int | None = None,
    train_fn: Callable[..., History] = train,
) -> dict[str, Result]:
    """make_agent i train_fn muszą być zwykłymi funkcjami modułu, bo trafiają
    do innych procesów."""
    agents_dir = out_dir / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    done = {}
    with ProcessPoolExecutor(jobs or os.cpu_count()) as pool:
        futures = {}
        for config in configs:
            for seed in seeds:
                path = agents_dir / f"{config.name}_seed{seed}.npz"
                future = pool.submit(
                    run_seed, make_agent, config.params, seed, episodes, max_steps,
                    path, train_fn,
                )
                futures[future] = (config.name, seed)
        for i, future in enumerate(as_completed(futures), 1):
            name, seed = futures[future]
            done[name, seed] = future.result()
            score = done[name, seed][1]["eval_mean"]
            print(f"[{i}/{len(futures)}] {name} ziarno {seed}: {score:.1f}", flush=True)

    versions = {"python": platform.python_version()}
    versions |= {lib: version(lib) for lib in LIBRARIES}
    results = {}
    for config in configs:
        outputs = [done[config.name, seed] for seed in seeds]
        runs = [run for _, run, _ in outputs]
        data = {
            "name": config.name,
            "agent": outputs[0][0],
            "episodes": episodes,
            "max_steps": max_steps,
            "versions": versions,
            "runs": runs,
        }
        text = json.dumps(data, indent=2, ensure_ascii=False)
        (out_dir / f"{config.name}.json").write_text(text + "\n", encoding="utf-8")
        arrays = {}
        for seed, (_, _, history) in zip(seeds, outputs):
            arrays[f"returns_{seed}"] = np.array(history.returns, dtype=np.float32)
            arrays[f"steps_{seed}"] = np.array(history.steps, dtype=np.int32)
        np.savez_compressed(out_dir / f"{config.name}.npz", **arrays)
        curves = [np.array(history.returns) for _, _, history in outputs]
        steps = [np.array(history.steps) for _, _, history in outputs]
        results[config.name] = Result(config, runs, curves, steps)

    write_summary(results, out_dir / "summary.csv")
    return results


def write_summary(results: dict[str, Result], path: Path) -> None:
    """Średnia i odchylenie standardowe między ziarnami."""
    rows = []
    for name, result in results.items():
        solved = [r for r in result.runs if r["solved_episode"]]

        def mean_solved(key):
            return round(np.mean([r[key] for r in solved])) if solved else ""

        rows.append(
            {
                "config": name,
                "eval_mean": round(np.mean(result.scores), 1),
                "eval_std": round(np.std(result.scores), 1),
                "last_100_mean": round(
                    np.mean([r["last_100_mean"] for r in result.runs]), 1
                ),
                "solved_seeds": f"{len(solved)}/{len(result.runs)}",
                "solved_episode_mean": mean_solved("solved_episode"),
                "solved_step_mean": mean_solved("solved_step"),
                "train_time_s": round(
                    np.mean([r["train_time_s"] for r in result.runs]), 1
                ),
            }
        )
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'konfiguracja':28s} {'wynik ewaluacji':>17s} {'próg 475':>9s}")
    for row in rows:
        score = f"{row['eval_mean']:.1f} ± {row['eval_std']:.1f}"
        print(f"{row['config']:28s} {score:>17s} {row['solved_seeds']:>9s}")
    print(f"tabela: {path}")


def plot_curves(results: list[Result], title: str, path: Path) -> None:
    """Krzywe uczenia: średnia ± odchylenie standardowe między ziarnami."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for result in results:
        curves = np.array([moving_average(c, WINDOW) for c in result.curves])
        mean, std = curves.mean(axis=0), curves.std(axis=0)
        x = np.arange(1, len(mean) + 1)
        (line,) = ax.plot(x, mean, label=result.config.label)
        ax.fill_between(x, mean - std, mean + std, color=line.get_color(), alpha=0.15)
    ax.axhline(SOLVED_SCORE, color="gray", linestyle=":", label=f"próg {SOLVED_SCORE}")
    ax.set(
        title=title,
        xlabel="epizod",
        ylabel=f"średni wynik z ostatnich {WINDOW} epizodów",
        ylim=(0, 510),
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wykres: {path}")


def plot_curves_by_steps(results: list[Result], title: str, path: Path) -> None:
    """Jak plot_curves, ale na osi X są kroki środowiska.

    Przy limicie kroków każde ziarno ma inną liczbę epizodów, więc krzywe
    przeliczamy na wspólną siatkę kroków.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for result in results:
        x = np.linspace(0, min(steps[-1] for steps in result.steps), 500)
        curves = np.array(
            [
                np.interp(x, steps, moving_average(curve, WINDOW))
                for steps, curve in zip(result.steps, result.curves)
            ]
        )
        mean, std = curves.mean(axis=0), curves.std(axis=0)
        (line,) = ax.plot(x, mean, label=result.config.label)
        ax.fill_between(x, mean - std, mean + std, color=line.get_color(), alpha=0.15)
    ax.axhline(SOLVED_SCORE, color="gray", linestyle=":", label=f"próg {SOLVED_SCORE}")
    ax.set(
        title=title,
        xlabel="krok środowiska",
        ylabel=f"średni wynik z ostatnich {WINDOW} epizodów",
        ylim=(0, 510),
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wykres: {path}")


def best_result(results: dict[str, Result]) -> Result:
    """Najwyższa średnia ewaluacji. Przy remisie wygrywa lepszy wynik
    z ostatnich 100 epizodów treningu, czyli stabilniejszy koniec uczenia."""

    def key(result: Result):
        last = [run["last_100_mean"] for run in result.runs]
        return np.mean(result.scores), np.mean(last)

    return max(results.values(), key=key)


def save_best_agent(results: dict[str, Result], out_dir: Path, path: Path) -> None:
    """Kopiuje agenta z najlepszego ziarna najlepszej konfiguracji."""
    result = best_result(results)
    run = max(result.runs, key=lambda r: r["eval_mean"])
    source = out_dir / "agents" / f"{result.config.name}_seed{run['seed']}.npz"
    shutil.copy(source, path)
    print(f"najlepsza konfiguracja: {result.config.name}, agent: {path}")


def parse_args(description: str, name: str, episodes: int) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--jobs", type=int, help="liczba procesów (domyślnie: wszystkie)")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="szybka próba: 300 epizodów, 2 ziarna, wyniki w results/demo",
    )
    args = parser.parse_args()
    args.episodes = 300 if args.quick else episodes
    args.seeds = SEEDS[:2] if args.quick else SEEDS
    args.out_dir = (DEMO_DIR if args.quick else RESULTS_DIR) / name
    return args
