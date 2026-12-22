import csv
import json
from importlib.metadata import version
from pathlib import Path


class RunLogger:
    def __init__(self,run_dir: str, config: dict) -> None:
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

        versions = {name: version(name) for name in ("gymnasium", "numpy","torch" )}
        self._save_json("config.json", {**config, "versions":versions})

        self.file = open(self.dir / "episodes.csv", "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["episode", "env_steps", "return"])


    def log_episode(self,episode: int, env_steps: int, episode_return:float) ->None:
        self.writer.writerow([episode,env_steps,episode_return])
        self.file.flush()

    def save_eval(self, result: dict) ->None:
        self._save_json("eval.json",result)

    def close(self) -> None:
        self.file.close()

    def _save_json(self, name: str, data: dict) -> None:
        with open(self.dir / name, "w") as f:
            json.dump(data, f, indent=2)
        