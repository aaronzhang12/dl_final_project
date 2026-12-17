import json
import os
import subprocess
from pathlib import Path


def main():
    experiment = Path(__file__).resolve().parent
    project = experiment.parents[1]
    record = json.loads((experiment / "provenance.json").read_text())
    output = project / record["output_directory"]
    output.mkdir(parents=True, exist_ok=True)
    reference = json.loads((experiment / "config.yaml").read_text())
    launcher = Path.home() / ".local/share/cloth-rail-pilot/run-demo"
    environment = dict(os.environ, CLOTH_EXPERIMENT_ID=output.name)

    conditions = [("A", 1.0, 0.07), ("B", 0.03, 0.07), ("C", 0.03, 0.105)]
    for offset in (-0.010, -0.005, 0.005, 0.010):
        for label, bend, release in conditions:
            config = dict(reference, start_offset_x=offset, bend_stiffness=bend, release_offset_x=release)
            filename = "start_{:+.3f}_{}.json".format(offset, label)
            (output / filename).write_text(json.dumps(config, indent=2) + "\n")
            print(filename, flush=True)
            subprocess.run([str(launcher), "drape", "--config", "/output/" + filename],
                           cwd=project, env=environment, check=True)


if __name__ == "__main__":
    main()
