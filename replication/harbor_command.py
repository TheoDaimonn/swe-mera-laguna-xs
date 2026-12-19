"""Print a POSIX shell command for one fresh evaluation. Never launch a job."""
import argparse
from pathlib import Path
import shlex

from verify import HERE, package, study


def build_command(config, tasks, jobs):
    data = study()
    cfg = data["configurations"][config]
    archive, _ = package(cfg)
    tasks, jobs = tasks.resolve(), jobs.resolve()
    available = {p.parent.name for p in tasks.glob("*/task.toml")}
    selected = set(data["tasks"])
    if available != selected | set(data["selection"]["omitted_ids"]):
        raise ValueError("Expected the pinned challenge checkout with all 49 public tasks")
    if (jobs / config).exists():
        raise FileExistsError(f"Choose a fresh output directory for {config}")
    model, = [line.partition(":")[2].strip() for line in
              (archive.parent / "submission.yaml").read_text().splitlines() if line.startswith("model:")]
    if model not in data["models"]:
        raise ValueError("Model is missing from study.json")
    agent = {"standard": "custom_agent.react_bash_agent:ReactBashAgent",
             "no-skills-no-reviewer": "control:NoSkillsNoReviewer"}[cfg["condition"]]
    limits = data["resources"]
    cmd = ["env", "PYTHONDONTWRITEBYTECODE=1", f"PYTHONPATH={HERE}:{archive.parent}",
           "harbor", "run", "--path", str(tasks), "--jobs-dir", str(jobs),
           "--job-name", config, "--model", "openai/" + model, "--agent", agent,
           "--n-attempts", "1", "--max-retries", "0", "--n-concurrent", str(limits["parallel_tasks"]),
           "--override-cpus", str(limits["cpus_per_task"]),
           "--override-memory-mb", str(limits["memory_mb_per_task"]),
           "--agent-timeout-multiplier", "0.5"]
    for task in sorted(selected):
        cmd.extend(["--include-task-name", task])
    # Isolate imports from other checkouts that also contain a custom_agent package.
    return f"(cd {shlex.quote(str(HERE))} && {shlex.join(cmd)})"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", choices=list(study()["configurations"]))
    parser.add_argument("--tasks", type=Path, required=True, help="Challenge tasks directory")
    parser.add_argument("--jobs", type=Path, required=True, help="Output directory for new trials")
    args = parser.parse_args()
    print(build_command(args.config, args.tasks, args.jobs))
