
import json
import os
from pathlib import Path

project = Path.home() / "diabetes-food"
job = os.environ["SLURM_JOB_ID"]
root = project / "results/Qwen3.8-27B" / job
root.mkdir(parents=True, exist_ok=True)

mapping = {
    "open_set_recognition": "01_Recognition_Open",
    "closed_set_recognition": "02_Recognition_Closed",
    "image_nutrition_with_correct_labels": "03_Nutrition_Image",
}

links = []
for run in sorted((project / "results").glob(f"qwen38_*_{job}")):
    config_file = run / "run_config.json"
    if not config_file.is_file():
        continue

    config = json.loads(config_file.read_text(encoding="utf-8"))
    task = mapping[config["task"]]
    condition = config["condition"]
    if condition not in {"baseline", "cot"}:
        raise ValueError(f"Unbekannte Variante: {condition}")

    target = root / task / condition
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.is_symlink():
        if target.resolve() != run.resolve():
            raise RuntimeError(f"Abweichender vorhandener Link: {target}")
    elif target.exists():
        raise RuntimeError(f"Ziel existiert bereits: {target}")
    else:
        target.symlink_to(run.resolve(), target_is_directory=True)

    links.append({
        "task": task,
        "condition": condition,
        "results": str(target),
        "original_run": str(run),
    })

(root / "index.json").write_text(
    json.dumps(links, indent=2, ensure_ascii=False),
    encoding="utf-8",
)
print("Übersichtliche Ergebnisstruktur:", root, flush=True)
