import csv
import json
from pathlib import Path

RAW = Path(r"D:\kaggle\data\raw")
ADOPT = RAW / "petfinder-adoption-prediction"
OUT = Path(r"D:\kaggle\web\src\data\petfinderLabels.json")
OUT.parent.mkdir(parents=True, exist_ok=True)


def load_csv(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


breeds = load_csv(ADOPT / "BreedLabels.csv")
states = load_csv(ADOPT / "StateLabels.csv")
colors = load_csv(RAW / "ColorLabels.csv")

payload = {
    "states": [
        {"id": int(r["StateID"]), "name": r["StateName"].strip()}
        for r in states
        if r.get("StateID") and r.get("StateName")
    ],
    "colors": [
        {"id": int(r["ColorID"]), "name": r["ColorName"].strip()}
        for r in colors
        if r.get("ColorID") and r.get("ColorName")
    ],
    "breeds": {
        "dog": [
            {"id": int(r["BreedID"]), "name": r["BreedName"].strip()}
            for r in breeds
            if int(r["Type"]) == 1
        ],
        "cat": [
            {"id": int(r["BreedID"]), "name": r["BreedName"].strip()}
            for r in breeds
            if int(r["Type"]) == 2
        ],
    },
}

OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(
    f"Exported lookups -> {OUT} | states={len(payload['states'])} "
    f"colors={len(payload['colors'])} dog_breeds={len(payload['breeds']['dog'])} "
    f"cat_breeds={len(payload['breeds']['cat'])}"
)
