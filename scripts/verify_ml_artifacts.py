"""
Validates downloaded Kaggle artifacts (`furgood_vision_fp16w.onnx`, `edge_adoption_model.json`,
`shelter_twins_index.json`, `anti_abuse_manifold.json`, `metrics.json`, `parity_vectors.json`),
tests ONNX Runtime inference on all 6 local `/samples/*.jpg` images, copies artifacts into
`D:\\kaggle\\web\\public\\models\\`, and runs figure generation.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

KAGGLE_OUT = Path(r"D:\kaggle\artifacts\kaggle_run")
WEB_MODELS = Path(r"D:\kaggle\web\public\models")
SAMPLES_DIR = Path(r"D:\kaggle\web\public\samples")
WEB_MODELS.mkdir(parents=True, exist_ok=True)

REQUIRED = [
    "furgood_vision_fp16w.onnx",
    "edge_adoption_model.json",
    "shelter_twins_index.json",
    "anti_abuse_manifold.json",
    "metrics.json",
    "parity_vectors.json",
]


def main():
    for name in REQUIRED:
        p = KAGGLE_OUT / name
        if not p.exists():
            raise FileNotFoundError(f"Missing expected Kaggle output: {p}")
        print(f"Found {name:30s} {p.stat().st_size / 1024:9.1f} KB")

    # 1. Verify ONNX session across all 6 sample shelter photos
    sess = ort.InferenceSession(str(KAGGLE_OUT / "furgood_vision_fp16w.onnx"), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    print(f"\nONNX input={in_name} outputs={[o.name for o in sess.get_outputs()]}")
    for img_path in sorted(SAMPLES_DIR.glob("*.jpg")):
        with Image.open(img_path) as im:
            rgb = im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            arr = (np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0)[None, ...]
        paw, flg, dog_l, emb = sess.run(None, {in_name: arr})
        dog_p = float(1.0 / (1.0 + np.exp(-float(dog_l[0][0]))))
        sp = "DOG" if dog_p >= 0.5 else "CAT"
        print(
            f"  {img_path.name:20s} -> Pawpularity={float(paw[0][0]):5.1f} | "
            f"Species={sp} ({dog_p:.3f}) | Norm(emb)={float(np.linalg.norm(emb[0])):.4f}"
        )

    # 2. Verify zero raw PII / dataset leakage in shelter_twins_index.json
    twins_raw = (KAGGLE_OUT / "shelter_twins_index.json").read_text(encoding="utf-8")
    for forbidden in ("RescuerID", "PetID"):
        assert forbidden not in twins_raw, f"Leak check failed: found {forbidden}"
    twins_data = json.loads(twins_raw)
    print(f"\nTwins archetype clusters = {len(twins_data['twins'])} (zero PetID/RescuerID verified)")

    # 3. Copy deployable assets into Next.js public/models (skip parity_vectors.json to keep bundle slim)
    for name in REQUIRED[:-1]:
        shutil.copy2(KAGGLE_OUT / name, WEB_MODELS / name)
        print(f"Copied -> {WEB_MODELS / name}")

    metrics = json.loads((KAGGLE_OUT / "metrics.json").read_text(encoding="utf-8"))
    print("\n=== REAL KAGGLE METRICS SUMMARY ===")
    for row in metrics["adoptionAblationLadder"]:
        print(f"  {row['rung']:68s} AUC={row['oofAuc']:.4f} ECE={row['ece10']}")
    print("Tree Parity Max Abs Diff:", metrics["treeParityMaxAbsDiff"])
    print("FAQ #772118 CPU Retrain:", metrics["faq772118CpuRetrainSec"], "sec")


if __name__ == "__main__":
    main()
