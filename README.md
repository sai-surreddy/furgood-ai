# FurGood AI — PetFinder.my AI Fur Good

![FurGood AI Banner](writeup/furgood_hero.jpg)

**FurGood AI** is an edge-native, zero-inference-cost multimodal animal welfare & fundraising studio built for Malaysian shelters and everyday solo rescuers (`PetFinder.my - AI Fur Good`).

- **Live Web App (Vercel):** https://furgood-ai.vercel.app (Simulated PetFinder Directory: https://furgood-ai.vercel.app/sandbox)
- **Public Verification Notebook (Kaggle):** https://www.kaggle.com/code/saisurreddy/furgood-ai-verification-showcase
- **Public GPU Training Notebook (Kaggle):** https://www.kaggle.com/code/saisurreddy/furgood-ai-multimodal-gpu-training
- **Public Source Repository:** https://github.com/sai-surreddy/furgood-ai
- **Attribution & Licenses:** Derived from PetFinder.my Kaggle datasets (Adoption Prediction & Pawpularity Contest; raw rows excluded). Software: MIT; Backbones: Apache 2.0; Exported Models & Docs: CC BY 4.0.

## Architecture Highlights

1. **Client-Side Multi-Task Vision ONNX (`<10 MB` FP16W MobileNetV3-Large):**
   - Knowledge-distilled on Kaggle Dual Tesla T4 GPUs from 5-fold `ConvNeXt-Tiny` + `Swin-Tiny` ensembles across `9,912` Pawpularity images (grouped by 64-bit dHash duplicate clusters) + `14,600+` PetFinder cover photos for species classification (`Dog vs Cat`).
   - Runs 100% inside the browser via `onnxruntime-web` WASM SIMD at `$0.00 / 1,000 MAU` server GPU cost.
2. **Browser-Native Multimodal & 5-Class Ordinal LightGBM:**
   - Pure JavaScript exact decision-tree evaluator running in browser over tabular metadata, 320-term EN/BM Text Ridge signals, Canvas-10 photo quality signals, live ONNX Pawpularity/12 visual flags, and 16 visual PCA components, paired with 3 cumulative ordinal LightGBM stages (`Same Day`, `1–7d`, `8–30d`, `31–90d`, `>100d`).
   - Validated via strict zero-overlap `RescuerID`-grouped 5-fold CV (`5,595` train rescuers / `1,518` test rescuers) with monotone Platt + Isotonic calibration and verified **`9.80e-7` (50/50)** Python-vs-JS prediction parity (`0` tie divergences).
3. **Community Engagement, Durable Fundraising & PetFinder.my Integration:**
   - **Pet Studio & Shelter Twins:** Guarded HTML5 Canvas photo enhancement, privacy-preserving 180-cluster cosine Twin Matcher, and optional **Supporter Pass** routed through an interactive **DuitNow QR (`0.35%`) / FPX (`RM 1.00`)** sandbox checkout modal persisted to **$0/mo Vercel Blob (`sin1`)** storage.
   - **Daily Rescue Duel:** Gamified 5-round daily challenge with streak sharing and **Layer-4 BotGuard** sponsor pool verification over the transparent Vercel Blob community ledger.
   - **15-Second Solo-Rescuer Triage & `/widget.js`:** Zero-CRM workflow with live 320-term EN/BM story coach pills, age-stratified confounding warnings, 1080×1350 WhatsApp/IG Rescue Poster generator, State-Equity Knapsack allocator, and `<10 KB` Shadow-DOM embed script.
4. **4-Layer Anti-Abuse Defense:**
   - Client Entropy/Laplacian blank-blur rejection, 64-bit dHash duplicate clustering, 64-D Pet Manifold OOD cosine gate, and Layer-4 Behavioral/Bipartite Graph BotGuard tested against headless click-farms, stealth timing-mimic Sybils, and viral human surges.

## Local Development

```bash
cd web
npm install
npm run dev
```

## Model Training & Reproducibility

See [`notebooks/furgood_kaggle_train.py`](notebooks/furgood_kaggle_train.py) for the full Dual-T4 GPU training & export pipeline and [`notebooks/furgood_public_showcase.ipynb`](notebooks/furgood_public_showcase.ipynb) for the reproducible standalone verification notebook (`<15s` CPU FAQ #772118 retrain test).
