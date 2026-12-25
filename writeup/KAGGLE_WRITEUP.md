# FurGood AI: Zero-Cost Client-Side Multimodal Vision, Rescuer Triage & Anti-Abuse Studio for PetFinder.my

## Executive Summary
Across **14,993** Malaysian shelter listings on PetFinder.my, **27.99% (4,197 animals)** wait more than 100 days (`AdoptionSpeed == 4`). Critically, **92.9% of rescuers** list five or fewer pets (accounting for **50.8%** of all animals; single-pet solo rescuers represent **25.2%** of listings)—meaning heavyweight shelter SaaS dashboards miss half of Malaysia's rescue ecosystem. Meanwhile, listings without photos suffer a **62.5%** long-stay rate versus **18.5%** with more than five photos, and regional states outside Klang Valley experience a **35.0%** long-stay rate (**58.4%** in Melaka; **42.7%** in Negeri Sembilan) versus **24.7%** in Selangor.

**FurGood AI** ([furgood-ai.vercel.app](https://furgood-ai.vercel.app)) unifies four real-world tools into one bilingual (**English / Bahasa Melayu**), privacy-first web application powered 100% in-browser by **distilled ONNX WebAssembly vision (`8.24 MB`)** and **pure-JavaScript Gradient Boosted Trees**:
1. **Free AI Photo Studio & Anonymized Shelter Twins:** Instant client-side Pawpularity & 12-flag diagnostics, highlight-guarded HTML5 Canvas enhancers, 180-cluster cosine Twin matching (zero raw dataset exposure), and an **Optional *PawStudio Supporter Pass*** (multi-photo A/B ranker + downloadable Collector Card PNG) that never paywalls core welfare.
2. **Daily Rescue Duel:** A 5-round viral Malaysian pet challenge turning adopter education and photo QA into verified micro-donations.
3. **15-Second Solo Rescuer Triage, Equity Knapsack & Drop-In `/widget.js`:** Zero-CRM triage generating a 1080×1350 WhatsApp/IG Rescue Poster PNG, counterfactual uplift tips, state-equity allocation, and a **<10 KB Shadow-DOM `<script>` embed** for PetFinder.my.
4. **4-Layer Anti-Abuse & $0/1k-MAU Unit Economics:** Protects donor matching pools at **99.83%–100% lower operating cost** than metered cloud VLM APIs.

---

## 1. Data Science & Zero-Leakage Multimodal Modeling

### Validation Hygiene & Leak Prevention
Train (**5,595** unique `RescuerID`s) and test (**1,518** `RescuerID`s) have **0 rescuer overlap**. All models strictly validate on a deterministic 5-fold `RescuerID`-grouped split (`RandomState(42)` across sorted rescuers, 0 cross-fold leakage) and intentionally omit `RescuerID` historical volume features so everyday cold-start rescuers receive unbiased predictions. For `petfinder-pawpularity-score` (**9,912** images), we group near-duplicates via 64-bit dHash connected components (**33** duplicate links grouped) inside `StratifiedGroupKFold`.

### Multi-Backbone Deep Vision & ONNX Knowledge Distillation
On Kaggle Dual Tesla T4 GPUs, we train 5-fold multi-task vision backbones jointly predicting Pawpularity (`0–100`) and all **12 manual visual flags** (`Subject Focus`, `Eyes`, `Face`, `Blur`, `Occlusion`, etc.), plus ground-truth `Dog vs Cat` species classification:

| Vision Architecture (Apache 2.0) | 5F OOF RMSE | Spearman ρ | 12-Flag AUC | Size / Species Holdout Acc |
| :--- | :---: | :---: | :---: | :--- |
| `ConvNeXt-Tiny` (`fb_in22k_ft_in1k`) | 18.5583 | 0.3978 | 0.7737 | Server Teacher |
| `Swin-Tiny` (`patch4_window7_224`) | 18.4097 | 0.4028 | 0.7507 | Server Teacher |
| **Teacher Ensemble (ConvNeXt + Swin)** | **18.1234** | **0.4279** | — | Combined Teacher |
| **Distilled `MobileNetV3-Large` ONNX** | 18.6706 | 0.3697 | 0.7584 | **8.24 MB FP16W · 98.54% Species (`0.9985` AUC)** |

Compressing large FP32 initializers to FP16 with explicit `Cast` nodes halves download weight (`16.4 MB → 8.24 MB`, ORT-vs-PyTorch diff `0.03064`) while keeping pure FP32 WebAssembly SIMD compatibility across browsers (`11.61 ms` ONNX Runtime CPU).

### Multimodal Adoption Risk Ablation, 5-Class Ordinal Survival & Calibration
| Model Stage (Strict 5F `RescuerID` CV) | Target Runtime | OOF ROC-AUC | ECE-10 | Brier |
| :--- | :--- | :---: | :---: | :---: |
| *1. Naive Random SKF (Leaky Reference Trap)* | *Invalid baseline* | *0.77871* | — | — |
| 2. Embed Pill Logistic (7 features) | `/widget.js` (<10 KB) | 0.6801 | — | — |
| 3. Zero-History Tabular + EN/BM/CJK LightGBM | Browser tabular | 0.7502 | — | — |
| **4. Browser Multimodal (ONNX + Text Ridge + 16 Visual PCs + LightGBM)** | **Deployed `$0/mo` Edge** | **0.76827** | **0.00860** | **0.16406** |
| **5. Server Multimodal Stack (ConvNeXt/Swin + GCP JSON + CatBoost/LGB/XGB)** | Cloud batch | **0.77601** | **0.00658** | **0.16196** |

Adding client-side ONNX visual outputs & 16 visual PCs to browser trees yields **+0.01807 AUC** over tabular-only (800-rep paired rescuer-cluster bootstrap 95% CI `[0.00986, 0.02604]`, `p = 0.00125`), and 3 cumulative LightGBM ordinal horizon stages (`>=1`, `>=2`, `>=3` anchored on `>100d`) cut 5-class OOF LogLoss from `1.38705` (heuristic) to **`1.35594`** (**OOF QWK = `0.2763`**). Calibrating logits strictly within training folds via Platt scaling + 64-knot Isotonic Regression achieves **ECE-10 = 0.00860**. Across all **50/50** held-out vectors and 220 exported LightGBM trees, Python-vs-JS raw margin parity matches within **`9.80e-7`** (`0` tie divergences), and fresh-data CPU LightGBM retraining (FAQ #772118) finishes in **`1.31s`**.

### Confounding & Fairness Audits
Unstratified data creates a stark **Simpson's Paradox** risk: `Sterilized = Yes` pets show **41.6%** `>100d` waits versus **21.4%** for `Sterilized = No` (`+20.2 pp`) purely because **53% (7,952)** of listings are puppies/kittens `<= 3 months` (`16.0%` unsterilized wait rate before surgery age). Stratifying by age shrinks the gap (`4–11m`: `39.8%` vs `32.9%`; `12–35m`: `46.3%` vs `36.7%`; `36m+`: `40.2%` vs `28.6%`), and reflects shelter duration-biased sterilization rather than surgical harm. Subgroup calibration parity stays tight across Dogs (`0.7726` AUC, `0.9%` gap), Cats (`0.7611` AUC, `0.28%` gap), Dark Coats (`0.7444` AUC, `0.91%` gap), and Seniors `>=60m` (`0.7502` AUC, `1.15%` gap).

---

## 2. Product Viability, Incentives & PetFinder.my Integration
FurGood AI eliminates physical fulfillment logistics via digital Malaysian payment rails and zero-cost tools:
- **Community Engagement ($0 to Rescuers):** One-tap 1080×1350 WhatsApp Rescue Flyers, EN/BM switch, live 320-term EN/BM Text Ridge story telemetry, counterfactual checklists, and *Daily Rescue Duel* share grids drive organic sharing where adoptions actually occur.
- **Optional Premium Feature (`PawStudio Supporter Pass` & DuitNow QR Checkout):** Core welfare triage stays free permanently. Optional RM 5–350 sandbox passes run via an interactive DuitNow QR/FPX checkout modal persisted to a `$0/mo` **Vercel Blob (`sin1`)** ledger, unlocking multi-shot cover A/B ranking and Twin Collector Cards.
- **State-Equity Knapsack Allocator:** Allocates sponsor budgets across states via concave marginal wait-days avoided with tunable regional equity weights so Melaka (`58.4%`) and Negeri Sembilan (`42.7%`) aren't starved by KL/Selangor traffic.
- **Drop-In Integration (`/widget.js`):** A self-contained Shadow-DOM script renders urgency pills and instant care pledges on any PetFinder.my page without host CSS conflicts (live demo at https://furgood-ai.vercel.app/sandbox).

---

## 3. Budget Deployment & Operating Economics
By shipping all vision ONNX (`8.24 MB`), ordinal multimodal trees (`881.5 KB` raw / ~`190 KB` gzipped), poster Canvas rendering, and first-party Vercel Blob (`sin1`) free-tier storage cleanly across client + edge, variable AI compute stays **\$0.00 across every tier**:

| Scale (MAU) | Monthly AI Calls | Option 1: Cloud VLM API (`$0.008/call`) | Option 2: Micro-VPS | **FurGood Client ONNX/WASM** | Margin Saved |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 1,400 | \$23.20/mo | \$6.87/mo | **\$0.00/mo** | **100.00%** |
| 10,000 | 14,000 | \$124.00/mo | \$6.87/mo | **\$0.00/mo** | **100.00%** |
| 100,000 | 140,000 | \$1,168.00/mo | \$18.87/mo | **\$0.87/mo** | **99.93%** |
| 1,000,000 | 1,400,000 | \$11,948.00/mo | \$150.87/mo | **\$20.00/mo** | **99.83%** |

Malaysian checkout defaults to **DuitNow QR (`0.35%`)** below **`RM 285.71`** and switches to **FPX (`RM 1.00` flat)** above it (`RM 0.05` fee on a RM 15 pass vs RM 1.00). At 1,000 MAU, a conservative 1.5% *Supporter Pass* conversion (RM 10 avg) plus 35% *Daily Rescue Duel* RM 2 sponsor matches yields **~RM 850/mo (~USD 190/mo)** gross welfare funds against **\$0.00/mo** hosting and inference cost—over **99.8% net margin retained for animal care**. All deployment weights use open commercial-friendly licenses and browser trees retrain cleanly from fresh CSV dumps in **`1.31s` on CPU** without vendor lock-in.

---

## 4. Anti-Abuse Safeguards & Ethics
To protect corporate sponsor pools without blocking legitimate viral surges:
- **Layers 1–3 (Image Gates):** Rejects blank/blurred images (`Shannon entropy < 1.8` or `Laplacian variance < 14`), near-duplicate uploads via 64-bit dHash (`Hamming <= 6`), and out-of-distribution non-pet frames via the **64-D Pet Manifold Cosine Gate** (`cosP01 = 0.4085`; all 6 sample portraits score `0.549–0.662`).
- **Layer 4 (Behavioral + Bipartite Graph BotGuard):** Evaluates pointer angle entropy, inter-click cadence CV, dwell duration, device bursts, and automation flags locally and enforces `/api/ledger` HTTP `403` blocks. On a 70-day temporally disjoint account-device bipartite simulation (**1,426 train / 840 test components, 0 overlap**), our graph ensemble achieves **1.0000 ROC-AUC** (`100%` recall @ 1% FPR) and **0.0%** false blocks on legitimate `viral_human_surge` traffic versus **90.97%** false blocks from naive velocity limits.
- **Data Attribution & Compliance:** Derived from Kaggle's [PetFinder.my Adoption Prediction](https://www.kaggle.com/competitions/petfinder-adoption-prediction) and [Pawpularity Contest](https://www.kaggle.com/competitions/petfinder-pawpularity-score) datasets (PetFinder.my credited throughout); zero live PetFinder.my scraping, zero exposed raw rows or `RescuerID`s (twins use anonymized K-Means centroids, UI demos use synthetic portraits), MIT/Apache 2.0/CC BY 4.0 licensed.

**Reproducible Links:**
- Live Web App: https://furgood-ai.vercel.app
- Interactive Widget Sandbox: https://furgood-ai.vercel.app/sandbox
- Public GitHub Repository: https://github.com/sai-surreddy/furgood-ai
- Public Verification Notebook: https://www.kaggle.com/code/saisurreddy/furgood-ai-verification-showcase
- 3-Minute Demo Video: `https://PLACEHOLDER_YOUTUBE_URL`
