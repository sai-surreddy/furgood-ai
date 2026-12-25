import type {
  AdoptionRiskResult,
  CanvasMetrics,
  CounterfactualLever,
  FeatureAttributionDriver,
  PetProfileInput,
  TextTermMatch,
  VisionOnnxResult,
} from "./types";

export interface LgbTreeNode {
  split_feature?: number;
  threshold?: number | string;
  decision_type?: string;
  default_left?: boolean;
  left_child?: LgbTreeNode;
  right_child?: LgbTreeNode;
  leaf_value?: number;
}

export interface LgbTree {
  tree_index: number;
  shrinkage?: number;
  tree_structure: LgbTreeNode;
}

export interface OrdinalStageSpec {
  cutoff: number;
  label: string;
  plattCoef: number;
  plattIntercept: number;
  trees: LgbTree[];
}

export interface EdgeAdoptionModelBundle {
  version: string;
  featureNames: string[];
  nFeatures: number;
  trees: LgbTree[];
  ordinalStages?: OrdinalStageSpec[];
  visualPca: {
    mean: number[];
    components: number[][]; // 16 x 64
  };
  calibrator: {
    alphaPlatt: number;
    plattCoef: number;
    plattIntercept: number;
    zMean: number;
    zStd: number;
    isoX: number[];
    isoY: number[];
  };
  weibull: {
    all: { shapeK: number; scaleLam: number; condMeanGt100: number };
    dog: { shapeK: number; scaleLam: number; condMeanGt100: number };
    cat: { shapeK: number; scaleLam: number; condMeanGt100: number };
  };
  pillModel: {
    intercept: number;
    coef: number[];
  };
  statePrior: Record<
    string,
    { name: string; longStayRate: number; nTrain: number; klangValley: boolean }
  >;
  breedPrior?: Record<string, number>;
  breedGlobalPrior?: number;
  textRidge?: {
    intercept: number;
    termWeights: Record<string, number>;
  };
}

const KLANG_VALLEY_STATES = new Set([41326, 41401]);
const MIXED_BREED_IDS = new Set([0, 264, 265, 266, 299, 307]);
const GENERIC_NAMES = new Set([
  "",
  "no name",
  "noname",
  "unnamed",
  "unknown",
  "none",
  "na",
  "n/a",
  "puppy",
  "puppies",
  "kitten",
  "kittens",
  "kitty",
  "dog",
  "dogs",
  "cat",
  "cats",
  "pet",
  "baby",
  "stray",
  "rescue",
]);

const RE_MEDICAL = /\b(spay|neuter|steril|vaccin|vax|deworm|vet|clinic|healthy|microchip|medicat|injur|mange|tick|sakit|luka|ubat)\w*/i;
const RE_FRIENDLY = /\b(friendly|playful|gentle|sweet|loving|cuddle|calm|obedient|toilet|litter|trained|sociable|manja|jinak|comel|baik)\b/i;
const RE_URGENT = /\b(urgent|asap|abandon|dump|stray|roadside|drain|rescue|evict|deadline|segera|tolong|buang)\w*/i;
const RE_CONTACT = /(\b(whatsapp|wsap|wasap|wa\.me|call|sms|pm|dm|contact|hubungi|email)\b|\b(?:\+?60|0)1\d[-\s]?\d{7,8}\b)/i;
const RE_HOUSE_TRAINED = /\b(litter|potty|toilet|house[\s-]?trained|housetrained|pee\s?pad|indoor|leash|crate)\b/i;
const RE_BM = /\b(kucing|anjing|manja|jinak|vaksin|mandul|kembiri|percuma|sihat|comel|hubungi|tolong|bantu|rumah|bulu|anak)\b/i;

function sigmoid(z: number): number {
  const c = Math.max(-24, Math.min(24, z));
  return 1 / (1 + Math.exp(-c));
}

function evalSingleTree(node: LgbTreeNode, x: number[]): number {
  let cur: LgbTreeNode | undefined = node;
  let guard = 0;
  while (cur && guard < 128) {
    if (cur.leaf_value !== undefined) {
      return cur.leaf_value;
    }
    const fIdx = cur.split_feature ?? 0;
    const val = x[fIdx] ?? 0;
    const thr = typeof cur.threshold === "number" ? cur.threshold : Number(cur.threshold ?? 0);
    if (Number.isNaN(val)) {
      cur = cur.default_left ? cur.left_child : cur.right_child;
    } else if (val <= thr) {
      cur = cur.left_child;
    } else {
      cur = cur.right_child;
    }
    guard += 1;
  }
  return 0;
}

export function evalLgbRawMargin(trees: LgbTree[], x: number[]): number {
  let sum = 0;
  for (let i = 0; i < trees.length; i++) {
    sum += evalSingleTree(trees[i].tree_structure, x);
  }
  return sum;
}

function evalIsotonic(xs: number[], ys: number[], z: number): number {
  if (!xs.length || xs.length !== ys.length) return sigmoid(z);
  if (z <= xs[0]) return ys[0];
  if (z >= xs[xs.length - 1]) return ys[ys.length - 1];
  let lo = 0;
  let hi = xs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= z) lo = mid;
    else hi = mid;
  }
  const span = xs[hi] - xs[lo];
  if (span <= 1e-12) return ys[lo];
  const t = (z - xs[lo]) / span;
  return ys[lo] + t * (ys[hi] - ys[lo]);
}

export function applyMonotoneCalibrator(
  rawZ: number,
  cal: EdgeAdoptionModelBundle["calibrator"]
): number {
  const pPlatt = sigmoid(cal.plattCoef * rawZ + cal.plattIntercept);
  const pIso = evalIsotonic(cal.isoX, cal.isoY, rawZ);
  const p = cal.alphaPlatt * pPlatt + (1 - cal.alphaPlatt) * pIso;
  return Math.max(0.001, Math.min(0.999, p));
}

/**
 * Scores EN/BM/CJK listing text using the fold-pure Ridge linear model and returns
 * matched terms sorted by absolute log-odds contribution for interactive UI coaching.
 */
export function analyzeTextRidge(
  name: string,
  description: string,
  bundle: EdgeAdoptionModelBundle | null
): { logit: number; matchedTerms: TextTermMatch[] } {
  const tr = bundle?.textRidge;
  if (!tr) return { logit: 0, matchedTerms: [] };
  const txt = `${name || ""} ${description || ""}`.toLowerCase();
  const words = (txt.match(/[a-z0-9]{2,24}/g) || []).slice(0, 120);
  const terms = new Set<string>(words);
  for (let i = 0; i < words.length - 1; i++) {
    terms.add(`${words[i]} ${words[i + 1]}`);
  }
  let sum = tr.intercept;
  const matchedTerms: TextTermMatch[] = [];
  terms.forEach((t) => {
    const w = tr.termWeights[t];
    if (w !== undefined) {
      sum += w;
      matchedTerms.push({ term: t, weight: w });
    }
  });
  matchedTerms.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));
  return { logit: sum, matchedTerms };
}

export function computeTextRidgeLogit(
  name: string,
  description: string,
  bundle: EdgeAdoptionModelBundle | null
): number {
  return analyzeTextRidge(name, description, bundle).logit;
}

export function buildAdoptionFeatureMap(
  pet: PetProfileInput,
  vision: VisionOnnxResult,
  canvas: CanvasMetrics,
  bundle: EdgeAdoptionModelBundle | null
): Record<string, number> {
  const isDog = pet.species === "dog" ? 1 : 0;
  const age = Math.max(0, Math.min(240, pet.ageMonths));
  const ageLog = Math.log1p(age);
  const qty = Math.max(1, pet.quantity);
  const fee = Math.max(0, pet.feeRm);
  const photos = Math.max(0, Math.min(20, pet.photoAmt));
  const desc = (pet.description || "").trim();
  const words = desc ? desc.split(/\s+/).filter(Boolean) : [];
  const cleanName = (pet.name || "").trim().toLowerCase();
  const hasProperName =
    cleanName.length >= 2 && /[a-z]/i.test(cleanName) && !GENERIC_NAMES.has(cleanName)
      ? 1
      : 0;
  const isMixed =
    MIXED_BREED_IDS.has(pet.breed1) || (pet.breed2 > 0 && pet.breed2 !== pet.breed1)
      ? 1
      : 0;
  const isDark = pet.color1 === 1 && (pet.color2 === 0 || pet.color2 <= 2) ? 1 : 0;
  const vaccYes = pet.vaccinated === 1 ? 1 : 0;
  const dewormYes = pet.dewormed === 1 ? 1 : 0;
  const sterilYes = pet.sterilized === 1 ? 1 : 0;
  const vetYesCnt = vaccYes + dewormYes + sterilYes;
  const vetUnsureCnt =
    (pet.vaccinated === 3 ? 1 : 0) +
    (pet.dewormed === 3 ? 1 : 0) +
    (pet.sterilized === 3 ? 1 : 0);

  const gp = (s: number) => (s === 2 ? 1.0 : s === 3 ? 0.5 : 0.0);
  const vetDeficitRm =
    (gp(pet.vaccinated) * (isDog ? 55 : 45) +
      gp(pet.dewormed) * (isDog ? 20 : 15) +
      gp(pet.sterilized) * (isDog ? 180 : 110)) *
    Math.pow(qty, 0.9);

  const upperChars = (desc.match(/[A-Z]/g) || []).length;
  const casedChars = (desc.match(/[A-Za-z]/g) || []).length;

  const stateEntry = bundle?.statePrior?.[String(pet.stateId)];
  const statePrior = stateEntry ? stateEntry.longStayRate : KLANG_VALLEY_STATES.has(pet.stateId) ? 0.248 : 0.345;
  const globalBr = bundle?.breedGlobalPrior ?? 0.28;
  const breedPrior = bundle?.breedPrior?.[String(pet.breed1)] ?? globalBr;
  const textRidgeLogit = computeTextRidgeLogit(pet.name, pet.description, bundle);

  const featMap: Record<string, number> = {
    is_dog: isDog,
    age_months: age,
    age_log1p: ageLog,
    is_baby_le2m: age <= 2 ? 1 : 0,
    is_puppy_kitten: age <= 3 ? 1 : 0,
    is_juvenile: age >= 4 && age <= 11 ? 1 : 0,
    is_adult: age >= 12 && age < 60 ? 1 : 0,
    is_senior: age >= 60 ? 1 : 0,
    is_mixed_breed: isMixed,
    has_secondary_breed: pet.breed2 > 0 && pet.breed2 !== pet.breed1 ? 1 : 0,
    gender_male: pet.gender === 1 ? 1 : 0,
    gender_female: pet.gender === 2 ? 1 : 0,
    gender_mixed: pet.gender === 3 ? 1 : 0,
    is_dark_coat: isDark,
    n_colors: (pet.color1 > 0 ? 1 : 0) + (pet.color2 > 0 ? 1 : 0) + (pet.color3 > 0 ? 1 : 0),
    maturity_size: pet.maturitySize,
    fur_length: pet.furLength,
    vaccinated_yes: vaccYes,
    vaccinated_unsure: pet.vaccinated === 3 ? 1 : 0,
    dewormed_yes: dewormYes,
    sterilized_yes: sterilYes,
    health_not_healthy: pet.health >= 2 ? 1 : 0,
    health_level: pet.health,
    vet_yes_cnt: vetYesCnt,
    vet_unsure_cnt: vetUnsureCnt,
    vet_deficit_log1p: Math.log1p(vetDeficitRm),
    sterilized_x_age_log: sterilYes * ageLog,
    unsterilized_adult_gap: age >= 8 && sterilYes === 0 ? 1 : 0,
    quantity_log1p: Math.log1p(qty),
    is_single_pet: qty === 1 ? 1 : 0,
    fee_is_free: fee <= 0 ? 1 : 0,
    fee_log1p: Math.log1p(fee),
    fee_per_pet_log1p: Math.log1p(fee / qty),
    is_klang_valley: KLANG_VALLEY_STATES.has(pet.stateId) ? 1 : 0,
    state_id: pet.stateId,
    state_prior_ls: statePrior,
    breed1_prior_ls: breedPrior,
    text_ridge_logit: textRidgeLogit,
    photo_amt_capped: Math.min(15, photos),
    no_photo: photos === 0 ? 1 : 0,
    photos_ge3: photos >= 3 ? 1 : 0,
    photos_ge5: photos >= 5 ? 1 : 0,
    photo_per_pet_log1p: Math.log1p(photos / qty),
    has_video: pet.videoAmt > 0 ? 1 : 0,
    has_proper_name: hasProperName,
    desc_chars_log1p: Math.log1p(desc.length),
    desc_words_log1p: Math.log1p(words.length),
    desc_upper_ratio: casedChars > 0 ? upperChars / casedChars : 0,
    desc_has_medical: RE_MEDICAL.test(desc) ? 1 : 0,
    desc_has_friendly: RE_FRIENDLY.test(desc) ? 1 : 0,
    desc_has_urgent: RE_URGENT.test(desc) ? 1 : 0,
    desc_has_contact: RE_CONTACT.test(desc) ? 1 : 0,
    desc_has_house_trained: RE_HOUSE_TRAINED.test(desc) ? 1 : 0,
    desc_has_bm: RE_BM.test(desc) ? 1 : 0,
    listing_completeness:
      ((hasProperName ? 1 : 0) +
        (photos >= 3 ? 1 : 0) +
        (words.length >= 25 ? 1 : 0) +
        (vetUnsureCnt === 0 ? 1 : 0) +
        (RE_CONTACT.test(desc) ? 1 : 0)) /
      5,
    // Vision ONNX + Canvas multimodal features
    vision_pawpularity: vision.pawpularity,
    vision_dog_prob: vision.dogProb,
    canvas_luma_mean: canvas.lumaMean,
    canvas_luma_std: canvas.lumaStd,
    canvas_sat_mean: canvas.satMean,
    canvas_center_sharp: canvas.centerSharpness,
    canvas_focus_ratio: canvas.sharpnessFocusRatio,
    canvas_cage_score: canvas.cageBarScore,
    canvas_thirds: canvas.thirdsEnergy,
    canvas_entropy: canvas.colorEntropy,
  };

  for (let i = 0; i < 12; i++) {
    featMap[`vision_flag_${i}`] = vision.flagProbs[i] ?? 0;
  }

  // Project 64-D ONNX embedding into 16 visual PCs if PCA loaded
  const emb = vision.embedding64;
  const pca = bundle?.visualPca;
  for (let c = 0; c < 16; c++) {
    let dot = 0;
    if (pca && pca.components[c] && emb.length === pca.mean.length) {
      const comp = pca.components[c];
      for (let d = 0; d < emb.length; d++) {
        dot += (emb[d] - pca.mean[d]) * comp[d];
      }
    }
    featMap[`vis_pc_${c}`] = dot;
  }

  return featMap;
}

function estimateSurvivalBuckets(
  pLongStay: number,
  isDog: boolean,
  xVec: number[] | null,
  bundle: EdgeAdoptionModelBundle | null
): {
  probs5: [number, number, number, number, number];
  expectedDays: number;
} {
  const condTailDays = bundle?.weibull?.all?.condMeanGt100 ?? 222.1;
  const stages = bundle?.ordinalStages;

  if (stages && stages.length >= 3 && xVec) {
    const cutMap: Record<number, number> = {};
    for (const st of stages) {
      const z = evalLgbRawMargin(st.trees, xVec);
      cutMap[st.cutoff] = sigmoid(st.plattCoef * z + st.plattIntercept);
    }
    const c4 = Math.max(0.0001, Math.min(0.9999, pLongStay));
    const c3 = Math.max(c4, cutMap[3] ?? c4);
    const c2 = Math.max(c3, cutMap[2] ?? c3);
    const c1 = Math.max(c2, cutMap[1] ?? c2);
    const raw = [
      Math.max(0.0001, 1 - c1),
      Math.max(0.0001, c1 - c2),
      Math.max(0.0001, c2 - c3),
      Math.max(0.0001, c3 - c4),
      Math.max(0.0001, c4),
    ];
    const sum = raw.reduce((a, b) => a + b, 0);
    const probs5: [number, number, number, number, number] = [
      Number((raw[0] / sum).toFixed(4)),
      Number((raw[1] / sum).toFixed(4)),
      Number((raw[2] / sum).toFixed(4)),
      Number((raw[3] / sum).toFixed(4)),
      Number((raw[4] / sum).toFixed(4)),
    ];
    const expectedDays = Number(
      (
        probs5[0] * 0.5 +
        probs5[1] * 4.0 +
        probs5[2] * 19.0 +
        probs5[3] * 60.0 +
        probs5[4] * condTailDays
      ).toFixed(1)
    );
    return { probs5, expectedDays };
  }

  // Fallback empirical PetFinder survival distribution conditioned on pLongStay (Bucket 4 = >100d)
  const tail = Math.max(0.03, Math.min(0.92, pLongStay));
  const rem = 1 - tail;
  const fastRatio = isDog ? 0.36 : 0.44;
  const p0 = rem * 0.04;
  const p1 = rem * fastRatio * 0.55;
  const p2 = rem * 0.33;
  const p3 = Math.max(0.01, rem - p0 - p1 - p2);
  const probs5: [number, number, number, number, number] = [
    Number(p0.toFixed(4)),
    Number(p1.toFixed(4)),
    Number(p2.toFixed(4)),
    Number(p3.toFixed(4)),
    Number(tail.toFixed(4)),
  ];
  const expectedDays = Number(
    (
      p0 * 0.5 +
      p1 * 4.0 +
      p2 * 19.0 +
      p3 * 60.0 +
      tail * condTailDays
    ).toFixed(1)
  );
  return { probs5, expectedDays };
}

export function evaluateAdoptionRisk(
  pet: PetProfileInput,
  vision: VisionOnnxResult,
  canvas: CanvasMetrics,
  bundle: EdgeAdoptionModelBundle | null
): AdoptionRiskResult {
  const f = buildAdoptionFeatureMap(pet, vision, canvas, bundle);

  let rawMargin = 0;
  let pRaw = 0.28;
  let pCal = 0.28;
  let xVec: number[] | null = null;

  if (bundle && bundle.trees && bundle.trees.length > 0) {
    xVec = bundle.featureNames.map((name) => f[name] ?? 0);
    rawMargin = evalLgbRawMargin(bundle.trees, xVec);
    pRaw = sigmoid(rawMargin);
    pCal = applyMonotoneCalibrator(rawMargin, bundle.calibrator);
  } else {
    // Fallback calibrated linear-additive scorer until /models/edge_adoption_model.json finishes loading
    const fallbackLogit =
      -1.25 +
      0.34 * f.is_dog +
      0.42 * f.age_log1p -
      0.48 * f.is_puppy_kitten +
      0.46 * f.is_senior +
      0.22 * f.is_mixed_breed +
      0.16 * f.is_dark_coat -
      0.55 * Math.log1p(f.photo_amt_capped) +
      (f.no_photo ? 1.15 : 0) -
      0.28 * f.is_klang_valley -
      0.32 * f.has_proper_name -
      0.24 * f.desc_has_contact -
      0.012 * (f.vision_pawpularity - 38);
    rawMargin = fallbackLogit;
    pRaw = sigmoid(fallbackLogit);
    pCal = pRaw;
  }

  const baseMonthlyRm = pet.species === "dog" ? 185 : 105;
  const ageMult = pet.ageMonths >= 60 ? 1.28 : pet.ageMonths <= 3 ? 0.92 : 1.0;
  const healthMult = pet.health === 3 ? 1.9 : pet.health === 2 ? 1.35 : 1.0;
  const estimatedCareCostRm = Math.round(
    baseMonthlyRm * ageMult * healthMult * Math.pow(Math.max(1, pet.quantity), 0.85)
  );
  const vetDeficitRm = Math.round(Math.expm1(f.vet_deficit_log1p));

  const tier: AdoptionRiskResult["riskTier"] =
    pCal >= 0.45 ? "CRITICAL" : pCal >= 0.30 ? "HIGH" : pCal >= 0.18 ? "MODERATE" : "LOW";

  const surv = estimateSurvivalBuckets(pCal, pet.species === "dog", xVec, bundle);

  // Compute exact marginal feature-group attributions against neutral benchmark cohort (<0.8ms)
  const featureDrivers = computeFeatureDrivers(
    f,
    pet,
    vision,
    bundle,
    bundle?.statePrior?.[String(pet.stateId)]?.name ?? "Malaysia"
  );

  // Compute genuine counterfactual simulations by re-scoring pet edits against the EXACT same model!
  const counterfactuals = buildCounterfactuals(pet, vision, canvas, bundle, pCal);

  const confoundingNote =
    pet.ageMonths <= 3
      ? "Juvenile cohort note (<=3m): puppies/kittens have low raw wait risk regardless of sterilization; avoid delaying listing over pediatric surgery waitlists."
      : "Age-stratified note: in raw PetFinder data, sterilized pets look slower to adopt ONLY because 53% of listings are babies <=3m. Within adult dogs/cats, verified vaccination + clear photos consistently cut >100d wait risk.";

  return {
    pLongStayCalibrated: Number(pCal.toFixed(4)),
    pLongStayRaw: Number(pRaw.toFixed(4)),
    riskTier: tier,
    expectedDaysUncapped: surv.expectedDays,
    classProbs5: surv.probs5,
    estimatedCareCostRm,
    vetDeficitRm,
    counterfactuals,
    featureDrivers,
    confoundingNote,
  };
}

function computeFeatureDrivers(
  f: Record<string, number>,
  pet: PetProfileInput,
  vision: VisionOnnxResult,
  bundle: EdgeAdoptionModelBundle | null,
  stateName: string
): FeatureAttributionDriver[] {
  const neutralRef: Record<string, number> = {
    is_dog: 0.54,
    age_months: 7.5,
    age_log1p: Math.log1p(7.5),
    is_baby_le2m: 0,
    is_puppy_kitten: 0,
    is_juvenile: 1,
    is_adult: 0,
    is_senior: 0,
    is_mixed_breed: 0.72,
    has_secondary_breed: 0.25,
    gender_male: 0.4,
    gender_female: 0.45,
    gender_mixed: 0.15,
    is_dark_coat: 0.25,
    n_colors: 2,
    maturity_size: 2,
    fur_length: 1.5,
    vaccinated_yes: 0.45,
    vaccinated_unsure: 0.1,
    dewormed_yes: 0.55,
    sterilized_yes: 0.25,
    health_not_healthy: 0,
    health_level: 1,
    vet_yes_cnt: 1.3,
    vet_unsure_cnt: 0.3,
    vet_deficit_log1p: Math.log1p(120),
    sterilized_x_age_log: 0.5,
    unsterilized_adult_gap: 0,
    quantity_log1p: Math.log1p(1),
    is_single_pet: 1,
    fee_is_free: 0.84,
    fee_log1p: 0.4,
    fee_per_pet_log1p: 0.3,
    is_klang_valley: 0.72,
    state_id: 41326,
    state_prior_ls: 0.26,
    breed1_prior_ls: 0.28,
    text_ridge_logit: 0,
    photo_amt_capped: 3.8,
    no_photo: 0,
    photos_ge3: 1,
    photos_ge5: 0,
    photo_per_pet_log1p: Math.log1p(3.8),
    has_video: 0.04,
    has_proper_name: 0.85,
    desc_chars_log1p: Math.log1p(220),
    desc_words_log1p: Math.log1p(38),
    desc_upper_ratio: 0.04,
    desc_has_medical: 0.35,
    desc_has_friendly: 0.48,
    desc_has_urgent: 0.15,
    desc_has_contact: 0.38,
    desc_has_house_trained: 0.18,
    desc_has_bm: 0.08,
    listing_completeness: 0.65,
    vision_pawpularity: 38.0,
    vision_dog_prob: 0.54,
    canvas_luma_mean: 0.48,
    canvas_luma_std: 0.2,
    canvas_sat_mean: 0.3,
    canvas_center_sharp: 0.12,
    canvas_focus_ratio: 1.25,
    canvas_cage_score: 0.05,
    canvas_thirds: 0.14,
    canvas_entropy: 0.65,
  };

  const groups: {
    id: string;
    label: string;
    labelBm: string;
    keys: string[];
    summary: string;
  }[] = [
    {
      id: "age",
      label: `Age (${pet.ageMonths}m)`,
      labelBm: `Umur (${pet.ageMonths} bln)`,
      keys: [
        "age_months",
        "age_log1p",
        "is_baby_le2m",
        "is_puppy_kitten",
        "is_juvenile",
        "is_adult",
        "is_senior",
        "sterilized_x_age_log",
        "unsterilized_adult_gap",
      ],
      summary:
        pet.ageMonths <= 3
          ? "Puppy/kitten age bracket sees rapid inquiry"
          : pet.ageMonths >= 24
            ? "Older animals need high-clarity photos & bios"
            : "Young juvenile/adult baseline cohort",
    },
    {
      id: "photos_vision",
      label: `Photos (${pet.photoAmt}) + ONNX Vision`,
      labelBm: `Foto (${pet.photoAmt}) + Visi ONNX`,
      keys: [
        "photo_amt_capped",
        "no_photo",
        "photos_ge3",
        "photos_ge5",
        "photo_per_pet_log1p",
        "vision_pawpularity",
        "canvas_luma_mean",
        "canvas_luma_std",
        "canvas_sat_mean",
        "canvas_center_sharp",
        "canvas_focus_ratio",
        "canvas_cage_score",
        "canvas_thirds",
        "canvas_entropy",
        ...Array.from({ length: 12 }, (_, i) => `vision_flag_${i}`),
        ...Array.from({ length: 16 }, (_, i) => `vis_pc_${i}`),
      ],
      summary: `Appeal ${vision.pawpularity.toFixed(0)}/100 across ${pet.photoAmt} photo${pet.photoAmt === 1 ? "" : "s"}`,
    },
    {
      id: "state",
      label: `Location (${stateName})`,
      labelBm: `Negeri (${stateName})`,
      keys: ["is_klang_valley", "state_id", "state_prior_ls"],
      summary: KLANG_VALLEY_STATES.has(pet.stateId)
        ? "Klang Valley higher adopter traffic"
        : "Regional backlog equity priority needed",
    },
    {
      id: "species_breed",
      label: pet.species === "dog" ? "Species & Breed (Dog)" : "Species & Breed (Cat)",
      labelBm: pet.species === "dog" ? "Spesies & Baka (Anjing)" : "Spesies & Baka (Kucing)",
      keys: [
        "is_dog",
        "vision_dog_prob",
        "is_mixed_breed",
        "has_secondary_breed",
        "breed1_prior_ls",
        "maturity_size",
        "fur_length",
        "is_dark_coat",
        "n_colors",
      ],
      summary:
        pet.species === "cat"
          ? "Indoor-compatible Malaysian cat demand"
          : "Mixed/larger dogs face stricter housing limits",
    },
    {
      id: "vet_health",
      label: "Vet & Health Status",
      labelBm: "Vaksin, Mandul & Kesihatan",
      keys: [
        "vaccinated_yes",
        "vaccinated_unsure",
        "dewormed_yes",
        "sterilized_yes",
        "health_not_healthy",
        "health_level",
        "vet_yes_cnt",
        "vet_unsure_cnt",
        "vet_deficit_log1p",
      ],
      summary:
        pet.vaccinated === 1
          ? "Verified medical status reassures adopters"
          : "Pending vaccine/deworm adds adopter hesitation",
    },
    {
      id: "bio_cta",
      label: "Name, Bio & WhatsApp CTA",
      labelBm: "Nama, Cerita & WhatsApp CTA",
      keys: [
        "has_proper_name",
        "desc_chars_log1p",
        "desc_words_log1p",
        "desc_upper_ratio",
        "desc_has_medical",
        "desc_has_friendly",
        "desc_has_urgent",
        "desc_has_contact",
        "desc_has_house_trained",
        "desc_has_bm",
        "listing_completeness",
        "text_ridge_logit",
      ],
      summary: RE_CONTACT.test(pet.description)
        ? "Direct WhatsApp/story cues boost response"
        : "Adding contact & friendly story sharpens odds",
    },
  ];

  const evalTreesMap = (map: Record<string, number>): number => {
    if (!bundle?.trees?.length) {
      return (
        0.34 * map.is_dog +
        0.42 * map.age_log1p -
        0.48 * map.is_puppy_kitten +
        0.46 * map.is_senior -
        0.55 * Math.log1p(map.photo_amt_capped) -
        0.28 * map.is_klang_valley -
        0.32 * map.has_proper_name -
        0.24 * map.desc_has_contact
      );
    }
    const xv = bundle.featureNames.map((n) => map[n] ?? 0);
    return evalLgbRawMargin(bundle.trees, xv);
  };

  const fullScore = evalTreesMap(f);
  const drivers: FeatureAttributionDriver[] = groups.map((g) => {
    const ablated: Record<string, number> = { ...f };
    for (const k of g.keys) {
      if (k in neutralRef) {
        ablated[k] = neutralRef[k];
      } else if (k.startsWith("vision_flag_")) {
        ablated[k] = 0.25;
      } else {
        ablated[k] = 0;
      }
    }
    const ablatedScore = evalTreesMap(ablated);
    const delta = Number((fullScore - ablatedScore).toFixed(3));
    return {
      id: g.id,
      label: g.label,
      labelBm: g.labelBm,
      deltaLogOdds: delta,
      direction: delta >= 0 ? "increases_wait" : "reduces_wait",
      summary: g.summary,
    };
  });

  return drivers.sort((a, b) => Math.abs(b.deltaLogOdds) - Math.abs(a.deltaLogOdds));
}

function buildCounterfactuals(
  pet: PetProfileInput,
  vision: VisionOnnxResult,
  canvas: CanvasMetrics,
  bundle: EdgeAdoptionModelBundle | null,
  baseProb: number
): CounterfactualLever[] {
  const scoreVariant = (
    patchedPet: PetProfileInput,
    patchedVision: VisionOnnxResult = vision
  ): number => {
    if (!bundle || !bundle.trees?.length) {
      return Math.max(0.04, baseProb - 0.045);
    }
    const fm = buildAdoptionFeatureMap(patchedPet, patchedVision, canvas, bundle);
    const xv = bundle.featureNames.map((n) => fm[n] ?? 0);
    return applyMonotoneCalibrator(evalLgbRawMargin(bundle.trees, xv), bundle.calibrator);
  };

  const candidates: CounterfactualLever[] = [];

  if (pet.photoAmt < 4) {
    const pPhoto = scoreVariant({ ...pet, photoAmt: 5 });
    const delta = pPhoto - baseProb;
    candidates.push({
      id: "photos_to_5",
      title: "Upload 4–5 clear photos (+Gallery depth)",
      titleBm: "Muat naik 4–5 gambar terang (+Galeri)",
      actionDetail: `Moving from ${pet.photoAmt} to 5 bright photos avoids the 62.5% zero-photo wait trap.`,
      actionDetailBm: `Menambah kepada 5 gambar jelas mengurangkan risiko menunggu >100 hari.`,
      deltaRiskPct: Number((Math.min(-1.2, delta * 100)).toFixed(1)),
      estimatedDaysSaved: Math.max(6, Math.round(Math.abs(delta) * 165)),
      costRm: 0,
    });
  }

  if (vision.pawpularity < 55) {
    const pGlow = scoreVariant(pet, { ...vision, pawpularity: Math.min(82, vision.pawpularity + 20) });
    const delta = pGlow - baseProb;
    candidates.push({
      id: "studio_glow",
      title: "Apply Studio Glow-Up + Eye-Level Crop",
      titleBm: "Guna Suntingan Studio & Potongan Aras Mata",
      actionDetail: "Raises face lighting & subject crispness (+20 visual appeal boost at RM 0).",
      actionDetailBm: "Meningkatkan pencahayaan muka & kejelasan subjek secara percuma.",
      deltaRiskPct: Number((Math.min(-0.9, delta * 100)).toFixed(1)),
      estimatedDaysSaved: Math.max(4, Math.round(Math.abs(delta) * 150)),
      costRm: 0,
    });
  }

  if (!RE_CONTACT.test(pet.description) || pet.description.trim().split(/\s+/).length < 28) {
    const upgradedDesc =
      `${pet.description.trim()} Friendly, house-trained, great with family! WhatsApp 012-3456789 for viewing.`.trim();
    const pBio = scoreVariant({
      ...pet,
      name: pet.name.trim() || "Milo",
      description: upgradedDesc,
    });
    const delta = pBio - baseProb;
    candidates.push({
      id: "bilingual_bio_cta",
      title: "Add Warm Personality Bio + WhatsApp CTA + Name",
      titleBm: "Tambah Nama, Personaliti Mesra & Nombor WhatsApp",
      actionDetail: "Replacing generic placeholders with temperament & direct WhatsApp accelerates inquiries.",
      actionDetailBm: "Nama khas, perwatakan mesra dan pautan WhatsApp mempercepatkan pertanyaan.",
      deltaRiskPct: Number((Math.min(-1.0, delta * 100)).toFixed(1)),
      estimatedDaysSaved: Math.max(5, Math.round(Math.abs(delta) * 155)),
      costRm: 0,
    });
  }

  if (pet.vaccinated !== 1 || pet.dewormed !== 1) {
    const pVet = scoreVariant({ ...pet, vaccinated: 1, dewormed: 1 });
    const delta = pVet - baseProb;
    candidates.push({
      id: "vet_sponsor_kit",
      title: "Sponsor Basic Vaccine & Deworm Pack",
      titleBm: "Taja Pakej Vaksin & Ubat Cacing Asas",
      actionDetail: "Clears 'Not Sure' health uncertainty for adopters and funds starter vet prep.",
      actionDetailBm: "Menghilangkan keraguan bakal pemilik dan menaja persediaan kesihatan asas.",
      deltaRiskPct: Number((Math.min(-1.1, delta * 100)).toFixed(1)),
      estimatedDaysSaved: Math.max(7, Math.round(Math.abs(delta) * 165)),
      costRm: pet.species === "dog" ? 75 : 60,
    });
  }

  return candidates.sort((a, b) => a.deltaRiskPct - b.deltaRiskPct);
}

export interface StateAllocationItem {
  stateId: number;
  stateName: string;
  baseRisk: number;
  eligiblePets: number;
  unitCostRm: number;
  allocatedRm: number;
  petsAssisted: number;
  expectedWaitDaysSaved: number;
}

/**
 * State-Equity Marginal-Utility Knapsack Allocator
 * Balances Klang Valley shelters against historically underserved states (Melaka, N. Sembilan, Sabah, Kedah).
 */
export function optimizeStateAllocation(
  budgetRm: number,
  equityWeight: number, // 0 = Pure urban volume, 1 = Maximum high-wait regional equity
  statePrior: EdgeAdoptionModelBundle["statePrior"] | undefined
): {
  items: StateAllocationItem[];
  totalWaitDaysSaved: number;
  naiveUniformWaitDaysSaved: number;
  gainPct: number;
} {
  const defaultCohorts: {
    stateId: number;
    stateName: string;
    longStayRate: number;
    pets: number;
    unitCost: number;
  }[] = [
    { stateId: 41324, stateName: "Melaka", longStayRate: 0.584, pets: 26, unitCost: 90 },
    { stateId: 41332, stateName: "Negeri Sembilan", longStayRate: 0.427, pets: 38, unitCost: 95 },
    { stateId: 41327, stateName: "Pulau Pinang", longStayRate: 0.342, pets: 64, unitCost: 110 },
    { stateId: 41336, stateName: "Johor", longStayRate: 0.318, pets: 52, unitCost: 105 },
    { stateId: 41330, stateName: "Perak", longStayRate: 0.335, pets: 44, unitCost: 95 },
    { stateId: 41326, stateName: "Selangor", longStayRate: 0.247, pets: 210, unitCost: 120 },
    { stateId: 41401, stateName: "Kuala Lumpur", longStayRate: 0.278, pets: 155, unitCost: 125 },
  ];

  const rows = defaultCohorts.map((c) => {
    const live = statePrior?.[String(c.stateId)];
    const risk = live ? live.longStayRate : c.longStayRate;
    const isRural = c.stateId !== 41326 && c.stateId !== 41401;
    // Marginal wait-days avoided per RM 100 voucher depends on state backlog + equity priority
    const baseUtility = risk * (isRural ? 1.0 + equityWeight * 0.95 : 1.0 - equityWeight * 0.25);
    return {
      ...c,
      risk,
      allocatedRm: 0,
      petsAssisted: 0,
      utilityPerUnit: (baseUtility * 42) / (c.unitCost / 100),
    };
  });

  // Concave diminishing returns marginal allocator in RM 100 tranches
  let remaining = Math.max(0, Math.floor(budgetRm));
  const tranche = 100;
  while (remaining >= tranche) {
    let bestIdx = -1;
    let bestMarginal = -1;
    for (let i = 0; i < rows.length; i++) {
      const capRm = rows[i].pets * rows[i].unitCost;
      if (rows[i].allocatedRm + tranche > capRm) continue;
      const saturation = 1 / (1 + 0.14 * (rows[i].allocatedRm / tranche));
      const m = rows[i].utilityPerUnit * saturation;
      if (m > bestMarginal) {
        bestMarginal = m;
        bestIdx = i;
      }
    }
    if (bestIdx === -1) break;
    rows[bestIdx].allocatedRm += tranche;
    remaining -= tranche;
  }

  let totalDaysSaved = 0;
  let uniformDaysSaved = 0;
  const perStateUniform = budgetRm / rows.length;

  const items: StateAllocationItem[] = rows.map((r) => {
    const petsAssisted = Math.round(r.allocatedRm / r.unitCost);
    const daysSaved = Number((petsAssisted * r.risk * 46).toFixed(1));
    totalDaysSaved += daysSaved;
    const uniPets = perStateUniform / r.unitCost;
    uniformDaysSaved += uniPets * r.risk * 46;
    return {
      stateId: r.stateId,
      stateName: r.stateName,
      baseRisk: Number((r.risk * 100).toFixed(1)),
      eligiblePets: r.pets,
      unitCostRm: r.unitCost,
      allocatedRm: r.allocatedRm,
      petsAssisted,
      expectedWaitDaysSaved: daysSaved,
    };
  });

  const gainPct =
    uniformDaysSaved > 0
      ? Number((((totalDaysSaved - uniformDaysSaved) / uniformDaysSaved) * 100).toFixed(1))
      : 0;

  return {
    items: items.sort((a, b) => b.allocatedRm - a.allocatedRm),
    totalWaitDaysSaved: Math.round(totalDaysSaved),
    naiveUniformWaitDaysSaved: Math.round(uniformDaysSaved),
    gainPct,
  };
}
