export type LanguageMode = "en" | "bm";

export type EnhancementPreset =
  | "original"
  | "golden_crop"
  | "exposure_rescue"
  | "crisp_fur"
  | "studio_glow";

export interface PetProfileInput {
  name: string;
  species: "dog" | "cat";
  ageMonths: number;
  breed1: number;
  breed2: number;
  gender: 1 | 2 | 3; // 1=Male, 2=Female, 3=Mixed
  color1: number;
  color2: number;
  color3: number;
  maturitySize: 1 | 2 | 3 | 4;
  furLength: 1 | 2 | 3;
  vaccinated: 1 | 2 | 3; // 1=Yes, 2=No, 3=Not Sure
  dewormed: 1 | 2 | 3;
  sterilized: 1 | 2 | 3;
  health: 1 | 2 | 3; // 1=Healthy, 2=Minor Injury, 3=Serious Injury
  quantity: number;
  feeRm: number;
  stateId: number;
  photoAmt: number;
  videoAmt: number;
  description: string;
}

export interface CanvasMetrics {
  lumaMean: number;
  lumaStd: number;
  lumaP05: number;
  lumaP95: number;
  dynamicRange: number;
  shadowClipRatio: number;
  highlightClipRatio: number;
  satMean: number;
  satStd: number;
  centerLuma: number;
  borderLuma: number;
  centerBorderLumaDiff: number;
  centerSat: number;
  borderSat: number;
  centerBorderSatDiff: number;
  centerSharpness: number;
  borderSharpness: number;
  sharpnessFocusRatio: number;
  edgeDensity: number;
  cageBarScore: number;
  warmthIndex: number;
  thirdsEnergy: number;
  colorEntropy: number;
  aspectRatioClamped: number;
  laplacianVar: number;
  shannonEntropy: number;
  top3ColorFrac: number;
  dHashHex: string;
  originalWidth: number;
  originalHeight: number;
}

export interface VisionOnnxResult {
  pawpularity: number;
  flagProbs: number[];
  flagLabels: { name: string; prob: number }[];
  dogProb: number;
  predictedSpecies: "dog" | "cat";
  embedding64: number[];
  manifoldCosine: number;
  maxTwinCosine?: number;
  isLikelyPet: boolean;
  oodReason: string | null;
  inferenceMs: number;
  backend: "wasm-onnx" | "canvas-fallback";
}

export interface ImageAbuseAudit {
  passed: boolean;
  layer1QualityOk: boolean;
  layer2UniqueOk: boolean;
  layer3PetManifoldOk: boolean;
  duplicateClusterMatch: string | null;
  hammingDistance: number;
  oodCosine: number;
  maxTwinCosine?: number;
  reasons: string[];
}

export interface TwinArchetypeMatch {
  clusterId: number;
  archetypeName: string;
  species: "dog" | "cat";
  breedLabel: string;
  stateName: string;
  ageBand: string;
  coatSummary: string;
  similarity: number;
  cohortAdoptedUnder30dPct: number;
  cohortLongStayPct: number;
  winningTip: string;
}

export interface CounterfactualLever {
  id: string;
  title: string;
  titleBm: string;
  actionDetail: string;
  actionDetailBm: string;
  deltaRiskPct: number; // negative means risk reduction
  estimatedDaysSaved: number;
  costRm: number;
}

export interface FeatureAttributionDriver {
  id: string;
  label: string;
  labelBm: string;
  deltaLogOdds: number;
  direction: "increases_wait" | "reduces_wait";
  summary: string;
}

export interface AdoptionRiskResult {
  pLongStayCalibrated: number; // 0..1 calibrated probability >100 days
  pLongStayRaw: number;
  riskTier: "LOW" | "MODERATE" | "HIGH" | "CRITICAL";
  expectedDaysUncapped: number;
  classProbs5: [number, number, number, number, number];
  estimatedCareCostRm: number;
  vetDeficitRm: number;
  counterfactuals: CounterfactualLever[];
  featureDrivers: FeatureAttributionDriver[];
  confoundingNote: string;
}

export interface TelemetrySnapshot {
  sessionStartMs: number;
  referenceNowMs?: number;
  interactionsCount: number;
  clickTimestamps: number[];
  pointerPositions: { x: number; y: number; t: number }[];
  maxScrollRatio: number;
  uploadedCustomOrSample: boolean;
  webdriverDetected: boolean;
  timezoneOffsetMin: number;
  recentShares5m: number;
  deviceAccounts24h: number;
  ipSessions1h: number;
}

export interface BotGuardVerdict {
  botProbability: number;
  isFlaggedBot: boolean;
  trustScore: number; // 0..100
  thresholdUsed: number;
  triggeredSignals: string[];
  features: Record<string, number>;
}

export interface TextTermMatch {
  term: string;
  weight: number;
}

export interface LedgerEntry {
  id: string;
  timestamp: string;
  type: "pledge" | "supporter_pass" | "duel_match" | "rescue_triage";
  petName: string;
  stateName: string;
  grossRm: number;
  railFeeRm: number;
  netShelterRm: number;
  paymentRail: "DuitNow QR" | "FPX" | "Card";
  verifiedHuman: boolean;
}

export interface LedgerSummary {
  count: number;
  totalGrossRm: number;
  totalNetRm: number;
  totalFeesSavedVsCardRm: number;
  blobActive: boolean;
  persistedMode: string;
  feeSavingsNote: string;
  byState: { stateName: string; netRm: number; count: number }[];
}
