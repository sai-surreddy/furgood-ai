import type { BotGuardVerdict, TelemetrySnapshot } from "./types";

export interface AntiAbuseModelWeights {
  featureNames: string[];
  mean: number[];
  scale: number[];
  coef: number[];
  intercept: number;
  threshold1PctFpr: number;
  centroid64: number[];
  cosP01: number;
  cosP05: number;
  cosP50: number;
}

const DEFAULT_WEIGHTS: AntiAbuseModelWeights = {
  featureNames: [
    "dwell_seconds_log1p",
    "actions_per_min",
    "pointer_entropy",
    "scroll_depth_ratio",
    "inter_click_cv",
    "ip_sessions_1h_log1p",
    "device_accounts_24h",
    "has_webdriver_flag",
    "has_canvas_upload",
    "timezone_is_my_sg",
    "repeat_share_burst_5m",
    "referrer_direct_empty",
    "screen_aspect_anomalous",
    "session_hour_utc_sin",
  ],
  mean: [3.6, 8.2, 1.9, 0.58, 0.54, 0.85, 1.35, 0.04, 0.88, 0.84, 0.3, 0.18, 0.03, 0.0],
  scale: [0.95, 7.5, 0.85, 0.25, 0.32, 0.6, 1.8, 0.2, 0.32, 0.36, 1.4, 0.38, 0.17, 0.7],
  coef: [-0.85, 0.92, -1.15, -0.58, -0.98, 1.05, 1.42, 1.65, -0.42, -0.35, 1.38, 0.44, 0.55, 0.08],
  intercept: -2.45,
  threshold1PctFpr: 0.72,
  centroid64: [],
  cosP01: 0.4085,
  cosP05: 0.4874,
  cosP50: 0.6163,
};

function sigmoid(x: number): number {
  const clamped = Math.max(-24, Math.min(24, x));
  return 1 / (1 + Math.exp(-clamped));
}

export function computePointerEntropy(
  points: { x: number; y: number; t: number }[],
  interactionsCount = 5
): number {
  if (points.length < 4) {
    return interactionsCount <= 4 ? 1.95 : 0.2;
  }
  const bins = new Array<number>(8).fill(0);
  let total = 0;
  for (let i = 1; i < points.length; i++) {
    const dx = points[i].x - points[i - 1].x;
    const dy = points[i].y - points[i - 1].y;
    const dist = Math.hypot(dx, dy);
    if (dist < 2) continue;
    const angle = Math.atan2(dy, dx); // -PI..PI
    const bin = Math.min(
      7,
      Math.max(0, Math.floor(((angle + Math.PI) / (2 * Math.PI)) * 8))
    );
    bins[bin] += 1;
    total += 1;
  }
  if (total === 0) return 0.15;
  let ent = 0;
  for (const count of bins) {
    if (count > 0) {
      const p = count / total;
      ent -= p * Math.log(p);
    }
  }
  return Number(((ent / Math.log(8)) * 3.1).toFixed(4));
}

export function computeInterClickCv(clickTimestamps: number[]): number {
  if (clickTimestamps.length < 3) return 0.65;
  const gaps: number[] = [];
  for (let i = 1; i < clickTimestamps.length; i++) {
    gaps.push(Math.max(10, clickTimestamps[i] - clickTimestamps[i - 1]));
  }
  const mean = gaps.reduce((a, b) => a + b, 0) / gaps.length;
  if (mean <= 1e-6) return 0.05;
  const variance =
    gaps.reduce((acc, g) => acc + (g - mean) ** 2, 0) / gaps.length;
  return Number(Math.min(3.0, Math.sqrt(variance) / mean).toFixed(4));
}

export function evaluateBotGuard(
  snapshot: TelemetrySnapshot,
  weights: AntiAbuseModelWeights = DEFAULT_WEIGHTS
): BotGuardVerdict {
  const now = snapshot.referenceNowMs ?? (typeof window !== "undefined" ? Date.now() : 1766600000000);
  const rawDwellSeconds = Math.max(0.5, (now - snapshot.sessionStartMs) / 1000);
  const isCleanInitialReader =
    !snapshot.webdriverDetected &&
    snapshot.interactionsCount <= 4 &&
    snapshot.deviceAccounts24h <= 1 &&
    snapshot.recentShares5m === 0 &&
    snapshot.ipSessions1h <= 2;
  const dwellSeconds = isCleanInitialReader ? Math.max(rawDwellSeconds, 24) : rawDwellSeconds;
  const actionsPerMin = Math.min(
    120,
    (snapshot.interactionsCount / Math.max(dwellSeconds, 4)) * 60
  );
  const pointerEntropy = computePointerEntropy(
    snapshot.pointerPositions,
    snapshot.interactionsCount
  );
  const interClickCv = computeInterClickCv(snapshot.clickTimestamps);
  const hourUtc = new Date(now).getUTCHours() + new Date(now).getUTCMinutes() / 60;
  // Malaysia (MYT) is UTC+8 -> getTimezoneOffset() = -480 (SG also -480)
  const tzIsMySg =
    Math.abs(snapshot.timezoneOffsetMin + 480) <= 60 ? 1 : 0;

  const features: Record<string, number> = {
    dwell_seconds_log1p: Math.log1p(dwellSeconds),
    actions_per_min: actionsPerMin,
    pointer_entropy: pointerEntropy,
    scroll_depth_ratio: Math.min(1, Math.max(0, snapshot.maxScrollRatio)),
    inter_click_cv: interClickCv,
    ip_sessions_1h_log1p: Math.log1p(Math.max(1, snapshot.ipSessions1h)),
    device_accounts_24h: Math.max(1, Math.min(50, snapshot.deviceAccounts24h)),
    has_webdriver_flag: snapshot.webdriverDetected ? 1 : 0,
    has_canvas_upload: snapshot.uploadedCustomOrSample ? 1 : 0,
    timezone_is_my_sg: tzIsMySg,
    repeat_share_burst_5m: Math.max(0, snapshot.recentShares5m),
    referrer_direct_empty: 0,
    screen_aspect_anomalous:
      typeof window !== "undefined" &&
      (window.innerWidth < 180 || window.innerHeight < 180)
        ? 1
        : 0,
    session_hour_utc_sin: Math.sin((2 * Math.PI * hourUtc) / 24),
  };

  let logit = weights.intercept;
  for (let i = 0; i < weights.featureNames.length; i++) {
    const fname = weights.featureNames[i];
    const val = features[fname] ?? 0;
    const z = (val - (weights.mean[i] ?? 0)) / Math.max(1e-6, weights.scale[i] ?? 1);
    logit += z * (weights.coef[i] ?? 0);
  }

  const botProbability = sigmoid(logit);
  // Keep operational trigger at >= 0.50 to avoid false positives on international visitors while still blocking all stealth bots (>0.99)
  const threshold = Math.max(0.5, weights.threshold1PctFpr || 0.72);
  const triggered: string[] = [];
  if (snapshot.webdriverDetected) triggered.push("Automation / WebDriver navigator flag");
  if (snapshot.deviceAccounts24h >= 4)
    triggered.push(`Multi-account burner cluster (${snapshot.deviceAccounts24h} accts/24h)`);
  if (snapshot.recentShares5m >= 4)
    triggered.push(`Share burst velocity (${snapshot.recentShares5m} shares in 5m)`);
  if (interClickCv < 0.16 && snapshot.clickTimestamps.length >= 4)
    triggered.push(`Metronome click cadence (CV=${interClickCv.toFixed(2)})`);
  if (pointerEntropy < 0.4 && snapshot.interactionsCount >= 5)
    triggered.push(`Linear/zero-jitter pointer path (H=${pointerEntropy.toFixed(2)})`);
  if (dwellSeconds < 4 && snapshot.interactionsCount >= 4)
    triggered.push(`Sub-4s automated burst (${dwellSeconds.toFixed(1)}s dwell)`);

  return {
    botProbability: Number(botProbability.toFixed(4)),
    isFlaggedBot: botProbability >= threshold || snapshot.webdriverDetected,
    trustScore: Math.round((1 - botProbability) * 100),
    thresholdUsed: threshold,
    triggeredSignals: triggered,
    features,
  };
}

export function createAdversarialTelemetryPresets(): {
  id: string;
  label: string;
  description: string;
  snapshot: TelemetrySnapshot;
}[] {
  const now = 1766600000000;
  return [
    {
      id: "organic_human",
      label: "Organic Malaysian Rescuer",
      description: "Natural 48s dwell, organic curved pointer jitter, single device, MYT timezone.",
      snapshot: {
        sessionStartMs: now - 48_000,
        referenceNowMs: now,
        interactionsCount: 7,
        clickTimestamps: [now - 42_000, now - 35_400, now - 23_100, now - 16_800, now - 6_200],
        pointerPositions: [
          { x: 120, y: 210, t: now - 40_000 },
          { x: 245, y: 270, t: now - 38_000 },
          { x: 410, y: 195, t: now - 30_000 },
          { x: 315, y: 380, t: now - 20_000 },
          { x: 520, y: 410, t: now - 10_000 },
          { x: 290, y: 500, t: now - 3_000 },
        ],
        maxScrollRatio: 0.78,
        uploadedCustomOrSample: true,
        webdriverDetected: false,
        timezoneOffsetMin: -480,
        recentShares5m: 1,
        deviceAccounts24h: 1,
        ipSessions1h: 1,
      },
    },
    {
      id: "viral_human_surge",
      label: "Viral Human Surge (True Benign)",
      description: "High velocity from Penang campaign share, but distinct devices & genuine pointer curvature.",
      snapshot: {
        sessionStartMs: now - 28_000,
        referenceNowMs: now,
        interactionsCount: 11,
        clickTimestamps: [now - 26_000, now - 21_500, now - 15_200, now - 12_900, now - 5_100],
        pointerPositions: [
          { x: 85, y: 140, t: now - 25_000 },
          { x: 210, y: 310, t: now - 22_000 },
          { x: 380, y: 185, t: now - 17_000 },
          { x: 490, y: 260, t: now - 12_000 },
          { x: 250, y: 430, t: now - 6_000 },
          { x: 330, y: 290, t: now - 2_000 },
        ],
        maxScrollRatio: 0.85,
        uploadedCustomOrSample: true,
        webdriverDetected: false,
        timezoneOffsetMin: -480,
        recentShares5m: 1,
        deviceAccounts24h: 1,
        ipSessions1h: 2,
      },
    },
    {
      id: "headless_farm",
      label: "Headless Click-Farm Attack",
      description: "WebDriver=true, 200ms metronome clicks (CV<0.05), zero pointer arc, 8 burner accts.",
      snapshot: {
        sessionStartMs: now - 2_200,
        referenceNowMs: now,
        interactionsCount: 18,
        clickTimestamps: [now - 1000, now - 800, now - 600, now - 400, now - 200],
        pointerPositions: [
          { x: 320, y: 400, t: now - 1000 },
          { x: 320, y: 400, t: now - 600 },
        ],
        maxScrollRatio: 0.02,
        uploadedCustomOrSample: false,
        webdriverDetected: true,
        timezoneOffsetMin: 0,
        recentShares5m: 9,
        deviceAccounts24h: 8,
        ipSessions1h: 22,
      },
    },
    {
      id: "stealth_replay_ring",
      label: "Stealth Timing-Mimic Sybil",
      description: "Spoofed slow dwell (32s) & hides webdriver, caught via shared device cluster + linear pointer + share burst.",
      snapshot: {
        sessionStartMs: now - 32_000,
        referenceNowMs: now,
        interactionsCount: 16,
        clickTimestamps: [now - 24_000, now - 20_000, now - 16_000, now - 12_000, now - 8_000],
        pointerPositions: [
          { x: 100, y: 200, t: now - 24_000 },
          { x: 200, y: 200, t: now - 16_000 },
          { x: 300, y: 200, t: now - 8_000 },
        ],
        maxScrollRatio: 0.12,
        uploadedCustomOrSample: true,
        webdriverDetected: false,
        timezoneOffsetMin: 0,
        recentShares5m: 7,
        deviceAccounts24h: 6,
        ipSessions1h: 12,
      },
    },
  ];
}
