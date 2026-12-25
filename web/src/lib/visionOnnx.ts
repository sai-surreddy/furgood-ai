"use client";

import type {
  CanvasMetrics,
  EnhancementPreset,
  ImageAbuseAudit,
  VisionOnnxResult,
} from "./types";
import type { AntiAbuseModelWeights } from "./botGuard";
import type { TwinIndexCluster } from "./sampleCatalogue";

export const PAW_FLAG_NAMES = [
  "Subject Focus",
  "Eyes Visible",
  "Face Clear",
  "Close Portrait",
  "Action / Pose",
  "Accessory",
  "Group Photo",
  "Collage",
  "Human in Frame",
  "Occlusion / Cage",
  "Text / Overlay",
  "Blurry",
] as const;

let ortSessionPromise: Promise<unknown> | null = null;
let ortModulePromise: Promise<typeof import("onnxruntime-web/wasm")> | null = null;

function sigmoid(x: number): number {
  const c = Math.max(-20, Math.min(20, x));
  return 1 / (1 + Math.exp(-c));
}

/**
 * Loads onnxruntime-web WASM cleanly from same-origin /public/ort/ with zero external CDN calls.
 */
async function getOnnxSession(): Promise<{
  ort: typeof import("onnxruntime-web/wasm");
  session: import("onnxruntime-web/wasm").InferenceSession;
} | null> {
  if (typeof window === "undefined") return null;
  try {
    if (!ortModulePromise) {
      ortModulePromise = import("onnxruntime-web/wasm");
    }
    const ort = await ortModulePromise;
    ort.env.wasm.wasmPaths = "/ort/";
    ort.env.wasm.numThreads = 1;

    if (!ortSessionPromise) {
      ortSessionPromise = ort.InferenceSession.create(
        "/models/furgood_vision_fp16w.onnx?v=v5",
        {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        }
      );
    }
    const session = (await ortSessionPromise) as import("onnxruntime-web/wasm").InferenceSession;
    return { ort, session };
  } catch {
    ortSessionPromise = null;
    return null;
  }
}

export function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not decode image"));
    img.src = src;
  });
}

/**
 * Guarded HTML5 Canvas Enhancement (Zero cloud GPU cost):
 * Avoids highlight blowout on already-bright portraits via adaptive brightness damping.
 */
export function renderEnhancedCanvasDataUrl(
  img: HTMLImageElement,
  preset: EnhancementPreset,
  metrics?: CanvasMetrics
): string {
  const targetMax = 768;
  const scale = Math.min(1, targetMax / Math.max(img.width, img.height));
  const outW = Math.max(64, Math.round(img.width * scale));
  const outH = Math.max(64, Math.round(img.height * scale));

  const canvas = document.createElement("canvas");
  canvas.width = outW;
  canvas.height = outH;
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";

  if (preset === "original") {
    ctx.drawImage(img, 0, 0, outW, outH);
    return canvas.toDataURL("image/jpeg", 0.92);
  }

  // Golden Crop (subject center 84% framing) + aspect preservation
  let sx = 0;
  let sy = 0;
  let sw = img.width;
  let sh = img.height;
  if (preset === "golden_crop" || preset === "studio_glow") {
    const cropFrac = 0.86;
    sw = Math.round(img.width * cropFrac);
    sh = Math.round(img.height * cropFrac);
    sx = Math.round((img.width - sw) / 2);
    sy = Math.round((img.height - sh) * 0.44); // bias slightly upper towards face/eyes
  }

  // Guarded exposure/contrast: protect highlights if already bright (p95 > 0.86)
  const overexposedRisk = metrics ? metrics.highlightClipRatio > 0.06 || metrics.lumaMean > 0.66 : false;
  let brightness = 1.0;
  let contrast = 1.0;
  let saturate = 1.0;

  if (preset === "exposure_rescue") {
    brightness = overexposedRisk ? 0.98 : 1.18;
    contrast = 1.09;
    saturate = 1.06;
  } else if (preset === "crisp_fur") {
    brightness = overexposedRisk ? 1.0 : 1.05;
    contrast = 1.14;
    saturate = 1.09;
  } else if (preset === "studio_glow") {
    brightness = overexposedRisk ? 0.97 : 1.12;
    contrast = 1.12;
    saturate = 1.11;
  }

  ctx.filter = `brightness(${brightness}) contrast(${contrast}) saturate(${saturate})`;
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, outW, outH);
  ctx.filter = "none";

  // Subtle unsharp-mask / fur crispness pass for crisp_fur or studio_glow
  if (preset === "crisp_fur" || preset === "studio_glow") {
    const imageData = ctx.getImageData(0, 0, outW, outH);
    const d = imageData.data;
    const copy = new Uint8ClampedArray(d);
    const strength = preset === "studio_glow" ? 0.24 : 0.34;
    const stride = outW * 4;
    for (let y = 1; y < outH - 1; y++) {
      for (let x = 1; x < outW - 1; x++) {
        const idx = (y * outW + x) * 4;
        for (let c = 0; c < 3; c++) {
          const lap =
            4 * copy[idx + c] -
            copy[idx - 4 + c] -
            copy[idx + 4 + c] -
            copy[idx - stride + c] -
            copy[idx + stride + c];
          d[idx + c] = Math.max(0, Math.min(255, copy[idx + c] + strength * lap));
        }
      }
    }
    ctx.putImageData(imageData, 0, 0);
  }

  return canvas.toDataURL("image/jpeg", 0.92);
}

/**
 * Computes exact 64x64 deterministic Canvas CV metrics, Laplacian sharpness,
 * Shannon luma entropy, and 64-bit difference hash (dHash) for Layer 1 & 2 Anti-Abuse.
 */
export function extractCanvasMetricsAndTensor(img: HTMLImageElement): {
  metrics: CanvasMetrics;
  chw224: Float32Array;
} {
  // 1. 64x64 Grid for fast deterministic CV + Layer 1 Entropy/Laplacian
  // Fill neutral off-white first so transparent PNG icons don't flatten onto solid black (#000000).
  const G = 64;
  const c64 = document.createElement("canvas");
  c64.width = G;
  c64.height = G;
  const ctx64 = c64.getContext("2d");
  if (!ctx64) throw new Error("Canvas context unavailable");
  ctx64.fillStyle = "#FAF8F5";
  ctx64.fillRect(0, 0, G, G);
  ctx64.drawImage(img, 0, 0, G, G);
  const rgba64 = ctx64.getImageData(0, 0, G, G).data;

  const nPix = G * G;
  const luma = new Float32Array(nPix);
  const sat = new Float32Array(nPix);
  const lumaBins = new Int32Array(32);
  const hist64 = new Int32Array(64);
  const bucket512 = new Int32Array(512);

  const cLo = G >> 2;
  const cHi = G - cLo;
  let lumaSum = 0;
  let satSum = 0;
  let warmSum = 0;
  let shadowCnt = 0;
  let hiCnt = 0;
  let cLumaSum = 0;
  let cSatSum = 0;
  let cCnt = 0;
  let bLumaSum = 0;
  let bSatSum = 0;
  let bCnt = 0;

  for (let y = 0; y < G; y++) {
    const inY = y >= cLo && y < cHi;
    for (let x = 0; x < G; x++) {
      const i = y * G + x;
      const p = i * 4;
      const r = rgba64[p] / 255;
      const g = rgba64[p + 1] / 255;
      const b = rgba64[p + 2] / 255;
      const yVal = 0.299 * r + 0.587 * g + 0.114 * b;
      const mx = Math.max(r, g, b);
      const mn = Math.min(r, g, b);
      const sVal = mx <= 1e-6 ? 0 : (mx - mn) / mx;

      luma[i] = yVal;
      sat[i] = sVal;
      lumaSum += yVal;
      satSum += sVal;
      warmSum += r - b;

      if (yVal < 0.08) shadowCnt += 1;
      else if (yVal > 0.94) hiCnt += 1;

      const lb = Math.min(31, Math.max(0, Math.floor(yVal * 32)));
      lumaBins[lb] += 1;

      const rb = Math.min(3, Math.floor(r * 4));
      const gb = Math.min(3, Math.floor(g * 4));
      const bb = Math.min(3, Math.floor(b * 4));
      hist64[(rb << 4) | (gb << 2) | bb] += 1;
      const r8 = Math.min(7, rgba64[p] >> 5);
      const g8 = Math.min(7, rgba64[p + 1] >> 5);
      const b8 = Math.min(7, rgba64[p + 2] >> 5);
      bucket512[(r8 << 6) | (g8 << 3) | b8] += 1;

      if (inY && x >= cLo && x < cHi) {
        cLumaSum += yVal;
        cSatSum += sVal;
        cCnt += 1;
      } else {
        bLumaSum += yVal;
        bSatSum += sVal;
        bCnt += 1;
      }
    }
  }

  const lumaMean = lumaSum / nPix;
  const satMean = satSum / nPix;
  const warmthIndex = warmSum / nPix;

  let lumaVar = 0;
  let satVar = 0;
  for (let i = 0; i < nPix; i++) {
    lumaVar += (luma[i] - lumaMean) ** 2;
    satVar += (sat[i] - satMean) ** 2;
  }
  const lumaStd = Math.sqrt(lumaVar / nPix);
  const satStd = Math.sqrt(satVar / nPix);

  const sortedLuma = Array.from(luma).sort((a, b) => a - b);
  const lumaP05 = sortedLuma[Math.floor(0.05 * (nPix - 1))];
  const lumaP95 = sortedLuma[Math.floor(0.95 * (nPix - 1))];

  const centerLuma = cLumaSum / Math.max(1, cCnt);
  const borderLuma = bLumaSum / Math.max(1, bCnt);
  const centerSat = cSatSum / Math.max(1, cCnt);
  const borderSat = bSatSum / Math.max(1, bCnt);

  let cLapSum = 0;
  let cLapCnt = 0;
  let bLapSum = 0;
  let bLapCnt = 0;
  let strongEdges = 0;
  let gxSum = 0;
  let gySum = 0;
  let thirdsSum = 0;
  let thirdsCnt = 0;
  let lapSumSq = 0;

  const t1 = G / 3;
  const t2 = (2 * G) / 3;
  const interiorCnt = (G - 2) * (G - 2);

  for (let y = 1; y < G - 1; y++) {
    const inY = y >= cLo && y < cHi;
    const nearTy = Math.abs(y - t1) <= 4 || Math.abs(y - t2) <= 4;
    for (let x = 1; x < G - 1; x++) {
      const i = y * G + x;
      const cv = luma[i];
      const lapSigned = 4 * cv - luma[i - G] - luma[i + G] - luma[i - 1] - luma[i + 1];
      lapSumSq += (lapSigned * 255) ** 2;
      const lap = Math.abs(lapSigned);
      const gx = Math.abs(luma[i + 1] - luma[i - 1]);
      const gy = Math.abs(luma[i + G] - luma[i - G]);
      const grad = gx + gy;
      gxSum += gx;
      gySum += gy;
      if (grad > 0.18) strongEdges += 1;
      if (inY && x >= cLo && x < cHi) {
        cLapSum += lap;
        cLapCnt += 1;
      } else {
        bLapSum += lap;
        bLapCnt += 1;
      }
      if (nearTy && (Math.abs(x - t1) <= 4 || Math.abs(x - t2) <= 4)) {
        thirdsSum += grad;
        thirdsCnt += 1;
      }
    }
  }

  const centerSharpness = cLapSum / Math.max(1, cLapCnt);
  const borderSharpness = bLapSum / Math.max(1, bLapCnt);
  const sharpnessFocusRatio = centerSharpness / (borderSharpness + 0.015);
  const edgeDensity = strongEdges / Math.max(1, interiorCnt);
  const axisAniso = Math.abs(gxSum - gySum) / (gxSum + gySum + 1e-6);
  const cageBarScore = borderSharpness * (0.5 + axisAniso);
  const thirdsEnergy = thirdsSum / Math.max(1, thirdsCnt);
  const laplacianVar = lapSumSq / Math.max(1, interiorCnt);

  let shannonEntropy = 0;
  for (let i = 0; i < 32; i++) {
    if (lumaBins[i] > 0) {
      const p = lumaBins[i] / nPix;
      shannonEntropy -= p * Math.log2(p);
    }
  }
  let colorEnt = 0;
  const maxEnt = Math.log(64);
  for (let i = 0; i < 64; i++) {
    if (hist64[i] > 0) {
      const p = hist64[i] / nPix;
      colorEnt -= p * Math.log(p);
    }
  }

  let b1 = 0;
  let b2 = 0;
  let b3 = 0;
  for (let i = 0; i < 512; i++) {
    const cnt = bucket512[i];
    if (cnt >= b1) {
      b3 = b2;
      b2 = b1;
      b1 = cnt;
    } else if (cnt >= b2) {
      b3 = b2;
      b2 = cnt;
    } else if (cnt > b3) {
      b3 = cnt;
    }
  }
  const top3ColorFrac = (b1 + b2 + b3) / nPix;

  // 2. 9x8 difference hash (64 bits -> 16 hex chars)
  const dhCanv = document.createElement("canvas");
  dhCanv.width = 9;
  dhCanv.height = 8;
  const dhCtx = dhCanv.getContext("2d");
  let dHashHex = "0000000000000000";
  if (dhCtx) {
    dhCtx.fillStyle = "#FAF8F5";
    dhCtx.fillRect(0, 0, 9, 8);
    dhCtx.drawImage(img, 0, 0, 9, 8);
    const dData = dhCtx.getImageData(0, 0, 9, 8).data;
    let hex = "";
    let nibble = 0;
    let bitIdx = 0;
    for (let y = 0; y < 8; y++) {
      for (let x = 0; x < 8; x++) {
        const i0 = (y * 9 + x) * 4;
        const i1 = (y * 9 + x + 1) * 4;
        const g0 = 0.299 * dData[i0] + 0.587 * dData[i0 + 1] + 0.114 * dData[i0 + 2];
        const g1 = 0.299 * dData[i1] + 0.587 * dData[i1 + 1] + 0.114 * dData[i1 + 2];
        nibble = (nibble << 1) | (g0 > g1 ? 1 : 0);
        bitIdx += 1;
        if (bitIdx === 4) {
          hex += nibble.toString(16);
          nibble = 0;
          bitIdx = 0;
        }
      }
    }
    dHashHex = hex;
  }

  // 3. 224x224 [0, 1] NCHW Float32Array for ONNX Runtime Web
  // Composite alpha onto neutral #FAF8F5 so transparent logos don't become dark silhouettes.
  const S = 224;
  const c224 = document.createElement("canvas");
  c224.width = S;
  c224.height = S;
  const ctx224 = c224.getContext("2d");
  if (!ctx224) throw new Error("224 Canvas unavailable");
  ctx224.fillStyle = "#FAF8F5";
  ctx224.fillRect(0, 0, S, S);
  ctx224.drawImage(img, 0, 0, S, S);
  const rgba224 = ctx224.getImageData(0, 0, S, S).data;
  const hw = S * S;
  const chw224 = new Float32Array(3 * hw);
  for (let i = 0; i < hw; i++) {
    const p = i * 4;
    chw224[i] = rgba224[p] / 255;
    chw224[hw + i] = rgba224[p + 1] / 255;
    chw224[2 * hw + i] = rgba224[p + 2] / 255;
  }

  const ar = img.width / Math.max(1, img.height);

  return {
    metrics: {
      lumaMean,
      lumaStd,
      lumaP05,
      lumaP95,
      dynamicRange: lumaP95 - lumaP05,
      shadowClipRatio: shadowCnt / nPix,
      highlightClipRatio: hiCnt / nPix,
      satMean,
      satStd,
      centerLuma,
      borderLuma,
      centerBorderLumaDiff: centerLuma - borderLuma,
      centerSat,
      borderSat,
      centerBorderSatDiff: centerSat - borderSat,
      centerSharpness,
      borderSharpness,
      sharpnessFocusRatio,
      edgeDensity,
      cageBarScore,
      warmthIndex,
      thirdsEnergy,
      colorEntropy: colorEnt / maxEnt,
      aspectRatioClamped: Math.max(0.4, Math.min(2.5, ar)),
      laplacianVar,
      shannonEntropy,
      top3ColorFrac,
      dHashHex,
      originalWidth: img.width,
      originalHeight: img.height,
    },
    chw224,
  };
}

export function cosineSimilarity(a: number[], b: number[]): number {
  if (!a.length || a.length !== b.length) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 1e-8 ? dot / denom : 0;
}

export function hexHammingDistance(h1: string, h2: string): number {
  if (h1.length !== h2.length) return 64;
  let dist = 0;
  for (let i = 0; i < h1.length; i++) {
    let x = parseInt(h1[i], 16) ^ parseInt(h2[i], 16);
    while (x > 0) {
      dist += x & 1;
      x >>= 1;
    }
  }
  return dist;
}

export async function runBrowserVisionInference(
  chw224: Float32Array,
  metrics: CanvasMetrics,
  antiAbuse: AntiAbuseModelWeights | null,
  twinClusters?: TwinIndexCluster[]
): Promise<VisionOnnxResult> {
  const t0 = performance.now();
  const runtime = await getOnnxSession();

  if (runtime) {
    try {
      const { ort, session } = runtime;
      const inputName = session.inputNames[0] || "pixel_values";
      const tensor = new ort.Tensor("float32", chw224, [1, 3, 224, 224]);
      const outputs = await session.run({ [inputName]: tensor });

      const pawOut = outputs.pawpularity ?? outputs[session.outputNames[0]];
      const flagsOut = outputs.flags_logits ?? outputs[session.outputNames[1]];
      const dogOut = outputs.dog_logit ?? outputs[session.outputNames[2]];
      const embOut = outputs.embedding ?? outputs[session.outputNames[3]];

      const pawRaw = Number((pawOut?.data as Float32Array)?.[0] ?? 42);
      const pawpularity = Math.max(5, Math.min(99, pawRaw));

      const rawFlags = Array.from((flagsOut?.data as Float32Array) ?? []);
      const flagProbs = PAW_FLAG_NAMES.map((_, i) => sigmoid(rawFlags[i] ?? 0));
      const flagLabels = PAW_FLAG_NAMES.map((name, i) => ({
        name,
        prob: Number(flagProbs[i].toFixed(3)),
      }));

      const dogProb = sigmoid(Number((dogOut?.data as Float32Array)?.[0] ?? 0));
      const embedding64 = Array.from((embOut?.data as Float32Array) ?? []);

      const manifoldCosine =
        antiAbuse && antiAbuse.centroid64.length === embedding64.length
          ? cosineSimilarity(embedding64, antiAbuse.centroid64)
          : 0;
      let maxTwinCosine = 0;
      if (twinClusters && twinClusters.length > 0) {
        for (const t of twinClusters) {
          const sim = cosineSimilarity(embedding64, t.centroid64);
          if (sim > maxTwinCosine) maxTwinCosine = sim;
        }
      }
      const gateThr = antiAbuse?.cosP01 ?? 0.4085;
      const twinLoaded = Boolean(twinClusters && twinClusters.length > 0);
      const manifoldReady = Boolean(antiAbuse && antiAbuse.centroid64.length === embedding64.length);
      const flatGraphicSuspect =
        twinLoaded && metrics.top3ColorFrac >= 0.78 && maxTwinCosine < 0.8;

      const isLikelyPet =
        manifoldReady &&
        manifoldCosine >= gateThr &&
        (!twinLoaded || maxTwinCosine >= 0.72) &&
        !flatGraphicSuspect &&
        metrics.shannonEntropy >= 1.8 &&
        metrics.laplacianVar >= 14;

      let oodReason: string | null = null;
      if (!isLikelyPet) {
        if (!manifoldReady) {
          oodReason = "Pet manifold index still loading — retrying ONNX gate";
        } else if (metrics.shannonEntropy < 1.8 || metrics.laplacianVar < 14) {
          oodReason = "Low visual entropy or blank/blurred frame";
        } else if (manifoldCosine < gateThr) {
          oodReason = `Not a dog or cat portrait (${manifoldCosine.toFixed(2)} < ${gateThr.toFixed(2)} pet manifold gate)`;
        } else if (twinLoaded && maxTwinCosine < 0.72) {
          oodReason = `Non-pet graphic or out-of-distribution object (nearest shelter twin ${maxTwinCosine.toFixed(2)} < 0.72)`;
        } else if (flatGraphicSuspect) {
          oodReason = `Flat graphic / icon or screenshot pattern (${Math.round(metrics.top3ColorFrac * 100)}% uniform fill, twin ${maxTwinCosine.toFixed(2)} < 0.80)`;
        }
      }

      return {
        pawpularity: Number(pawpularity.toFixed(1)),
        flagProbs,
        flagLabels,
        dogProb: Number(dogProb.toFixed(3)),
        predictedSpecies: dogProb >= 0.5 ? "dog" : "cat",
        embedding64,
        manifoldCosine: Number(manifoldCosine.toFixed(3)),
        maxTwinCosine: twinLoaded ? Number(maxTwinCosine.toFixed(3)) : undefined,
        isLikelyPet,
        oodReason,
        inferenceMs: Math.round(performance.now() - t0),
        backend: "wasm-onnx",
      };
    } catch {
      // Fall through cleanly if WASM tensor run fails in restricted environment
    }
  }

  // Deterministic Canvas Fallback if ONNX model hasn't finished downloading or WebAssembly is blocked:
  // Never falsely certify unverified uploads as genuine pets.
  const heuristicPaw = Math.max(
    14,
    Math.min(
      88,
      26 +
        18 * metrics.sharpnessFocusRatio +
        16 * metrics.colorEntropy +
        12 * Math.max(0, metrics.centerBorderLumaDiff) -
        18 * metrics.shadowClipRatio -
        16 * metrics.cageBarScore
    )
  );
  const pseudoEmb = new Array<number>(64).fill(0).map((_, i) =>
    Math.sin(i * 0.7 + metrics.lumaMean * 5 + metrics.satMean * 3) / 8
  );
  return {
    pawpularity: Number(heuristicPaw.toFixed(1)),
    flagProbs: new Array<number>(12).fill(0.5),
    flagLabels: PAW_FLAG_NAMES.map((name) => ({ name, prob: 0.5 })),
    dogProb: 0.52,
    predictedSpecies: "dog",
    embedding64: pseudoEmb,
    manifoldCosine: 0,
    maxTwinCosine: undefined,
    isLikelyPet: false,
    oodReason:
      metrics.shannonEntropy < 1.8 || metrics.laplacianVar < 14
        ? "Flat/blank or heavily blurred image rejected at Layer-1 gate"
        : "ONNX Vision model unavailable — cannot verify whether image is a dog or cat",
    inferenceMs: Math.round(performance.now() - t0),
    backend: "canvas-fallback",
  };
}

export function auditImageAntiAbuse(
  metrics: CanvasMetrics,
  vision: VisionOnnxResult,
  seenDHashes: string[]
): ImageAbuseAudit {
  const layer1QualityOk = metrics.shannonEntropy >= 1.8 && metrics.laplacianVar >= 14;
  let bestDist = 64;
  let matched: string | null = null;
  for (const h of seenDHashes) {
    const d = hexHammingDistance(metrics.dHashHex, h);
    if (d < bestDist) {
      bestDist = d;
      if (d <= 6) matched = h;
    }
  }
  const layer2UniqueOk = bestDist > 6;
  const layer3PetManifoldOk = vision.isLikelyPet;

  const reasons: string[] = [];
  if (!layer1QualityOk) {
    reasons.push(
      `Layer-1 Blank/Blur Reject (entropy=${metrics.shannonEntropy.toFixed(2)}, lapVar=${metrics.laplacianVar.toFixed(1)})`
    );
  }
  if (!layer2UniqueOk) {
    reasons.push(`Layer-2 Duplicate/Recycled Photo Cluster (dHash Hamming=${bestDist} <= 6)`);
  }
  if (!layer3PetManifoldOk && vision.oodReason) {
    reasons.push(`Layer-3 Non-Pet OOD Gate: ${vision.oodReason}`);
  }

  return {
    passed: layer1QualityOk && layer2UniqueOk && layer3PetManifoldOk,
    layer1QualityOk,
    layer2UniqueOk,
    layer3PetManifoldOk,
    duplicateClusterMatch: matched,
    hammingDistance: bestDist,
    oodCosine: vision.manifoldCosine,
    maxTwinCosine: vision.maxTwinCosine,
    reasons,
  };
}
