"use client";

import React, { useEffect, useState } from "react";
import {
  Camera,
  CheckCircle2,
  Crown,
  Download,
  HeartHandshake,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Upload,
  Wand2,
} from "lucide-react";
import type {
  CanvasMetrics,
  EnhancementPreset,
  ImageAbuseAudit,
  LanguageMode,
  LedgerEntry,
  TwinArchetypeMatch,
  VisionOnnxResult,
} from "@/lib/types";
import type { CheckoutRequest } from "./SandboxCheckoutModal";
import { SAMPLE_SCENARIOS } from "@/lib/sampleCatalogue";
import {
  auditImageAntiAbuse,
  extractCanvasMetricsAndTensor,
  loadImageElement,
  renderEnhancedCanvasDataUrl,
  runBrowserVisionInference,
} from "@/lib/visionOnnx";
import type { TwinIndexCluster } from "@/lib/sampleCatalogue";
import { exportSupporterCollectorCard } from "@/lib/posterExport";
import type { AntiAbuseModelWeights } from "@/lib/botGuard";

interface CandidateShot {
  id: string;
  name: string;
  dataUrl: string;
  pawpularity: number;
  dogProb: number;
  sharpness: number;
  isValidPet: boolean;
  rejectReason?: string | null;
}

interface StudioTwinTabProps {
  lang: LanguageMode;
  activeSampleId: string;
  activeImageUrl: string;
  enhancedImageUrl: string | null;
  activePreset: EnhancementPreset;
  baselineVision: VisionOnnxResult | null;
  enhancedVision: VisionOnnxResult | null;
  canvasMetrics: CanvasMetrics | null;
  imageAudit: ImageAbuseAudit | null;
  twins: TwinArchetypeMatch[];
  twinClusters?: TwinIndexCluster[];
  antiAbuse: AntiAbuseModelWeights | null;
  isProcessing: boolean;
  onSelectSample: (sampleId: string) => void;
  onUploadFile: (file: File) => void;
  onSelectPreset: (preset: EnhancementPreset) => void;
  onOpenCheckout: (
    request: CheckoutRequest,
    onCompleted?: (entry: LedgerEntry) => void
  ) => void;
  onSendToTriage: () => void;
}

const PRESET_OPTIONS: {
  id: EnhancementPreset;
  label: string;
  labelBm: string;
  desc: string;
}[] = [
  { id: "original", label: "Original", labelBm: "Asal", desc: "Unmodified upload" },
  {
    id: "golden_crop",
    label: "Golden Eye Crop",
    labelBm: "Potongan Aras Mata",
    desc: "Upper-center subject framing",
  },
  {
    id: "exposure_rescue",
    label: "Exposure Rescue",
    labelBm: "Pulih Cahaya",
    desc: "Lifts dim shadows w/ highlight guard",
  },
  {
    id: "crisp_fur",
    label: "Crisp Coat Detail",
    labelBm: "Tajam Bulu & Mata",
    desc: "Unsharp micro-contrast clarity",
  },
  {
    id: "studio_glow",
    label: "Studio Glow Combo",
    labelBm: "Kombo Studio Penuh",
    desc: "Crop + guarded lift + coat crispness",
  },
];

export default function StudioTwinTab({
  lang,
  activeSampleId,
  activeImageUrl,
  enhancedImageUrl,
  activePreset,
  baselineVision,
  enhancedVision,
  canvasMetrics,
  imageAudit,
  twins,
  twinClusters,
  antiAbuse,
  isProcessing,
  onSelectSample,
  onUploadFile,
  onSelectPreset,
  onOpenCheckout,
  onSendToTriage,
}: StudioTwinTabProps) {
  const [splitPct, setSplitPct] = useState(65);
  const [draggingSplit, setDraggingSplit] = useState(false);
  const [supporterUnlocked, setSupporterUnlocked] = useState(false);
  const [pledgeRm, setPledgeRm] = useState(10);
  const [pledgeStatus, setPledgeStatus] = useState<string | null>(null);
  const [cardUrl, setCardUrl] = useState<string | null>(null);
  const [carouselShots, setCarouselShots] = useState<CandidateShot[]>([]);
  const [rankingCarousel, setRankingCarousel] = useState(false);

  const isBlockedImage = !isProcessing && Boolean(imageAudit) && !imageAudit?.passed;
  const displayedVision =
    activePreset !== "original" && enhancedVision ? enhancedVision : baselineVision;
  const deltaPaw =
    !isBlockedImage && activePreset !== "original" && enhancedVision && baselineVision
      ? Number((enhancedVision.pawpularity - baselineVision.pawpularity).toFixed(1))
      : 0;

  useEffect(() => {
    setCardUrl(null);
    setPledgeStatus(null);
  }, [activeImageUrl, activePreset]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) onUploadFile(file);
  };

  const updateSplitFromClientX = (el: HTMLDivElement, clientX: number) => {
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.round(((clientX - rect.left) / rect.width) * 100);
    setSplitPct(Math.max(5, Math.min(95, pct)));
  };

  const handleMultiPhotoUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files ?? []).slice(0, 6);
    if (!files.length) return;
    setRankingCarousel(true);
    try {
      const evaluated: CandidateShot[] = [];
      for (let i = 0; i < files.length; i++) {
        const f = files[i];
        const url = URL.createObjectURL(f);
        try {
          const img = await loadImageElement(url);
          const preview = renderEnhancedCanvasDataUrl(img, "original");
          const { metrics, chw224 } = extractCanvasMetricsAndTensor(img);
          const vis = await runBrowserVisionInference(chw224, metrics, antiAbuse, twinClusters);
          const audit = auditImageAntiAbuse(metrics, vis, []);
          evaluated.push({
            id: `${i}-${f.name}`,
            name: f.name,
            dataUrl: preview,
            pawpularity: vis.pawpularity,
            dogProb: vis.dogProb,
            sharpness: metrics.centerSharpness,
            isValidPet: audit.passed,
            rejectReason: audit.reasons[0] ?? vis.oodReason,
          });
        } finally {
          URL.revokeObjectURL(url);
        }
      }
      evaluated.sort((a, b) => {
        if (a.isValidPet !== b.isValidPet) return a.isValidPet ? -1 : 1;
        return b.pawpularity - a.pawpularity;
      });
      setCarouselShots(evaluated);
    } finally {
      setRankingCarousel(false);
    }
  };

  const handleUnlockSupporter = () => {
    const leadTwin = twins[0];
    onOpenCheckout(
      {
        type: "supporter_pass",
        title: "PawStudio Supporter Pass (DuitNow QR Sandbox)",
        titleBm: "Pas Penyokong PawStudio (Simulasi DuitNow QR)",
        petName: leadTwin ? `Twin ${leadTwin.archetypeName}` : "Shelter Studio Supporter",
        defaultStateName: leadTwin?.stateName ?? "Selangor",
        defaultRm: pledgeRm,
      },
      async (entry) => {
        setSupporterUnlocked(true);
        setPledgeStatus(
          lang === "bm"
            ? `Pas Penyokong RM ${entry.grossRm.toFixed(2)} direkodkan (${entry.paymentRail}). RM ${entry.netShelterRm.toFixed(2)} bersih ke dana perubatan haiwan.`
            : `Supporter Pass RM ${entry.grossRm.toFixed(2)} recorded via ${entry.paymentRail}. Net RM ${entry.netShelterRm.toFixed(2)} routed to shelter care kitty.`
        );
        if (leadTwin && displayedVision) {
          try {
            const png = await exportSupporterCollectorCard({
              imageDataUrl: enhancedImageUrl || activeImageUrl,
              twin: leadTwin,
              vision: displayedVision,
              pledgeRm: entry.grossRm,
            });
            setCardUrl(png);
          } catch {
            // ignore canvas export issue
          }
        }
      }
    );
  };

  return (
    <div className="space-y-6">
      {/* Sanctuary Studio Showcase Banner & Sample Strip */}
      <div className="space-y-4">
        <div className="fg-hero-dark p-5 sm:p-6 text-white">
          <div className="flex flex-col gap-5 lg:flex-row lg:items-center lg:justify-between">
            <div className="flex flex-col gap-4 sm:flex-row sm:items-center">
              <div className="relative h-28 w-full shrink-0 overflow-hidden rounded-2xl border border-amber-200/35 shadow-lg sm:w-44">
                <img
                  src="/furgood_hero.jpg"
                  alt="FurGood AI Malaysian rescue dog and cat"
                  className="h-full w-full object-cover"
                />
                <span className="absolute bottom-1.5 left-1.5 rounded-md bg-black/70 px-2 py-0.5 font-mono text-[9px] font-bold tracking-wide text-[#FDE68A] backdrop-blur-xs">
                  MALAYSIA RESCUE AI
                </span>
              </div>
              <div>
                <div className="inline-flex items-center gap-1.5 rounded-full border border-emerald-300/30 bg-emerald-400/10 px-2.5 py-0.5 font-mono text-[10px] font-bold text-emerald-200">
                  <Sparkles className="h-3 w-3 text-[#FDE68A]" />
                  <span>EDGE ONNX VISION · PRIVACY-FIRST</span>
                </div>
                <h2 className="mt-1.5 font-display text-2xl font-bold tracking-tight text-white">
                  {lang === "bm"
                    ? "Studio Foto AI & Padanan Kembar Perlindungan"
                    : "Free AI Photo Studio & Shelter Twin Matcher"}
                </h2>
                <p className="mt-1 max-w-2xl text-xs sm:text-sm text-teal-100/90">
                  {lang === "bm"
                    ? "Infrens ONNX WebAssembly 100% dalam pelayar anda — kos pelayan $0.00/bln."
                    : "Every pixel runs locally in browser ONNX WebAssembly — zero image uploads to servers, $0.00 inference cost."}
                </p>
                <div className="mt-3 flex flex-wrap gap-2 font-mono text-[10px]">
                  <span className="fg-dark-tile rounded-lg px-2.5 py-1 text-[#FDE68A]">
                    27.99% wait &gt;100d
                  </span>
                  <span className="fg-dark-tile rounded-lg px-2.5 py-1 text-emerald-200">
                    92.9% solo rescuers (&le;5 pets)
                  </span>
                  <span className="fg-dark-tile rounded-lg px-2.5 py-1 text-teal-100">
                    8.24 MB FP16W · $0/mo
                  </span>
                </div>
              </div>
            </div>

            <div className="flex shrink-0 flex-col items-stretch sm:items-end gap-2">
              <label className="inline-flex cursor-pointer items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#FDE68A] to-[#FBBF24] px-5 py-3 text-sm font-extrabold text-[#0F2F28] shadow-lg transition hover:brightness-105 active:scale-[0.99]">
                <Upload className="h-4 w-4" />
                <span>{lang === "bm" ? "Muat Naik Foto Haiwan" : "Upload Custom Photo"}</span>
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleFileChange}
                  className="hidden"
                />
              </label>
              <span className="text-[11px] font-mono text-teal-200/80 text-center sm:text-right">
                Auto-verified via 3-Layer Pet Manifold
              </span>
            </div>
          </div>
        </div>

        <div className="fg-card p-3.5 sm:p-4">
          <div className="mb-2.5 flex items-center justify-between text-xs">
            <span className="font-bold uppercase tracking-wider text-[#6B7280]">
              {lang === "bm" ? "6 Senario Sampel Perlindungan" : "6 Curated Shelter Portraits (Click to Inspect)"}
            </span>
            <span className="hidden font-mono text-[11px] text-[#0D9488] sm:inline">
              Synthetic rescue cohorts · Zero raw rows exposed
            </span>
          </div>
          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-6">
            {SAMPLE_SCENARIOS.map((s) => {
              const active = activeSampleId === s.id;
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => onSelectSample(s.id)}
                  className={`group relative overflow-hidden rounded-xl border text-left transition duration-200 ${
                    active
                      ? "border-[#0D9488] bg-teal-50/80 ring-2 ring-[#0D9488] shadow-md"
                      : "border-[#E6DFD2] bg-white hover:-translate-y-0.5 hover:border-[#0D9488]/60 hover:shadow-sm"
                  }`}
                >
                  <div className="relative h-24 w-full overflow-hidden bg-stone-100">
                    <img
                      src={s.src}
                      alt={s.label}
                      className="h-full w-full object-cover transition duration-300 group-hover:scale-105"
                    />
                    {active && (
                      <span className="absolute right-1.5 top-1.5 rounded-full bg-[#0F2F28]/90 px-1.5 py-0.5 font-mono text-[9px] font-bold text-[#FDE68A]">
                        ACTIVE
                      </span>
                    )}
                  </div>
                  <div className="p-2">
                    <div className="truncate text-xs font-bold text-[#0F2F28]">
                      {lang === "bm" ? s.labelBm : s.label}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Main Split Interactive Workspace */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Visual Canvas + Enhancement Studio + Before/After */}
        <div className="fg-card p-5 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3">
            <div className="flex items-center gap-2">
              <Wand2 className="h-4 w-4 text-[#0D9488]" />
              <h3 className="font-semibold text-[#0F2F28]">
                {lang === "bm" ? "Penalaan Studio Terkawal" : "Guarded Canvas Studio"}
              </h3>
            </div>
            {displayedVision && (
              <div className="flex items-center gap-2 text-xs font-mono">
                <span className="rounded-full bg-teal-50 px-2.5 py-1 font-semibold text-teal-800 border border-teal-200">
                  {displayedVision.backend === "wasm-onnx" ? "ONNX WASM" : "Canvas Core"} ·{" "}
                  {displayedVision.inferenceMs} ms
                </span>
                {isBlockedImage ? (
                  <span className="rounded-full border border-rose-300 bg-rose-100 px-2.5 py-1 font-semibold text-rose-900">
                    {lang === "bm" ? "Bukan Haiwan / Disekat" : "Not a Pet / Gate Blocked"}
                  </span>
                ) : (
                  <span className="rounded-full bg-amber-50 px-2.5 py-1 font-semibold text-amber-900 border border-amber-200">
                    {displayedVision.predictedSpecies === "dog" ? "Dog" : "Cat"} (
                    {Math.round(
                      (displayedVision.predictedSpecies === "dog"
                        ? displayedVision.dogProb
                        : 1 - displayedVision.dogProb) * 100
                    )}
                    %)
                  </span>
                )}
              </div>
            )}
          </div>

          {/* Preset pills */}
          <div className="mb-4 flex flex-wrap gap-2">
            {PRESET_OPTIONS.map((p) => (
              <button
                key={p.id}
                type="button"
                disabled={isBlockedImage && p.id !== "original"}
                onClick={() => onSelectPreset(p.id)}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition disabled:cursor-not-allowed disabled:opacity-45 ${
                  activePreset === p.id
                    ? "bg-[#0F2F28] text-white"
                    : "bg-[#F5EFE6] text-[#0F2F28] hover:bg-[#EAE0D0]"
                }`}
                title={p.desc}
              >
                {lang === "bm" ? p.labelBm : p.label}
              </button>
            ))}
          </div>

          {/* Before / After Viewport (Direct Pointer-Draggable Split Curtain) */}
          <div
            className="fg-viewport-stage relative h-80 w-full select-none overflow-hidden rounded-2xl border border-[#283548] sm:h-96"
            style={{ touchAction: activePreset !== "original" ? "none" : "auto", cursor: activePreset !== "original" ? "ew-resize" : "default" }}
            onPointerDown={(e) => {
              if (activePreset === "original") return;
              setDraggingSplit(true);
              updateSplitFromClientX(e.currentTarget, e.clientX);
            }}
            onPointerMove={(e) => {
              if (!draggingSplit || activePreset === "original") return;
              updateSplitFromClientX(e.currentTarget, e.clientX);
            }}
            onPointerUp={() => setDraggingSplit(false)}
            onPointerLeave={() => setDraggingSplit(false)}
          >
            <img
              src={activeImageUrl}
              alt="Original pet"
              draggable={false}
              className="h-full w-full object-contain"
            />
            {enhancedImageUrl && activePreset !== "original" && (
              <>
                <div
                  className="pointer-events-none absolute inset-0 overflow-hidden"
                  style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
                >
                  <img
                    src={enhancedImageUrl}
                    alt="Enhanced pet"
                    draggable={false}
                    className="h-full w-full object-contain"
                  />
                </div>
                {/* Crisp Vertical Split Divider Line & Drag Handle */}
                <div
                  className="pointer-events-none absolute inset-y-0 w-0.5 bg-[#FDE68A] shadow-[0_0_10px_rgba(0,0,0,0.65)]"
                  style={{ left: `${splitPct}%` }}
                >
                  <div className="absolute left-1/2 top-1/2 flex h-9 w-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border-2 border-[#FDE68A] bg-[#0F2F28]/95 text-xs font-extrabold text-white shadow-lg">
                    ⇄
                  </div>
                </div>
              </>
            )}
            <div className="pointer-events-none absolute left-3 top-3 rounded-md bg-black/70 px-2.5 py-1 text-[11px] font-semibold tracking-wide text-white backdrop-blur-xs">
              {activePreset === "original" ? "ORIGINAL" : `ENHANCED (${activePreset.replace("_", " ").toUpperCase()})`}
            </div>
            {activePreset !== "original" && (
              <div className="pointer-events-none absolute right-3 top-3 rounded-md bg-black/55 px-2 py-1 text-[10px] font-mono text-stone-200">
                DRAG VIEWPORT ⇄
              </div>
            )}
            {baselineVision && (
              isBlockedImage ? (
                <div className="pointer-events-none absolute inset-x-3 bottom-3 flex items-center justify-between gap-2 rounded-xl border border-rose-300 bg-rose-950/92 px-3.5 py-2 text-xs font-bold text-rose-100 shadow-lg backdrop-blur-xs">
                  <span className="flex items-center gap-2">
                    <ShieldAlert className="h-4 w-4 shrink-0 text-rose-300" />
                    <span>
                      {imageAudit && !imageAudit.layer3PetManifoldOk
                        ? lang === "bm"
                          ? "Bukan Foto Anjing atau Kucing — Skor Haiwan Disembunyikan"
                          : "Not an Animal Photo — Pet Appeal Score Disabled"
                        : lang === "bm"
                          ? "Foto Disekat oleh Pintu Keselamatan"
                          : "Image Rejected by Anti-Abuse Gate"}
                    </span>
                  </span>
                  <span className="hidden rounded bg-rose-500/30 px-2 py-0.5 font-mono text-[10px] sm:inline">
                    OOD {imageAudit?.oodCosine.toFixed(2)}
                  </span>
                </div>
              ) : (
                <div className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap items-center gap-2 rounded-xl bg-[#0F2F28]/92 px-3 py-1.5 text-xs font-semibold text-white shadow-md backdrop-blur-xs">
                  <Sparkles className="h-3.5 w-3.5 text-[#FBBF24]" />
                  <span className="tabular-nums">
                    {isProcessing
                      ? "Verifying image..."
                      : `Appeal Score: ${displayedVision?.pawpularity.toFixed(1) ?? baselineVision.pawpularity.toFixed(1)}/100`}
                  </span>
                  {deltaPaw !== 0 && !isProcessing && (
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[11px] ${
                        deltaPaw > 0 ? "bg-emerald-500/30 text-emerald-200" : "bg-amber-500/25 text-amber-200"
                      }`}
                    >
                      {deltaPaw > 0 ? `+${deltaPaw}` : deltaPaw}
                    </span>
                  )}
                  {activePreset !== "original" && !isProcessing && (
                    <span className="rounded bg-teal-500/25 px-1.5 py-0.5 font-mono text-[10px] text-teal-100">
                      Highlight-Guarded ✓
                    </span>
                  )}
                </div>
              )
            )}
          </div>

          {activePreset !== "original" && (
            <div className="mt-3 flex items-center gap-3">
              <span className="text-xs font-semibold text-[#4B5563]">Before / After Split</span>
              <input
                type="range"
                min={5}
                max={95}
                value={splitPct}
                onChange={(e) => setSplitPct(Number(e.target.value))}
                className="fg-slider flex-1"
              />
              <span className="w-10 text-right font-mono text-xs tabular-nums">{splitPct}%</span>
            </div>
          )}

          {/* Layer 1-3 Image Anti-Abuse Gate Readout */}
          {imageAudit && canvasMetrics && (
            <div
              className={`mt-4 rounded-xl border p-3.5 text-xs ${
                imageAudit.passed
                  ? "border-emerald-200 bg-emerald-50/70 text-emerald-950"
                  : "border-rose-300 bg-rose-50 text-rose-950"
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2 font-semibold">
                <span className="flex items-center gap-1.5">
                  {imageAudit.passed ? (
                    <ShieldCheck className="h-4 w-4 text-emerald-700" />
                  ) : (
                    <ShieldAlert className="h-4 w-4 text-rose-700" />
                  )}
                  {imageAudit.passed
                    ? "Verified Genuine Pet Photo (Layers 1–3 Cleared)"
                    : !imageAudit.layer3PetManifoldOk
                      ? lang === "bm"
                        ? "Bukan Foto Haiwan Peliharaan (Disekat Pintu OOD Lapisan-3)"
                        : "Not a Pet / Non-Animal Image Detected (Blocked at Layer-3 Gate)"
                      : "Blocked by Anti-Abuse Image Gate"}
                </span>
                <span className="font-mono text-[11px]">
                  Entropy {canvasMetrics.shannonEntropy.toFixed(2)} | LapVar{" "}
                  {Math.round(canvasMetrics.laplacianVar)} | PetCos{" "}
                  {imageAudit.oodCosine.toFixed(3)}
                  {typeof imageAudit.maxTwinCosine === "number"
                    ? ` | TwinCos ${imageAudit.maxTwinCosine.toFixed(3)}`
                    : ""}{" "}
                  | dHash {canvasMetrics.dHashHex.slice(0, 8)}
                </span>
              </div>
              {imageAudit.reasons.length > 0 && (
                <p className="mt-1.5 text-rose-800">{imageAudit.reasons.join(" · ")}</p>
              )}
            </div>
          )}
        </div>

        {/* Right: Compositional Diagnostics + Shelter Twin Match + Action */}
        <div className="space-y-4 lg:col-span-5">
          {isBlockedImage ? (
            <div className="fg-card border-rose-300 bg-rose-50/90 p-5">
              <div className="flex items-start gap-3">
                <ShieldAlert className="mt-0.5 h-6 w-6 shrink-0 text-rose-700" />
                <div>
                  <h3 className="font-display text-lg font-bold text-rose-950">
                    {imageAudit && !imageAudit.layer3PetManifoldOk
                      ? lang === "bm"
                        ? "Bukan Foto Anjing atau Kucing"
                        : "Not an Animal Photo — Scoring Locked"
                      : "Upload Rejected by Anti-Abuse Gate"}
                  </h3>
                  <p className="mt-1 text-xs text-rose-900">
                    {lang === "bm"
                      ? "Logo, tangkapan skrin, ikon, objek bukan haiwan atau bingkai kosong disekat daripada penilaian haiwan perlindungan."
                      : "Logos, icons, UI screenshots, blank/blurred frames, and non-pet objects are automatically rejected by our client ONNX manifold gate so donor matching pools stay protected."}
                  </p>
                  {imageAudit?.reasons.length ? (
                    <div className="mt-3 rounded-lg border border-rose-200 bg-white/80 p-2.5 font-mono text-[11px] text-rose-900">
                      {imageAudit.reasons.map((r) => (
                        <div key={r}>• {r}</div>
                      ))}
                    </div>
                  ) : null}
                  <div className="mt-4 flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={() => onSelectSample("shelter-dim")}
                      className="rounded-lg bg-[#0F2F28] px-3 py-1.5 text-xs font-bold text-[#FDE68A] hover:bg-[#17463B]"
                    >
                      Load Shelter Dog Sample
                    </button>
                    <button
                      type="button"
                      onClick={() => onSelectSample("black-cat")}
                      className="rounded-lg border border-[#D6CFC2] bg-white px-3 py-1.5 text-xs font-bold text-[#0F2F28] hover:bg-[#F5EFE6]"
                    >
                      Load Black Cat Sample
                    </button>
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <>
              <div className="fg-card p-5">
                <div className="flex items-center justify-between">
                  <h3 className="flex items-center gap-2 font-semibold text-[#0F2F28]">
                    <Camera className="h-4 w-4 text-[#0D9488]" />
                    {lang === "bm" ? "Isyarat Komposisi Foto" : "ONNX Visual Composition Diagnostics"}
                  </h3>
                  {isProcessing && <span className="text-xs text-teal-700">Analyzing...</span>}
                </div>

                {displayedVision && (
                  <div className="mt-3 grid grid-cols-2 gap-2">
                    {displayedVision.flagLabels
                      .filter((fl) =>
                        ["Eyes Visible", "Face Clear", "Subject Focus", "Close Portrait", "Occlusion / Cage", "Blurry"].includes(
                          fl.name
                        )
                      )
                      .map((fl) => {
                        const isRiskFlag = fl.name === "Occlusion / Cage" || fl.name === "Blurry";
                        const pct = Math.round(fl.prob * 100);
                        return (
                          <div key={fl.name} className="rounded-lg bg-[#FFFBF4] p-2.5 border border-[#E6DFD2]">
                            <div className="flex justify-between text-xs font-medium">
                              <span>{fl.name}</span>
                              <span className="font-mono font-bold">{pct}%</span>
                            </div>
                            <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-stone-200">
                              <div
                                className={`h-full rounded-full ${
                                  isRiskFlag
                                    ? pct > 45
                                      ? "bg-rose-500"
                                      : "bg-emerald-500"
                                    : pct > 55
                                      ? "bg-teal-600"
                                      : "bg-amber-500"
                                }`}
                                style={{ width: `${Math.max(4, pct)}%` }}
                              />
                            </div>
                          </div>
                        );
                      })}
                  </div>
                )}

                <button
                  type="button"
                  onClick={onSendToTriage}
                  className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl bg-[#0D9488] px-4 py-2.5 text-sm font-bold text-white transition hover:bg-[#0F766E]"
                >
                  <span>
                    {lang === "bm"
                      ? "Terus ke Triage 15-Saat & Poster WhatsApp →"
                      : "Send Photo to 15-Sec Rescuer Triage & Poster →"}
                  </span>
                </button>
              </div>

              {/* Anonymized Top-3 Shelter Twin Matches */}
              <div className="fg-card p-5">
                <h3 className="flex items-center gap-2 font-semibold text-[#0F2F28]">
                  <HeartHandshake className="h-4 w-4 text-amber-600" />
                  {lang === "bm"
                    ? "Kembar Perlindungan Sebenar (Kluster Tanpa Nama)"
                    : "Top-3 Historical Shelter Twins (Privacy-Preserving)"}
                </h3>
                <p className="mt-1 text-xs text-[#6B7280]">
                  Matched via 64-D visual centroid similarity across anonymized PetFinder cohorts (zero raw rows exposed).
                </p>
                <div className="mt-3 space-y-2.5">
                  {twins.map((tw, idx) => (
                    <div
                      key={tw.clusterId}
                      className={`rounded-xl border p-3 transition ${
                        idx === 0
                          ? "border-amber-300 bg-gradient-to-br from-[#FFFBEB] via-[#FFFDF7] to-teal-50/50 shadow-xs"
                          : "border-[#E6DFD2] bg-[#FFFBF4]"
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-bold text-sm text-[#0F2F28]">
                          {idx === 0 && (
                            <span className="mr-1.5 inline-block rounded bg-[#0F2F28] px-1.5 py-0.5 font-mono text-[9px] text-[#FDE68A] align-middle">
                              #1 TWIN
                            </span>
                          )}
                          {tw.archetypeName} · {tw.breedLabel}
                        </span>
                        <span className="rounded-full bg-teal-100 px-2 py-0.5 font-mono text-[11px] font-bold text-teal-900">
                          {Math.round(tw.similarity * 100)}% match
                        </span>
                      </div>
                      <div className="mt-1 text-xs text-[#4B5563]">
                        {tw.stateName} · {tw.ageBand} · {tw.coatSummary}
                      </div>
                      <div className="mt-1.5 flex items-center gap-3 text-[11px] font-semibold">
                        <span className="text-emerald-700">
                          Adopted &lt;30d: {tw.cohortAdoptedUnder30dPct}%
                        </span>
                        <span className="text-amber-800">
                          Wait &gt;100d: {tw.cohortLongStayPct}%
                        </span>
                      </div>
                      <p className="mt-1 text-[11px] text-[#374151]">{tw.winningTip}</p>
                    </div>
                  ))}
                </div>
              </div>
            </>
          )}
        </div>
      </div>

      {/* Optional PawStudio Supporter Pass (Premium Feature Track - Zero Paywall on Core Welfare!) */}
      <div className="fg-card border-amber-300 bg-gradient-to-br from-[#FFFBEB] via-white to-[#F0FDFA] p-5">
        <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-amber-100 px-3 py-1 text-xs font-bold text-amber-900">
              <Crown className="h-3.5 w-3.5" />
              <span>Optional Supporter Pass · Never Paywalls Animal Welfare</span>
            </div>
            <h3 className="mt-2 font-display text-lg font-bold text-[#0F2F28]">
              PawStudio Supporter Pack: Multi-Photo A/B Ranker & Commemorative Twin Card
            </h3>
            <p className="text-sm text-[#4B5563]">
              Micro-pledges (RM 5–15 sandbox via DuitNow QR) fund Malaysian shelter vet care while unlocking multi-shot batch cover ranking & printable Twin Collector Cards.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {[5, 10, 15].map((amt) => (
              <button
                key={amt}
                type="button"
                onClick={() => setPledgeRm(amt)}
                className={`rounded-lg px-3 py-2 text-xs font-bold transition ${
                  pledgeRm === amt
                    ? "bg-[#0F2F28] text-[#FDE68A]"
                    : "border border-[#D6CFC2] bg-white text-[#0F2F28]"
                }`}
              >
                RM {amt}
              </button>
            ))}
            <button
              type="button"
              onClick={handleUnlockSupporter}
              className="rounded-xl bg-amber-500 px-4 py-2 text-sm font-bold text-[#0F2F28] shadow-sm transition hover:bg-amber-400"
            >
              {supporterUnlocked ? "Re-generate Twin Card" : `Unlock Pass (RM ${pledgeRm} Sandbox)`}
            </button>
          </div>
        </div>

        {pledgeStatus && (
          <div className="mt-3 flex items-center gap-2 rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs font-semibold text-emerald-900">
            <CheckCircle2 className="h-4 w-4 text-emerald-700" />
            <span>{pledgeStatus}</span>
          </div>
        )}

        {supporterUnlocked && (
          <div className="mt-4 grid grid-cols-1 gap-4 border-t border-amber-200 pt-4 lg:grid-cols-2">
            {/* Feature A: Multi-Photo Carousel Ranker */}
            <div className="rounded-xl border border-[#E6DFD2] bg-white p-4">
              <div className="flex items-center justify-between">
                <h4 className="font-semibold text-sm text-[#0F2F28]">
                  Multi-Photo Cover A/B Optimizer (2–6 Shots)
                </h4>
                <label className="cursor-pointer rounded-lg bg-[#F5EFE6] px-3 py-1.5 text-xs font-bold text-[#0F2F28] hover:bg-[#EAE0D0]">
                  {rankingCarousel ? "Scoring..." : "Select 2–6 Photos"}
                  <input
                    type="file"
                    multiple
                    accept="image/*"
                    onChange={handleMultiPhotoUpload}
                    className="hidden"
                  />
                </label>
              </div>
              {carouselShots.length === 0 ? (
                <p className="mt-2 text-xs text-[#6B7280]">
                  Upload 2–6 candidate shots of your pet to rank which cover photo yields the highest predicted PetFinder click appeal locally.
                </p>
              ) : (
                <div className="mt-3 space-y-2">
                  {carouselShots.map((shot, i) => (
                    <div
                      key={shot.id}
                      className="flex items-center gap-3 rounded-lg border border-[#E6DFD2] p-2"
                    >
                      <span className="flex h-6 w-6 items-center justify-center rounded-full bg-[#0F2F28] font-mono text-xs font-bold text-[#FDE68A]">
                        #{i + 1}
                      </span>
                      <img
                        src={shot.dataUrl}
                        alt={shot.name}
                        className="h-12 w-12 rounded object-cover"
                      />
                      <div className="min-w-0 flex-1">
                        <div className="truncate text-xs font-bold">{shot.name}</div>
                        <div className="text-[11px] text-[#6B7280]">
                          {shot.isValidPet
                            ? `Pawpularity ${shot.pawpularity.toFixed(1)} · Sharpness ${shot.sharpness.toFixed(3)}`
                            : shot.rejectReason || "Rejected by non-pet gate"}
                        </div>
                      </div>
                      {!shot.isValidPet ? (
                        <span className="rounded bg-rose-100 px-2 py-0.5 text-[11px] font-bold text-rose-800">
                          Not a Pet
                        </span>
                      ) : i === 0 ? (
                        <span className="rounded bg-emerald-100 px-2 py-0.5 text-[11px] font-bold text-emerald-800">
                          Best Cover
                        </span>
                      ) : null}
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Feature B: Printable Collector Card Preview */}
            <div className="rounded-xl border border-[#E6DFD2] bg-white p-4">
              <div className="flex items-center justify-between">
                <h4 className="font-semibold text-sm text-[#0F2F28]">
                  Commemorative Shelter Twin Collector Card
                </h4>
                {cardUrl && (
                  <a
                    href={cardUrl}
                    download="furgood-twin-collector-card.png"
                    className="inline-flex items-center gap-1 rounded-lg bg-[#0F2F28] px-3 py-1.5 text-xs font-bold text-[#FDE68A]"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Download PNG
                  </a>
                )}
              </div>
              {cardUrl ? (
                <img
                  src={cardUrl}
                  alt="Supporter Twin Card"
                  className="mt-3 w-full rounded-lg border border-amber-300 shadow-sm"
                />
              ) : (
                <p className="mt-2 text-xs text-[#6B7280]">
                  Collector card renders directly on HTML5 Canvas at $0.00 backend cost.
                </p>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
