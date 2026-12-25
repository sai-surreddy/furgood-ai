"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  Camera,
  Cpu,
  ExternalLink,
  Flame,
  Globe,
  HeartHandshake,
  ShieldCheck,
  Sparkles,
  Stethoscope,
} from "lucide-react";
import type { EdgeAdoptionModelBundle } from "@/lib/adoptionTrees";
import { evaluateBotGuard } from "@/lib/botGuard";
import {
  findTopShelterTwins,
  SAMPLE_SCENARIOS,
  type TwinIndexCluster,
} from "@/lib/sampleCatalogue";
import { liveTelemetry } from "@/lib/telemetryClient";
import {
  auditImageAntiAbuse,
  extractCanvasMetricsAndTensor,
  loadImageElement,
  renderEnhancedCanvasDataUrl,
  runBrowserVisionInference,
} from "@/lib/visionOnnx";
import type {
  CanvasMetrics,
  EnhancementPreset,
  ImageAbuseAudit,
  LanguageMode,
  LedgerEntry,
  LedgerSummary,
  PetProfileInput,
  TwinArchetypeMatch,
  VisionOnnxResult,
} from "@/lib/types";
import AuditCostLabTab, {
  type AntiAbuseReportExtra,
  type MetricsJson,
} from "./AuditCostLabTab";
import RescueDuelTab from "./RescueDuelTab";
import RescuerWidgetTab from "./RescuerWidgetTab";
import SandboxCheckoutModal, { type CheckoutRequest } from "./SandboxCheckoutModal";
import StudioTwinTab from "./StudioTwinTab";

type ActiveTab = "studio" | "duel" | "triage" | "audit";

const EMPTY_METRICS: CanvasMetrics = {
  lumaMean: 0.48,
  lumaStd: 0.18,
  lumaP05: 0.14,
  lumaP95: 0.85,
  dynamicRange: 0.71,
  shadowClipRatio: 0.04,
  highlightClipRatio: 0.02,
  satMean: 0.28,
  satStd: 0.14,
  centerLuma: 0.52,
  borderLuma: 0.44,
  centerBorderLumaDiff: 0.08,
  centerSat: 0.31,
  borderSat: 0.24,
  centerBorderSatDiff: 0.07,
  centerSharpness: 0.12,
  borderSharpness: 0.08,
  sharpnessFocusRatio: 1.25,
  edgeDensity: 0.18,
  cageBarScore: 0.04,
  warmthIndex: 0.06,
  thirdsEnergy: 0.14,
  colorEntropy: 0.65,
  aspectRatioClamped: 1.0,
  laplacianVar: 220,
  shannonEntropy: 4.5,
  top3ColorFrac: 0.35,
  dHashHex: "0000000000000000",
  originalWidth: 768,
  originalHeight: 768,
};

const EMPTY_VISION: VisionOnnxResult = {
  pawpularity: 44.0,
  flagProbs: new Array(12).fill(0.5),
  flagLabels: [],
  dogProb: 0.7,
  predictedSpecies: "dog",
  embedding64: [],
  manifoldCosine: 0.62,
  isLikelyPet: true,
  oodReason: null,
  inferenceMs: 0,
  backend: "canvas-fallback",
};

export default function FurGoodShell() {
  const [lang, setLang] = useState<LanguageMode>("en");
  const [activeTab, setActiveTab] = useState<ActiveTab>("studio");

  // Shared photo + studio state
  const initialSample = SAMPLE_SCENARIOS[0];
  const [activeSampleId, setActiveSampleId] = useState<string>(initialSample.id);
  const [activeImageUrl, setActiveImageUrl] = useState<string>(initialSample.src);
  const [enhancedImageUrl, setEnhancedImageUrl] = useState<string | null>(null);
  const [activePreset, setActivePreset] = useState<EnhancementPreset>("original");
  const [isProcessing, setIsProcessing] = useState<boolean>(false);

  const [pet, setPet] = useState<PetProfileInput>(initialSample.defaultPet);
  const [canvasMetrics, setCanvasMetrics] = useState<CanvasMetrics>(EMPTY_METRICS);
  const [baselineVision, setBaselineVision] = useState<VisionOnnxResult>(EMPTY_VISION);
  const [enhancedVision, setEnhancedVision] = useState<VisionOnnxResult | null>(null);
  const [imageAudit, setImageAudit] = useState<ImageAbuseAudit | null>(null);
  const [seenDHashes, setSeenDHashes] = useState<string[]>([]);

  // Loaded model bundles
  const [modelsLoaded, setModelsLoaded] = useState<boolean>(false);
  const [edgeBundle, setEdgeBundle] = useState<EdgeAdoptionModelBundle | null>(null);
  const [twinClusters, setTwinClusters] = useState<TwinIndexCluster[]>([]);
  const [antiAbuse, setAntiAbuse] = useState<AntiAbuseReportExtra | null>(null);
  const [metricsJson, setMetricsJson] = useState<MetricsJson | null>(null);

  // Live ledger & telemetry (initialized cleanly post-hydration for Next 16 Cache Components)
  const [ledgerEntries, setLedgerEntries] = useState<LedgerEntry[]>([]);
  const [ledgerSummary, setLedgerSummary] = useState<LedgerSummary | null>(null);
  const [totalNetRm, setTotalNetRm] = useState<number>(119.65);
  const [checkoutState, setCheckoutState] = useState<{
    request: CheckoutRequest | null;
    onCompleted?: (entry: LedgerEntry) => void;
  }>({ request: null });
  const [botVerdict, setBotVerdict] = useState(() =>
    evaluateBotGuard({
      sessionStartMs: 1766599970000,
      referenceNowMs: 1766600000000,
      interactionsCount: 4,
      clickTimestamps: [],
      pointerPositions: [],
      maxScrollRatio: 0.45,
      uploadedCustomOrSample: true,
      webdriverDetected: false,
      timezoneOffsetMin: -480,
      recentShares5m: 0,
      deviceAccounts24h: 1,
      ipSessions1h: 1,
    })
  );

  const refreshLedger = useCallback(async () => {
    try {
      const r = await fetch("/api/ledger", { cache: "no-store" });
      if (!r.ok) return;
      const d = (await r.json()) as {
        entries: LedgerEntry[];
        summary: LedgerSummary;
      };
      setLedgerEntries(d.entries);
      setLedgerSummary(d.summary);
      setTotalNetRm(d.summary.totalNetRm);
    } catch {
      // ignore network error
    }
  }, []);

  // Parallel model + ledger hydration on mount (zero waterfall)
  useEffect(() => {
    liveTelemetry.init();
    setBotVerdict(evaluateBotGuard(liveTelemetry.snapshot(), antiAbuse ?? undefined));
    const timer = setInterval(() => {
      setBotVerdict(evaluateBotGuard(liveTelemetry.snapshot(), antiAbuse ?? undefined));
    }, 2500);

    Promise.allSettled([
      fetch("/models/edge_adoption_model.json?v=v5").then((r) => (r.ok ? r.json() : null)),
      fetch("/models/shelter_twins_index.json?v=v5").then((r) => (r.ok ? r.json() : null)),
      fetch("/models/anti_abuse_manifold.json?v=v5").then((r) => (r.ok ? r.json() : null)),
      fetch("/models/metrics.json?v=v5").then((r) => (r.ok ? r.json() : null)),
    ]).then(([edgeR, twinsR, antiR, metR]) => {
      if (edgeR.status === "fulfilled" && edgeR.value) {
        setEdgeBundle(edgeR.value as EdgeAdoptionModelBundle);
      }
      if (twinsR.status === "fulfilled" && twinsR.value?.twins) {
        setTwinClusters(twinsR.value.twins as TwinIndexCluster[]);
      }
      if (antiR.status === "fulfilled" && antiR.value) {
        setAntiAbuse(antiR.value as AntiAbuseReportExtra);
      }
      if (metR.status === "fulfilled" && metR.value) {
        setMetricsJson(metR.value as MetricsJson);
      }
      setModelsLoaded(true);
    });

    void refreshLedger();
    return () => clearInterval(timer);
  }, [refreshLedger]);

  // Analyze current image once model bundles have hydrated
  useEffect(() => {
    if (!modelsLoaded) return;
    let cancelled = false;
    async function analyze() {
      setIsProcessing(true);
      try {
        const img = await loadImageElement(activeImageUrl);
        const { metrics, chw224 } = extractCanvasMetricsAndTensor(img);
        const vis = await runBrowserVisionInference(
          chw224,
          metrics,
          antiAbuse,
          twinClusters
        );
        if (cancelled) return;
        setCanvasMetrics(metrics);
        setBaselineVision(vis);
        setImageAudit(
          auditImageAntiAbuse(
            metrics,
            vis,
            seenDHashes.filter((h) => h !== metrics.dHashHex)
          )
        );
        setSeenDHashes((prev) =>
          prev.includes(metrics.dHashHex) ? prev : [...prev.slice(-20), metrics.dHashHex]
        );
      } catch {
        // ignore abort on fast sample switch
      } finally {
        if (!cancelled) setIsProcessing(false);
      }
    }
    void analyze();
    return () => {
      cancelled = true;
    };
  }, [activeImageUrl, antiAbuse, twinClusters, modelsLoaded]);

  // Re-render and re-score enhanced preview when preset changes
  useEffect(() => {
    let cancelled = false;
    async function applyPreset() {
      if (activePreset === "original") {
        setEnhancedImageUrl(null);
        setEnhancedVision(null);
        return;
      }
      try {
        const img = await loadImageElement(activeImageUrl);
        const enhUrl = renderEnhancedCanvasDataUrl(img, activePreset, canvasMetrics);
        if (!enhUrl || cancelled) return;
        const enhImg = await loadImageElement(enhUrl);
        const { metrics: m2, chw224 } = extractCanvasMetricsAndTensor(enhImg);
        const vis2 = await runBrowserVisionInference(
          chw224,
          m2,
          antiAbuse,
          twinClusters
        );
        if (cancelled) return;
        setEnhancedImageUrl(enhUrl);
        setEnhancedVision(vis2);
      } catch {
        // ignore cancel
      }
    }
    void applyPreset();
    return () => {
      cancelled = true;
    };
  }, [activePreset, activeImageUrl, canvasMetrics, antiAbuse, twinClusters]);

  const matchedTwins: TwinArchetypeMatch[] = React.useMemo(() => {
    const activeVis =
      activePreset !== "original" && enhancedVision ? enhancedVision : baselineVision;
    return findTopShelterTwins(
      activeVis.embedding64,
      activeVis.predictedSpecies,
      twinClusters,
      3
    );
  }, [activePreset, enhancedVision, baselineVision, twinClusters]);

  const handleSelectSample = (sampleId: string) => {
    const found = SAMPLE_SCENARIOS.find((s) => s.id === sampleId);
    if (!found) return;
    liveTelemetry.markUploadOrInteraction();
    setIsProcessing(true);
    setImageAudit(null);
    setActiveSampleId(found.id);
    setActivePreset("original");
    setActiveImageUrl(found.src);
    setPet(found.defaultPet);
  };

  const handleUploadFile = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        liveTelemetry.markUploadOrInteraction();
        setIsProcessing(true);
        setImageAudit(null);
        setActiveSampleId("custom");
        setActivePreset("original");
        setActiveImageUrl(reader.result);
      }
    };
    reader.readAsDataURL(file);
  };

  const logTransaction = async (payload: {
    type: "pledge" | "supporter_pass" | "duel_match" | "rescue_triage";
    petName: string;
    stateName: string;
    grossRm: number;
    paymentRail?: "DuitNow QR" | "FPX";
  }): Promise<LedgerEntry | null> => {
    liveTelemetry.recordShare();
    const verdict = evaluateBotGuard(liveTelemetry.snapshot(), antiAbuse ?? undefined);
    try {
      const res = await fetch("/api/ledger", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...payload,
          paymentRail: payload.paymentRail ?? (payload.grossRm > 285.71 ? "FPX" : "DuitNow QR"),
          verifiedHuman: !verdict.isFlaggedBot,
          botScore: verdict.botProbability,
        }),
      });
      if (!res.ok) return null;
      const data = (await res.json()) as { entry?: LedgerEntry };
      await refreshLedger();
      return data.entry ?? null;
    } catch {
      return null;
    }
  };

  const openCheckout = (
    request: CheckoutRequest,
    onCompleted?: (entry: LedgerEntry) => void
  ) => {
    liveTelemetry.markUploadOrInteraction();
    setCheckoutState({ request, onCompleted });
  };

  const navTabs: {
    id: ActiveTab;
    label: string;
    labelBm: string;
    icon: React.ReactNode;
  }[] = [
    {
      id: "studio",
      label: "Photo Studio & Twins",
      labelBm: "Studio Foto & Kembar",
      icon: <Camera className="h-4 w-4" />,
    },
    {
      id: "duel",
      label: "Daily Rescue Duel",
      labelBm: "Cabaran Harian",
      icon: <Flame className="h-4 w-4" />,
    },
    {
      id: "triage",
      label: "Rescuer Triage & Widget",
      labelBm: "Triage & Widget",
      icon: <Stethoscope className="h-4 w-4" />,
    },
    {
      id: "audit",
      label: "Anti-Abuse & Cost Lab",
      labelBm: "Anti-Bot & Kos",
      icon: <Cpu className="h-4 w-4" />,
    },
  ];

  return (
    <div className="min-h-screen pb-24 md:pb-16">
      {/* Top Editorial Navigation Header */}
      <header className="fg-header-glass sticky top-0 z-30">
        <div className="mx-auto max-w-7xl px-4 py-2.5 sm:px-6">
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-[#0F2F28] to-[#0D9488] text-[#FDE68A] shadow-sm ring-1 ring-black/5">
                <HeartHandshake className="h-5 w-5" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <span className="font-display text-lg font-extrabold tracking-tight text-[#0F2F28]">
                    FurGood AI
                  </span>
                  <span className="rounded-full bg-teal-100/90 px-2 py-0.5 font-mono text-[10px] font-bold text-teal-900">
                    PETFINDER.MY
                  </span>
                  <span className="hidden rounded-full border border-amber-200 bg-amber-50 px-2 py-0.5 font-mono text-[10px] font-bold text-amber-900 lg:inline-flex">
                    EDGE v2
                  </span>
                </div>
                <p className="hidden text-[11px] text-[#4B5563] sm:block">
                  {lang === "bm"
                    ? "Visi ONNX Pelayar + LightGBM Multimodal · Kos Pelayan $0.00"
                    : "Browser ONNX Vision + Multimodal LightGBM · $0.00 AI Compute"}
                </p>
              </div>
            </div>

            {/* Live Status Pills & Bilingual Switch */}
            <div className="flex flex-wrap items-center gap-1.5 sm:gap-2">
              <div className="hidden items-center gap-1.5 rounded-full border border-[#D6CFC2] bg-white/90 px-2.5 py-1 font-mono text-[11px] font-semibold text-[#0F2F28] lg:inline-flex">
                <span
                  className={`h-2 w-2 rounded-full ${
                    baselineVision.backend === "wasm-onnx"
                      ? "bg-emerald-500 shadow-[0_0_6px_rgba(16,185,129,0.7)]"
                      : "bg-amber-500"
                  }`}
                />
                <span>
                  {baselineVision.backend === "wasm-onnx"
                    ? "ONNX WASM Active ($0)"
                    : "Canvas Core Ready ($0)"}
                </span>
              </div>

              <div
                className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-1 font-mono text-[11px] font-bold ${
                  botVerdict.isFlaggedBot
                    ? "border-rose-200 bg-rose-50 text-rose-900"
                    : "border-emerald-200 bg-emerald-50/90 text-emerald-900"
                }`}
              >
                <ShieldCheck className="h-3.5 w-3.5" />
                <span className="tabular-nums">Trust {botVerdict.trustScore}%</span>
              </div>

              <div className="inline-flex items-center gap-1 rounded-full bg-[#0F2F28] px-3 py-1 font-mono text-[11px] font-bold text-[#FDE68A] shadow-sm">
                <span className="tabular-nums">Pool: RM {totalNetRm.toFixed(2)}</span>
              </div>

              <Link
                href="/sandbox"
                className="hidden items-center gap-1 rounded-full border border-teal-300 bg-teal-50/80 px-2.5 py-1 text-[11px] font-bold text-teal-950 transition hover:bg-teal-100 sm:inline-flex"
              >
                <span>{lang === "bm" ? "Halaman Demo" : "Host Sandbox"}</span>
                <ExternalLink className="h-3 w-3" />
              </Link>

              <button
                type="button"
                onClick={() => setLang((l) => (l === "en" ? "bm" : "en"))}
                className="inline-flex items-center gap-1 rounded-full border border-[#D6CFC2] bg-white px-2.5 py-1 text-xs font-bold text-[#0F2F28] transition hover:bg-[#F5EFE6]"
                title="Switch English / Bahasa Melayu"
              >
                <Globe className="h-3.5 w-3.5 text-[#0D9488]" />
                <span>{lang === "en" ? "EN | BM" : "BM | EN"}</span>
              </button>
            </div>
          </div>

          {/* 4 Main Hub Tabs (Desktop / Tablet) */}
          <nav className="mt-2.5 hidden gap-2 overflow-x-auto pb-0.5 md:flex">
            {navTabs.map((t) => {
              const active = activeTab === t.id;
              return (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setActiveTab(t.id)}
                  className={`inline-flex shrink-0 items-center gap-2 rounded-xl px-4 py-2 text-xs font-bold transition ${
                    active
                      ? "bg-gradient-to-r from-[#0F2F28] to-[#11453C] text-[#FDE68A] shadow-md ring-1 ring-amber-200/35"
                      : "border border-[#E6DFD2]/90 bg-white/80 text-[#0F2F28] hover:border-[#0D9488]/40 hover:bg-[#F5EFE6]"
                  }`}
                >
                  {t.icon}
                  <span>{lang === "bm" ? t.labelBm : t.label}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Compact Editorial Proof Ribbon */}
      <div className="mx-auto mt-4 max-w-7xl px-4 sm:px-6">
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-[#D8CEBD] bg-gradient-to-r from-[#FFFDF9] via-white to-[#F2FBF9] px-4 py-2.5 text-[11px] shadow-xs backdrop-blur-sm">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[#374151]">
            <span className="inline-flex items-center gap-1.5 font-semibold text-[#0F2F28]">
              <Sparkles className="h-3.5 w-3.5 text-amber-600" />
              {lang === "bm"
                ? "Diaudit pada 14,993 profil PetFinder.my + 9,912 foto Pawpularity"
                : "Audited on 14,993 PetFinder.my listings + 9,912 Pawpularity portraits"}
            </span>
            <span className="font-mono text-teal-900 font-semibold">
              50.8% solo-rescuer focus · 0 RescuerID overlap
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-2 font-mono text-[10px]">
            <span className="rounded-md bg-emerald-50 px-2 py-0.5 font-bold text-emerald-900 border border-emerald-200">
              {metricsJson?.adoptionAblationLadder?.[3]
                ? `Edge AUC ${metricsJson.adoptionAblationLadder[3].oofAuc.toFixed(4)} · ECE ${(metricsJson.adoptionAblationLadder[3].ece10 ?? 0.0086).toFixed(4)}`
                : "Edge AUC 0.7683 · ECE 0.0086"}
            </span>
            {ledgerSummary?.blobActive && (
              <span className="rounded-md bg-teal-50 px-2 py-0.5 font-bold text-teal-900 border border-teal-200">
                Blob Durable Ledger (sin1)
              </span>
            )}
            <span className="rounded-md bg-amber-50 px-2 py-0.5 font-bold text-amber-900 border border-amber-200">
              99.8–100% Margin Saved
            </span>
          </div>
        </div>
      </div>

      {/* Active Workspace Body */}
      <main className="mx-auto mt-4 max-w-7xl px-4 sm:px-6">
        {activeTab === "studio" && (
          <div className="fg-tab-panel">
            <StudioTwinTab
              lang={lang}
              activeSampleId={activeSampleId}
              activeImageUrl={activeImageUrl}
              enhancedImageUrl={enhancedImageUrl}
              activePreset={activePreset}
              baselineVision={baselineVision}
              enhancedVision={enhancedVision}
              canvasMetrics={canvasMetrics}
              imageAudit={imageAudit}
              twins={matchedTwins}
              twinClusters={twinClusters}
              antiAbuse={antiAbuse}
              isProcessing={isProcessing}
              onSelectSample={handleSelectSample}
              onUploadFile={handleUploadFile}
              onSelectPreset={(p) => {
                liveTelemetry.markUploadOrInteraction();
                setActivePreset(p);
              }}
              onOpenCheckout={openCheckout}
              onSendToTriage={() => setActiveTab("triage")}
            />
          </div>
        )}

        {activeTab === "duel" && (
          <div className="fg-tab-panel">
            <RescueDuelTab
              lang={lang}
              botVerdict={botVerdict}
              ledgerEntries={ledgerEntries}
              ledgerSummary={ledgerSummary}
              onRecordInteraction={() => liveTelemetry.markUploadOrInteraction()}
              onClaimMatch={async (score, total) => {
                const entry = await logTransaction({
                  type: "duel_match",
                  petName: `Daily Rescue Duel (${score}/${total} verified)`,
                  stateName: "Pulau Pinang",
                  grossRm: 2,
                });
                return Boolean(entry);
              }}
            />
          </div>
        )}

        {activeTab === "triage" && (
          <div className="fg-tab-panel">
            <RescuerWidgetTab
              lang={lang}
              pet={pet}
              vision={
                activePreset !== "original" && enhancedVision
                  ? enhancedVision
                  : baselineVision
              }
              canvasMetrics={canvasMetrics}
              imageAudit={imageAudit}
              activeImageUrl={enhancedImageUrl || activeImageUrl}
              activePreset={activePreset}
              edgeBundle={edgeBundle}
              onChangePet={setPet}
              onApplyStudioGlow={() => {
                liveTelemetry.markUploadOrInteraction();
                setActivePreset("studio_glow");
              }}
              onOpenCheckout={openCheckout}
            />
          </div>
        )}

        {activeTab === "audit" && (
          <div className="fg-tab-panel">
            <AuditCostLabTab
              lang={lang}
              metrics={metricsJson}
              antiAbuse={antiAbuse}
              twinClusters={twinClusters}
            />
          </div>
        )}
      </main>

      {/* Clean Attribution Footer */}
      <footer className="mx-auto mt-10 max-w-7xl border-t border-[#E6DFD2] px-4 pt-5 text-xs text-[#6B7280] sm:px-6">
        <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
          <div>
            <strong className="text-[#0F2F28]">FurGood AI</strong> · Built for{" "}
            <span className="font-semibold text-[#0F2F28]">PetFinder.my - AI Fur Good</span> using synthetic portraits &amp; anonymized cohort centroids (zero raw listings exposed). Licensed MIT / Apache 2.0 / CC BY 4.0.
          </div>
          <div className="flex flex-wrap items-center gap-3 font-semibold text-[#0D9488]">
            <Link href="/sandbox" className="hover:underline">
              PetFinder Host Sandbox
            </Link>
            <a
              href="https://www.kaggle.com/code/saisurreddy/furgood-ai-verification-showcase"
              target="_blank"
              rel="noreferrer"
              className="hover:underline"
            >
              Kaggle Notebook
            </a>
            <a
              href="https://github.com/sai-surreddy/furgood-ai"
              target="_blank"
              rel="noreferrer"
              className="hover:underline"
            >
              GitHub Source
            </a>
          </div>
        </div>
      </footer>

      {/* DuitNow QR / FPX Smart-Rail Sandbox Checkout Modal */}
      <SandboxCheckoutModal
        open={Boolean(checkoutState.request)}
        lang={lang}
        request={checkoutState.request}
        blobActive={Boolean(ledgerSummary?.blobActive)}
        onClose={() => setCheckoutState({ request: null })}
        onConfirm={async (payload) => {
          const entry = await logTransaction(payload);
          if (entry && checkoutState.onCompleted) {
            checkoutState.onCompleted(entry);
          }
          return entry;
        }}
      />

      {/* Mobile Bottom Tab Dock */}
      <nav className="fg-header-glass fixed inset-x-0 bottom-0 z-30 grid grid-cols-4 gap-1 border-t border-[#E6DFD2] p-1.5 md:hidden">
        {navTabs.map((t) => {
          const active = activeTab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => setActiveTab(t.id)}
              className={`flex flex-col items-center justify-center gap-0.5 rounded-lg py-1.5 text-[10px] font-bold transition ${
                active ? "bg-[#0F2F28] text-[#FDE68A]" : "text-[#0F2F28]"
              }`}
            >
              {t.icon}
              <span className="truncate px-1">{t.id === "studio" ? "Studio" : t.id === "duel" ? "Duel" : t.id === "triage" ? "Triage" : "Audit"}</span>
            </button>
          );
        })}
      </nav>
    </div>
  );
}
