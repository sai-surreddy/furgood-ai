"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Camera,
  Cpu,
  Flame,
  Globe,
  HeartHandshake,
  ShieldCheck,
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
  const [edgeBundle, setEdgeBundle] = useState<EdgeAdoptionModelBundle | null>(null);
  const [twinClusters, setTwinClusters] = useState<TwinIndexCluster[]>([]);
  const [antiAbuse, setAntiAbuse] = useState<AntiAbuseReportExtra | null>(null);
  const [metricsJson, setMetricsJson] = useState<MetricsJson | null>(null);

  // Live ledger & telemetry (initialized cleanly post-hydration for Next 16 Cache Components)
  const [ledgerEntries, setLedgerEntries] = useState<LedgerEntry[]>([]);
  const [totalNetRm, setTotalNetRm] = useState<number>(119.65);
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
        summary: { totalNetRm: number };
      };
      setLedgerEntries(d.entries);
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
      fetch("/models/edge_adoption_model.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/models/shelter_twins_index.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/models/anti_abuse_manifold.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/models/metrics.json").then((r) => (r.ok ? r.json() : null)),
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
    });

    void refreshLedger();
    return () => clearInterval(timer);
  }, [refreshLedger]);

  // Analyze current image whenever image URL or antiAbuse gate loads
  useEffect(() => {
    let cancelled = false;
    async function analyze() {
      setIsProcessing(true);
      try {
        const img = await loadImageElement(activeImageUrl);
        const { metrics, chw224 } = extractCanvasMetricsAndTensor(img);
        const vis = await runBrowserVisionInference(chw224, metrics, antiAbuse);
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
  }, [activeImageUrl, antiAbuse]);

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
        const vis2 = await runBrowserVisionInference(chw224, m2, antiAbuse);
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
  }, [activePreset, activeImageUrl, canvasMetrics, antiAbuse]);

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
  }): Promise<boolean> => {
    liveTelemetry.recordShare();
    const verdict = evaluateBotGuard(liveTelemetry.snapshot(), antiAbuse ?? undefined);
    try {
      const res = await fetch("/api/ledger", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...payload,
          paymentRail: payload.grossRm > 285 ? "FPX" : "DuitNow QR",
          verifiedHuman: !verdict.isFlaggedBot,
          botScore: verdict.botProbability,
        }),
      });
      if (!res.ok) return false;
      await refreshLedger();
      return true;
    } catch {
      return false;
    }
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
    <div className="min-h-screen bg-[#FFFBF4] pb-16">
      {/* Top Editorial Navigation Header */}
      <header className="sticky top-0 z-30 border-b border-[#E5DEC9] bg-[#FFFBF4]/95 backdrop-blur">
        <div className="mx-auto max-w-7xl px-4 py-3 sm:px-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#0F2F28] text-[#FBBF24] shadow-sm">
                <HeartHandshake className="h-5 w-5" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <span className="font-display text-lg font-extrabold tracking-tight text-[#0F2F28]">
                    FurGood AI
                  </span>
                  <span className="rounded-full bg-teal-100 px-2 py-0.5 font-mono text-[10px] font-bold text-teal-900">
                    PETFINDER.MY
                  </span>
                </div>
                <p className="text-[11px] text-[#4B5563]">
                  Client-Side ONNX Vision + Multimodal LightGBM · Zero-Cost Edge Deployment
                </p>
              </div>
            </div>

            {/* Live Status Pills & Bilingual Switch */}
            <div className="flex flex-wrap items-center gap-2">
              <div className="hidden items-center gap-1.5 rounded-full border border-[#D6CFC2] bg-white px-3 py-1 font-mono text-[11px] font-semibold text-[#0F2F28] sm:inline-flex">
                <span
                  className={`h-2 w-2 rounded-full ${
                    baselineVision.backend === "wasm-onnx"
                      ? "bg-emerald-500"
                      : "bg-amber-500"
                  }`}
                />
                <span>
                  {baselineVision.backend === "wasm-onnx"
                    ? "ONNX WASM Active ($0)"
                    : "Canvas Core Ready ($0)"}
                </span>
              </div>

              <div className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 font-mono text-[11px] font-bold text-emerald-900">
                <ShieldCheck className="h-3.5 w-3.5" />
                <span>Trust {botVerdict.trustScore}%</span>
              </div>

              <div className="inline-flex items-center gap-1.5 rounded-full bg-[#0F2F28] px-3 py-1 font-mono text-[11px] font-bold text-[#FDE68A]">
                <span>Sandbox Pool: RM {totalNetRm.toFixed(2)}</span>
              </div>

              <button
                type="button"
                onClick={() => setLang((l) => (l === "en" ? "bm" : "en"))}
                className="inline-flex items-center gap-1 rounded-full border border-[#D6CFC2] bg-white px-2.5 py-1 text-xs font-bold text-[#0F2F28] hover:bg-[#F5EFE6]"
                title="Switch English / Bahasa Melayu"
              >
                <Globe className="h-3.5 w-3.5 text-[#0D9488]" />
                <span>{lang === "en" ? "EN | BM" : "BM | EN"}</span>
              </button>
            </div>
          </div>

          {/* 4 Main Hub Tabs */}
          <nav className="mt-3 flex gap-1.5 overflow-x-auto pb-1">
            {navTabs.map((t) => {
              const active = activeTab === t.id;
              return (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setActiveTab(t.id)}
                  className={`inline-flex shrink-0 items-center gap-2 rounded-xl px-4 py-2 text-xs font-bold transition ${
                    active
                      ? "bg-[#0F2F28] text-[#FDE68A] shadow-sm"
                      : "bg-[#F3ECE0] text-[#0F2F28] hover:bg-[#E7DEC9]"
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

      {/* Active Workspace Body */}
      <main className="mx-auto mt-6 max-w-7xl px-4 sm:px-6">
        {activeTab === "studio" && (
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
            antiAbuse={antiAbuse}
            isProcessing={isProcessing}
            onSelectSample={handleSelectSample}
            onUploadFile={handleUploadFile}
            onSelectPreset={(p) => {
              liveTelemetry.markUploadOrInteraction();
              setActivePreset(p);
            }}
            onLogSandboxTransaction={logTransaction}
            onSendToTriage={() => setActiveTab("triage")}
          />
        )}

        {activeTab === "duel" && (
          <RescueDuelTab
            lang={lang}
            botVerdict={botVerdict}
            ledgerEntries={ledgerEntries}
            onRecordInteraction={() => liveTelemetry.markUploadOrInteraction()}
            onClaimMatch={async (score, total) => {
              const ok = await logTransaction({
                type: "duel_match",
                petName: `Daily Rescue Duel (${score}/${total} verified)`,
                stateName: "Pulau Pinang",
                grossRm: 2,
              });
              return ok;
            }}
          />
        )}

        {activeTab === "triage" && (
          <RescuerWidgetTab
            lang={lang}
            pet={pet}
            vision={
              activePreset !== "original" && enhancedVision
                ? enhancedVision
                : baselineVision
            }
            canvasMetrics={canvasMetrics}
            activeImageUrl={enhancedImageUrl || activeImageUrl}
            activePreset={activePreset}
            edgeBundle={edgeBundle}
            onChangePet={setPet}
            onApplyStudioGlow={() => {
              liveTelemetry.markUploadOrInteraction();
              setActivePreset("studio_glow");
            }}
            onLogTriagePledge={(petName, stateName, grossRm) =>
              logTransaction({
                type: "rescue_triage",
                petName,
                stateName,
                grossRm,
              })
            }
          />
        )}

        {activeTab === "audit" && (
          <AuditCostLabTab
            lang={lang}
            metrics={metricsJson}
            antiAbuse={antiAbuse}
          />
        )}
      </main>
    </div>
  );
}
