"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import {
  AlertTriangle,
  BarChart3,
  Check,
  Code2,
  Copy,
  Download,
  ExternalLink,
  HeartPulse,
  MapPin,
  Sparkles,
  Wallet,
} from "lucide-react";
import labelsData from "@/data/petfinderLabels.json";
import {
  type EdgeAdoptionModelBundle,
  analyzeTextRidge,
  evaluateAdoptionRisk,
  optimizeStateAllocation,
} from "@/lib/adoptionTrees";
import { exportWhatsAppRescuePoster } from "@/lib/posterExport";
import type {
  CanvasMetrics,
  EnhancementPreset,
  ImageAbuseAudit,
  LanguageMode,
  LedgerEntry,
  PetProfileInput,
  VisionOnnxResult,
} from "@/lib/types";
import type { CheckoutRequest } from "./SandboxCheckoutModal";

interface RescuerWidgetTabProps {
  lang: LanguageMode;
  pet: PetProfileInput;
  vision: VisionOnnxResult;
  canvasMetrics: CanvasMetrics;
  imageAudit?: ImageAbuseAudit | null;
  activeImageUrl: string;
  activePreset?: EnhancementPreset;
  edgeBundle: EdgeAdoptionModelBundle | null;
  onChangePet: (next: PetProfileInput) => void;
  onApplyStudioGlow?: () => void;
  onOpenCheckout: (
    request: CheckoutRequest,
    onCompleted?: (entry: LedgerEntry) => void
  ) => void;
}

const HEALTH_BUCKETS = ["Same Day", "1–7 Days", "8–30 Days", "31–90 Days", ">100 Days"] as const;

export default function RescuerWidgetTab({
  lang,
  pet,
  vision,
  canvasMetrics,
  imageAudit = null,
  activeImageUrl,
  activePreset = "original",
  edgeBundle,
  onChangePet,
  onApplyStudioGlow,
  onOpenCheckout,
}: RescuerWidgetTabProps) {
  const [posterUrl, setPosterUrl] = useState<string | null>(null);
  const [makingPoster, setMakingPoster] = useState(false);
  const [copiedWa, setCopiedWa] = useState(false);
  const [sponsorBudgetRm, setSponsorBudgetRm] = useState(5000);
  const [equityWeight, setEquityWeight] = useState(0.75);
  const [pledgedMsg, setPledgedMsg] = useState<string | null>(null);
  const widgetHostRef = useRef<HTMLDivElement | null>(null);

  const stateName = useMemo(() => {
    return (
      labelsData.states.find((s) => s.id === pet.stateId)?.name ?? "Selangor"
    );
  }, [pet.stateId]);

  const breedsForSpecies = useMemo(
    () => (pet.species === "dog" ? labelsData.breeds.dog : labelsData.breeds.cat),
    [pet.species]
  );

  const risk = useMemo(
    () => evaluateAdoptionRisk(pet, vision, canvasMetrics, edgeBundle),
    [pet, vision, canvasMetrics, edgeBundle]
  );

  const textAnalysis = useMemo(
    () => analyzeTextRidge(pet.name, pet.description, edgeBundle),
    [pet.name, pet.description, edgeBundle]
  );

  const knapsack = useMemo(
    () => optimizeStateAllocation(sponsorBudgetRm, equityWeight, edgeBundle?.statePrior),
    [sponsorBudgetRm, equityWeight, edgeBundle]
  );

  // Sync interactive Shadow-DOM /widget.js embed live whenever pet profile updates
  useEffect(() => {
    const host = widgetHostRef.current;
    if (!host) return;
    host.innerHTML = "";
    const el = document.createElement("div");
    el.className = "furgood-widget";
    el.setAttribute("data-pet-name", pet.name || "Shelter Pet");
    el.setAttribute("data-type", pet.species === "dog" ? "1" : "2");
    el.setAttribute("data-age", String(pet.ageMonths));
    el.setAttribute("data-photos", String(pet.photoAmt));
    el.setAttribute("data-sterilized", String(pet.sterilized));
    el.setAttribute("data-color1", String(pet.color1));
    el.setAttribute("data-state", stateName);
    el.setAttribute("data-hub-url", typeof window !== "undefined" ? window.location.origin : "/");
    host.appendChild(el);

    const mount = () => {
      const w = window as unknown as {
        __FURGOOD_PILL_WEIGHTS__?: { intercept: number; coef: number[] };
        FurGoodWidget?: { mountAll: () => void };
      };
      if (edgeBundle?.pillModel) {
        w.__FURGOOD_PILL_WEIGHTS__ = edgeBundle.pillModel;
      }
      w.FurGoodWidget?.mountAll();
    };

    if ((window as unknown as { FurGoodWidget?: unknown }).FurGoodWidget) {
      mount();
    } else {
      const existing = document.querySelector('script[src="/widget.js"]');
      if (!existing) {
        const sc = document.createElement("script");
        sc.src = "/widget.js";
        sc.async = true;
        sc.onload = mount;
        document.body.appendChild(sc);
      } else {
        existing.addEventListener("load", mount, { once: true });
      }
    }
  }, [pet.name, pet.species, pet.ageMonths, pet.photoAmt, pet.sterilized, pet.color1, stateName, edgeBundle]);

  const applyCounterfactual = (leverId: string) => {
    if (leverId === "photos_to_5") {
      onChangePet({ ...pet, photoAmt: Math.max(5, pet.photoAmt) });
    } else if (leverId === "vet_sponsor_kit") {
      onChangePet({ ...pet, vaccinated: 1, dewormed: 1 });
    } else if (leverId === "studio_glow") {
      onApplyStudioGlow?.();
    } else if (leverId === "bilingual_bio_cta") {
      const base = pet.description.trim();
      onChangePet({
        ...pet,
        name: pet.name.trim() || "Milo",
        description:
          `${base} Gentle, house-trained & good with family! WhatsApp 012-3456789 (${stateName}) for viewing.`.trim(),
      });
    }
  };

  const handleGeneratePoster = async () => {
    setMakingPoster(true);
    try {
      const url = await exportWhatsAppRescuePoster({
        imageDataUrl: activeImageUrl,
        pet,
        stateName,
        vision,
        risk,
        lang,
      });
      setPosterUrl(url);
    } finally {
      setMakingPoster(false);
    }
  };

  const handleCopyWhatsAppText = async () => {
    const bioEn = `*ADOPT OR SPONSOR CARE: ${pet.name || "Shelter Sweetheart"}* 🐾\nSpecies: ${pet.species === "dog" ? "Dog" : "Cat"} · Age: ${pet.ageMonths}m · Location: ${stateName}, Malaysia\nCare status: ${pet.vaccinated === 1 ? "Vaccinated ✅" : "Needs vaccine"} | ${pet.sterilized === 1 ? "Sterilized ✅" : "Pre-sterilization"}\nEst. Care: RM ${risk.estimatedCareCostRm}/mo\nStory: ${pet.description}\nReply to arrange viewing via PetFinder.my / FurGood AI!`;
    try {
      await navigator.clipboard.writeText(bioEn);
      setCopiedWa(true);
      setTimeout(() => setCopiedWa(false), 2500);
    } catch {
      // ignore clipboard error
    }
  };

  const embedSnippet = `<div class="furgood-widget"\n  data-pet-name="${pet.name || "Shelter Pet"}" data-type="${pet.species === "dog" ? 1 : 2}"\n  data-age="${pet.ageMonths}" data-photos="${pet.photoAmt}" data-state="${stateName}"></div>\n<script src="https://furgood-ai.vercel.app/widget.js" async></script>`;

  const isBlockedImage = Boolean(imageAudit && !imageAudit.passed);

  return (
    <div className="space-y-6">
      {isBlockedImage && (
        <div className="rounded-xl border border-rose-300 bg-rose-50 px-4 py-3 text-xs text-rose-950">
          <strong className="font-bold">Non-Pet or Blocked Studio Upload:</strong>{" "}
          {imageAudit?.reasons.join(" · ") || "Upload a genuine dog or cat portrait in Photo Studio before generating a PetFinder rescue poster."}
        </div>
      )}
      {/* Row 1: 15-Second Zero-CRM Rescuer Intake + Real-Time Multimodal Diagnosis */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="fg-card p-5 lg:col-span-6">
          <div className="flex items-center justify-between border-b border-[#EFEAE0] pb-3">
            <div>
              <h2 className="font-display text-xl font-bold text-[#0F2F28]">
                {lang === "bm"
                  ? "Triage Penyelamat 15-Saat (Tanpa Log Masuk)"
                  : "15-Second Zero-CRM Rescuer Intake"}
              </h2>
              <p className="text-xs text-[#6B7280]">
                Built for the 92.9% everyday rescuers listing 1–5 animals. Auto-scored with Photo ONNX + LightGBM.
              </p>
            </div>
            <button
              type="button"
              onClick={() => onChangePet({ ...pet, species: vision.predictedSpecies })}
              className="rounded-lg bg-teal-50 px-2.5 py-1 text-[11px] font-bold text-teal-900 border border-teal-200"
            >
              Sync Photo ({vision.predictedSpecies === "dog" ? "Dog" : "Cat"})
            </button>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-3 text-xs sm:grid-cols-3">
            <label className="block">
              <span className="font-semibold text-[#374151]">Pet Name</span>
              <input
                type="text"
                value={pet.name}
                onChange={(e) => onChangePet({ ...pet, name: e.target.value })}
                className="mt-1 w-full rounded-lg border border-[#D6CFC2] bg-[#FFFBF4] px-2.5 py-2 font-medium"
                placeholder="e.g. Kopi"
              />
            </label>

            <label className="block">
              <span className="font-semibold text-[#374151]">Species</span>
              <select
                value={pet.species}
                onChange={(e) =>
                  onChangePet({
                    ...pet,
                    species: e.target.value as "dog" | "cat",
                    breed1: e.target.value === "dog" ? 307 : 266,
                  })
                }
                className="mt-1 w-full rounded-lg border border-[#D6CFC2] bg-[#FFFBF4] px-2.5 py-2 font-medium"
              >
                <option value="dog">Dog (Anjing)</option>
                <option value="cat">Cat (Kucing)</option>
              </select>
            </label>

            <label className="block">
              <span className="font-semibold text-[#374151]">State (Negeri)</span>
              <select
                value={pet.stateId}
                onChange={(e) => onChangePet({ ...pet, stateId: Number(e.target.value) })}
                className="mt-1 w-full rounded-lg border border-[#D6CFC2] bg-[#FFFBF4] px-2.5 py-2 font-medium"
              >
                {labelsData.states.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.name}
                  </option>
                ))}
              </select>
            </label>

            <label className="block">
              <span className="font-semibold text-[#374151]">Age (Months)</span>
              <input
                type="number"
                min={0}
                max={240}
                value={pet.ageMonths}
                onChange={(e) =>
                  onChangePet({ ...pet, ageMonths: Math.max(0, Number(e.target.value) || 0) })
                }
                className="mt-1 w-full rounded-lg border border-[#D6CFC2] bg-[#FFFBF4] px-2.5 py-2 font-medium"
              />
            </label>

            <label className="block">
              <span className="font-semibold text-[#374151]">Primary Breed</span>
              <select
                value={pet.breed1}
                onChange={(e) => onChangePet({ ...pet, breed1: Number(e.target.value) })}
                className="mt-1 w-full rounded-lg border border-[#D6CFC2] bg-[#FFFBF4] px-2.5 py-2 font-medium"
              >
                {breedsForSpecies.slice(0, 40).map((b) => (
                  <option key={b.id} value={b.id}>
                    {b.name}
                  </option>
                ))}
              </select>
            </label>

            <label className="block">
              <span className="font-semibold text-[#374151]">Primary Color</span>
              <select
                value={pet.color1}
                onChange={(e) => onChangePet({ ...pet, color1: Number(e.target.value) })}
                className="mt-1 w-full rounded-lg border border-[#D6CFC2] bg-[#FFFBF4] px-2.5 py-2 font-medium"
              >
                {labelsData.colors.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </select>
            </label>

            <label className="block">
              <span className="font-semibold text-[#374151]">Vaccinated</span>
              <select
                value={pet.vaccinated}
                onChange={(e) =>
                  onChangePet({ ...pet, vaccinated: Number(e.target.value) as 1 | 2 | 3 })
                }
                className="mt-1 w-full rounded-lg border border-[#D6CFC2] bg-[#FFFBF4] px-2.5 py-2 font-medium"
              >
                <option value={1}>Yes</option>
                <option value={2}>No</option>
                <option value={3}>Not Sure</option>
              </select>
            </label>

            <label className="block">
              <span className="font-semibold text-[#374151]">Sterilized</span>
              <select
                value={pet.sterilized}
                onChange={(e) =>
                  onChangePet({ ...pet, sterilized: Number(e.target.value) as 1 | 2 | 3 })
                }
                className="mt-1 w-full rounded-lg border border-[#D6CFC2] bg-[#FFFBF4] px-2.5 py-2 font-medium"
              >
                <option value={1}>Yes</option>
                <option value={2}>No</option>
                <option value={3}>Not Sure</option>
              </select>
            </label>

            <label className="block">
              <span className="font-semibold text-[#374151]">Photo Count</span>
              <input
                type="number"
                min={0}
                max={20}
                value={pet.photoAmt}
                onChange={(e) =>
                  onChangePet({ ...pet, photoAmt: Math.max(0, Number(e.target.value) || 0) })
                }
                className="mt-1 w-full rounded-lg border border-[#D6CFC2] bg-[#FFFBF4] px-2.5 py-2 font-medium"
              />
            </label>
          </div>

          <label className="mt-3 block text-xs">
            <span className="font-semibold text-[#374151]">
              Rescuer Description (EN / Bahasa Melayu / Chinese supported)
            </span>
            <textarea
              rows={3}
              value={pet.description}
              onChange={(e) => onChangePet({ ...pet, description: e.target.value })}
              className="mt-1 w-full rounded-xl border border-[#D6CFC2] bg-[#FFFBF4] p-2.5 text-sm"
            />
          </label>

          {/* Live EN/BM Text Ridge Telemetry & Factual Copy Coach */}
          <div className="mt-2.5 rounded-xl border border-[#E6DFD2] bg-[#FFFBF4] p-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-bold text-[#0F2F28]">
                {lang === "bm"
                  ? "Telemetri Teks EN/BM (Model Ridge 320-Istilah)"
                  : "Live EN/BM Story Telemetry (320-Term Text Ridge)"}
              </span>
              <span className="font-mono text-[11px] font-bold text-[#0D9488] tabular-nums">
                text_ridge_logit = {textAnalysis.logit.toFixed(2)}
              </span>
            </div>
            <div className="mt-2 flex flex-wrap gap-1.5">
              {textAnalysis.matchedTerms.length === 0 ? (
                <span className="text-[11px] text-[#6B7280]">
                  Add home-readiness, vaccination, or adoption contact specifics to score phrase signals live.
                </span>
              ) : (
                textAnalysis.matchedTerms.slice(0, 8).map((tm) => {
                  const helps = tm.weight < 0;
                  return (
                    <span
                      key={tm.term}
                      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 font-mono text-[10px] font-bold border ${
                        helps
                          ? "border-emerald-200 bg-emerald-50 text-emerald-900"
                          : "border-amber-200 bg-amber-50 text-amber-900"
                      }`}
                    >
                      <span>&ldquo;{tm.term}&rdquo;</span>
                      <span>{tm.weight >= 0 ? `+${tm.weight.toFixed(2)}` : tm.weight.toFixed(2)}</span>
                    </span>
                  );
                })
              )}
            </div>
            <div className="mt-2.5 flex flex-wrap gap-1.5">
              <button
                type="button"
                onClick={() => {
                  const add = "Indoor calm & litter/toilet trained. Pick up friendly at foster home.";
                  if (!pet.description.toLowerCase().includes("litter")) {
                    onChangePet({ ...pet, description: `${pet.description.trim()} ${add}`.trim() });
                  }
                }}
                className="rounded-lg border border-[#D6CFC2] bg-white px-2.5 py-1 text-[11px] font-semibold text-[#0F2F28] hover:bg-[#F5EFE6]"
              >
                + Indoor / Pick-Up Ready
              </button>
              <button
                type="button"
                onClick={() => {
                  const addBm = "Jinak, manja & sesuai untuk keluarga. Hubungi untuk temujanji adopsi.";
                  if (!pet.description.toLowerCase().includes("jinak")) {
                    onChangePet({ ...pet, description: `${pet.description.trim()} ${addBm}`.trim() });
                  }
                }}
                className="rounded-lg border border-[#D6CFC2] bg-white px-2.5 py-1 text-[11px] font-semibold text-[#0F2F28] hover:bg-[#F5EFE6]"
              >
                + Append Bahasa Melayu
              </button>
              <button
                type="button"
                onClick={() => {
                  const addCta = "Adopt pls with open viewing hours (10am-6pm) — contact fosterer for meet & greet.";
                  if (!pet.description.toLowerCase().includes("adopt pls")) {
                    onChangePet({ ...pet, description: `${pet.description.trim()} ${addCta}`.trim() });
                  }
                }}
                className="rounded-lg border border-[#D6CFC2] bg-white px-2.5 py-1 text-[11px] font-semibold text-[#0F2F28] hover:bg-[#F5EFE6]"
              >
                + Viewing Hours CTA
              </button>
            </div>
          </div>

          {/* Instant 1-Click Actionable WhatsApp Poster & Bio */}
          <div className="mt-4 flex flex-wrap gap-2">
            <button
              type="button"
              onClick={handleGeneratePoster}
              disabled={makingPoster || isBlockedImage}
              className="inline-flex items-center gap-2 rounded-xl bg-[#0F2F28] px-4 py-2 text-xs font-bold text-[#FDE68A] hover:bg-[#17463B] disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Sparkles className="h-4 w-4" />
              {isBlockedImage
                ? "Poster Locked (Upload Pet Photo)"
                : makingPoster
                  ? "Rendering Poster..."
                  : lang === "bm"
                    ? "Jana Poster WhatsApp / IG (PNG)"
                    : "Generate WhatsApp Rescue Poster (PNG)"}
            </button>
            <button
              type="button"
              onClick={handleCopyWhatsAppText}
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#0F2F28] bg-white px-3 py-2 text-xs font-bold text-[#0F2F28]"
            >
              {copiedWa ? <Check className="h-3.5 w-3.5 text-emerald-700" /> : <Copy className="h-3.5 w-3.5" />}
              {copiedWa ? "Copied WA Listing!" : "Copy WA / PetFinder Text"}
            </button>
          </div>

          {posterUrl && (
            <div className="mt-4 flex flex-col gap-3 rounded-xl border border-[#E6DFD2] bg-[#FFFBF4] p-3 sm:flex-row sm:items-center">
              <img
                src={posterUrl}
                alt="Generated rescue poster"
                className="h-36 w-28 rounded-lg border border-stone-300 object-cover"
              />
              <div className="flex-1">
                <div className="font-bold text-sm text-[#0F2F28]">
                  WhatsApp / IG Story Rescue Card Ready (1080×1350)
                </div>
                <p className="mt-1 text-xs text-[#6B7280]">
                  Rendered entirely via HTML5 Canvas ($0 server image processing).
                </p>
                <a
                  href={posterUrl}
                  download={`furgood-poster-${(pet.name || "pet").toLowerCase()}.png`}
                  className="mt-2 inline-flex items-center gap-1.5 rounded-lg bg-[#0D9488] px-3 py-1.5 text-xs font-bold text-white"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download Rescue Flyer PNG
                </a>
              </div>
            </div>
          )}
        </div>

        {/* Right: Calibrated Risk + Weibull Survival + Counterfactual Levers */}
        <div className="space-y-4 lg:col-span-6">
          <div className="fg-card p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <HeartPulse className="h-5 w-5 text-[#0D9488]" />
                <h3 className="font-display text-lg font-bold text-[#0F2F28]">
                  {lang === "bm"
                    ? "Ramalan Risiko Tunggu >100 Hari (Multimodal)"
                    : "Calibrated >100-Day Wait Risk & Care Diagnosis"}
                </h3>
              </div>
              <span
                className={`rounded-full px-3 py-1 text-xs font-extrabold ${
                  risk.riskTier === "CRITICAL"
                    ? "bg-rose-100 text-rose-900"
                    : risk.riskTier === "HIGH"
                      ? "bg-amber-100 text-amber-900"
                      : risk.riskTier === "MODERATE"
                        ? "bg-yellow-100 text-yellow-900"
                        : "bg-emerald-100 text-emerald-900"
                }`}
              >
                {risk.riskTier} PRIORITY · {Math.round(risk.pLongStayCalibrated * 100)}%
              </span>
            </div>

            <div className="fg-hero-dark mt-4 grid grid-cols-3 gap-3 p-3.5 text-white">
              <div className="fg-dark-tile rounded-xl p-3">
                <div className="text-[11px] font-semibold text-teal-200">Calibrated P(&gt;100d)</div>
                <div className="mt-0.5 font-mono text-2xl font-extrabold text-[#FDE68A] tabular-nums">
                  {(risk.pLongStayCalibrated * 100).toFixed(1)}%
                </div>
              </div>
              <div className="fg-dark-tile rounded-xl p-3">
                <div className="text-[11px] font-semibold text-teal-200">Est. Wait (Weibull)</div>
                <div className="mt-0.5 font-mono text-2xl font-extrabold text-white tabular-nums">
                  {risk.expectedDaysUncapped}d
                </div>
              </div>
              <div className="fg-dark-tile rounded-xl p-3">
                <div className="text-[11px] font-semibold text-teal-200">Care + Vet Need</div>
                <div className="mt-0.5 font-mono text-2xl font-extrabold text-emerald-300 tabular-nums">
                  RM {risk.estimatedCareCostRm}
                </div>
                <div className="text-[10px] text-amber-200/90">Vet gap ~RM {risk.vetDeficitRm}</div>
              </div>
            </div>

            {/* 5-Bucket Survival Probability Bars */}
            <div className="mt-4">
              <div className="flex items-center justify-between text-xs font-semibold text-[#4B5563]">
                <span>
                  {edgeBundle?.ordinalStages?.length
                    ? "5-Class Ordinal Survival Forecast (Trained Multi-Cutoff LightGBM)"
                    : "Ordinal Adoption Speed Forecast (Weibull Trajectory)"}
                </span>
                <span className="font-mono text-[10px] text-[#0D9488]">Sum = 100%</span>
              </div>
              <div className="mt-2 grid grid-cols-5 gap-1.5 text-center">
                {risk.classProbs5.map((prob, idx) => {
                  const pctVal = Math.round(prob * 100);
                  const isTail = idx === 4;
                  return (
                    <div
                      key={HEALTH_BUCKETS[idx]}
                      className={`rounded-lg border p-2 ${
                        isTail ? "border-amber-200 bg-amber-50/70" : "border-[#EFEAE0] bg-[#FFFBF4]"
                      }`}
                    >
                      <div className="text-[10px] text-[#6B7280]">{HEALTH_BUCKETS[idx]}</div>
                      <div className="mt-1.5 flex h-10 items-end justify-center">
                        <div
                          className={`w-4 rounded-t-sm transition-all ${isTail ? "bg-amber-500" : "bg-[#0D9488]"}`}
                          style={{ height: `${Math.max(12, Math.min(100, pctVal * 2.2))}%` }}
                        />
                      </div>
                      <div className="mt-1 font-mono text-xs font-bold tabular-nums text-[#0F2F28]">
                        {pctVal}%
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Live Pure-JS Multimodal Driver Attribution (Waterfall) */}
            <div className="mt-4 rounded-xl border border-[#E6DFD2] bg-[#FFFBF4] p-3.5">
              <div className="flex items-center justify-between">
                <h4 className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-[#0F2F28]">
                  <BarChart3 className="h-3.5 w-3.5 text-[#0D9488]" />
                  {lang === "bm"
                    ? "Penjelasan Ciri Model Sebenar (Log-Odds)"
                    : "Live Model Explainability (Exact Tree Margin Drivers)"}
                </h4>
                <span className="font-mono text-[10px] text-[#6B7280]">&lt;0.8ms local JS</span>
              </div>
              <div className="mt-2.5 space-y-2">
                {risk.featureDrivers.map((d) => {
                  const mag = Math.min(100, Math.abs(d.deltaLogOdds) * 95);
                  const increases = d.direction === "increases_wait";
                  return (
                    <div key={d.id} className="text-xs">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold text-[#0F2F28]">
                          {lang === "bm" ? d.labelBm : d.label}
                        </span>
                        <span
                          className={`font-mono text-[11px] font-bold tabular-nums ${
                            increases ? "text-rose-700" : "text-emerald-700"
                          }`}
                        >
                          {d.deltaLogOdds >= 0 ? `+${d.deltaLogOdds.toFixed(2)}` : d.deltaLogOdds.toFixed(2)} log-odds{" "}
                          {increases ? "(↑ wait)" : "(↓ wait)"}
                        </span>
                      </div>
                      <div className="mt-1 flex items-center gap-2">
                        <div className="h-2 flex-1 overflow-hidden rounded-full bg-stone-200">
                          <div
                            className={`h-full rounded-full transition-all duration-300 ${
                              increases ? "bg-rose-500" : "bg-emerald-600"
                            }`}
                            style={{ width: `${Math.max(5, mag)}%` }}
                          />
                        </div>
                        <span className="hidden w-44 truncate text-[10px] text-[#6B7280] sm:inline">
                          {d.summary}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Age-Stratified Confounding Note */}
            <div className="mt-3 flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50/70 p-3 text-xs text-amber-950">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
              <span>{risk.confoundingNote}</span>
            </div>

            {/* Counterfactual Rescue Action Levers */}
            <div className="mt-4">
              <div className="flex items-center justify-between">
                <h4 className="text-xs font-bold uppercase tracking-wider text-[#0D9488]">
                  Ranked Counterfactual Interventions (Live Model Rescoring)
                </h4>
                <button
                  type="button"
                  onClick={() => {
                    const suggestedRm = Math.max(25, Math.min(250, risk.vetDeficitRm || 35));
                    onOpenCheckout(
                      {
                        type: "rescue_triage",
                        title: "Sponsor Shelter Medical & Kibble Care",
                        titleBm: "Taja Dana Perubatan & Makanan Perlindungan",
                        petName: pet.name || "Rescued Pet",
                        defaultStateName: stateName,
                        defaultRm: suggestedRm,
                      },
                      (entry) => {
                        setPledgedMsg(
                          `Confirmed ${entry.paymentRail} RM ${entry.grossRm.toFixed(2)} (net RM ${entry.netShelterRm.toFixed(2)} -> ${entry.stateName})!`
                        );
                      }
                    );
                  }}
                  className="rounded-lg bg-[#0D9488] px-2.5 py-1 text-[11px] font-bold text-white"
                >
                  Fund Care Need
                </button>
              </div>
              {pledgedMsg && (
                <div className="mt-2 rounded bg-emerald-50 px-2.5 py-1 text-xs font-semibold text-emerald-800">
                  {pledgedMsg}
                </div>
              )}

              <div className="mt-2 space-y-2">
                {risk.counterfactuals.length === 0 ? (
                  <div className="rounded-lg bg-emerald-50 p-3 text-xs font-semibold text-emerald-800">
                    All high-leverage photo, bio, and health clarity checks look great!
                  </div>
                ) : (
                  risk.counterfactuals.map((cf) => (
                    <div
                      key={cf.id}
                      className="flex items-center justify-between gap-3 rounded-xl border border-[#E6DFD2] bg-[#FFFBF4] p-3"
                    >
                      <div className="min-w-0 flex-1">
                        <div className="font-bold text-xs text-[#0F2F28]">
                          {lang === "bm" ? cf.titleBm : cf.title}
                        </div>
                        <div className="mt-0.5 text-[11px] text-[#4B5563]">
                          {lang === "bm" ? cf.actionDetailBm : cf.actionDetail}
                        </div>
                      </div>
                      <div className="shrink-0 text-right">
                        <div className="font-mono text-xs font-extrabold text-emerald-700">
                          {cf.deltaRiskPct}% wait risk (~{cf.estimatedDaysSaved}d saved)
                        </div>
                        <button
                          type="button"
                          disabled={cf.id === "studio_glow" && activePreset !== "original"}
                          onClick={() => applyCounterfactual(cf.id)}
                          className="mt-1 rounded-md bg-[#0F2F28] px-2.5 py-1 text-[11px] font-bold text-[#FDE68A] disabled:opacity-50"
                        >
                          {cf.id === "studio_glow" && activePreset !== "original"
                            ? "Glow Active ✓"
                            : cf.costRm === 0
                              ? "Apply Free Fix"
                              : `Simulate (~RM ${cf.costRm})`}
                        </button>
                      </div>
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Row 2: State-Equity Knapsack Allocator + Live PetFinder.my /widget.js Simulator */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="fg-card p-5 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="flex items-center gap-2 font-display text-lg font-bold text-[#0F2F28]">
                <Wallet className="h-5 w-5 text-[#0D9488]" />
                State-Equity Sponsor Knapsack Allocator
              </h3>
              <p className="text-xs text-[#6B7280]">
                Maximizes shelter wait-days saved per donated Ringgit without abandoning regional states (Melaka 58.4%, N. Sembilan 42.7%).
              </p>
            </div>
            <div className="rounded-xl bg-emerald-50 px-3 py-1.5 text-right border border-emerald-200">
              <div className="font-mono text-sm font-extrabold text-emerald-900">
                {knapsack.totalWaitDaysSaved.toLocaleString()} wait-days saved
              </div>
              <div className="text-[11px] font-semibold text-emerald-700">
                +{knapsack.gainPct}% vs Naive Uniform Split
              </div>
            </div>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
            <label className="block rounded-xl bg-[#FFFBF4] p-3 border border-[#E6DFD2]">
              <div className="flex justify-between text-xs font-bold">
                <span>Monthly Sponsor Pool</span>
                <span className="font-mono">RM {sponsorBudgetRm.toLocaleString()}</span>
              </div>
              <input
                type="range"
                min={1000}
                max={25000}
                step={500}
                value={sponsorBudgetRm}
                onChange={(e) => setSponsorBudgetRm(Number(e.target.value))}
                className="fg-slider mt-2 w-full"
              />
            </label>

            <label className="block rounded-xl bg-[#FFFBF4] p-3 border border-[#E6DFD2]">
              <div className="flex justify-between text-xs font-bold">
                <span>Regional Equity Priority</span>
                <span className="font-mono">{Math.round(equityWeight * 100)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={equityWeight}
                onChange={(e) => setEquityWeight(Number(e.target.value))}
                className="fg-slider mt-2 w-full"
              />
            </label>
          </div>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#E6DFD2] text-[#6B7280]">
                <tr>
                  <th className="py-2">State</th>
                  <th className="py-2">Long-Stay Risk</th>
                  <th className="py-2">Allocated Pool</th>
                  <th className="py-2">Pets Funded</th>
                  <th className="py-2 text-right">Est. Days Saved</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F3EFE6]">
                {knapsack.items.map((row) => (
                  <tr key={row.stateId}>
                    <td className="py-2 font-semibold text-[#0F2F28]">
                      <span className="inline-flex items-center gap-1">
                        <MapPin className="h-3 w-3 text-[#0D9488]" />
                        {row.stateName}
                      </span>
                    </td>
                    <td className="py-2 font-mono">{row.baseRisk}%</td>
                    <td className="py-2 font-mono font-bold">RM {row.allocatedRm.toLocaleString()}</td>
                    <td className="py-2 font-mono">{row.petsAssisted}</td>
                    <td className="py-2 text-right font-mono font-bold text-emerald-700">
                      {row.expectedWaitDaysSaved.toFixed(0)}d
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Live PetFinder.my Shadow-DOM /widget.js Preview */}
        <div className="fg-card p-5 lg:col-span-5">
          <div className="flex items-center gap-2">
            <Code2 className="h-5 w-5 text-[#0D9488]" />
            <h3 className="font-display text-lg font-bold text-[#0F2F28]">
              Live PetFinder.my Drop-In <code>/widget.js</code>
            </h3>
          </div>
          <p className="mt-1 text-xs text-[#6B7280]">
            Self-contained &lt;10 KB Shadow-DOM script. Runs our 7-feature logistic pill offline with zero external API round-trips and never breaks host PetFinder.my CSS.
          </p>

          <div className="mt-4 rounded-xl border border-dashed border-[#0D9488]/50 bg-[#F8F5EE] p-3">
            <div className="mb-2 text-[10px] font-bold uppercase tracking-wider text-[#6B7280]">
              Simulated PetFinder.my Listing Host Page
            </div>
            <div ref={widgetHostRef} />
          </div>

          <pre className="mt-4 overflow-x-auto rounded-xl bg-[#0F2F28] p-3 font-mono text-[11px] text-[#A7F3D0]">
            {embedSnippet}
          </pre>

          <Link
            href="/sandbox"
            className="mt-3 flex w-full items-center justify-center gap-2 rounded-xl border border-[#0D9488] bg-teal-50 px-4 py-2.5 text-xs font-bold text-teal-950 transition hover:bg-teal-100"
          >
            <span>Open Full 6-Card PetFinder.my Directory Sandbox</span>
            <ExternalLink className="h-3.5 w-3.5" />
          </Link>
        </div>
      </div>
    </div>
  );
}
