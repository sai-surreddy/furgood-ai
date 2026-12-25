"use client";

import React, { useMemo, useState } from "react";
import {
  Award,
  CheckCircle2,
  Copy,
  Flame,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  XCircle,
} from "lucide-react";
import type { BotGuardVerdict, LanguageMode, LedgerEntry, LedgerSummary } from "@/lib/types";

interface DuelRound {
  id: string;
  tag: string;
  question: string;
  questionBm: string;
  options: { id: string; text: string; textBm: string; correct: boolean }[];
  explanation: string;
  explanationBm: string;
}

const DUEL_ROUNDS: DuelRound[] = [
  {
    id: "photo-depth",
    tag: "Photo Leverage",
    question:
      "In 14,993 Malaysian PetFinder listings, how much higher is the >100-day shelter wait rate when a pet has 0 photos vs >5 photos?",
    questionBm:
      "Dalam 14,993 senarai PetFinder Malaysia, apakah perbezaan kadar menunggu >100 hari antara 0 foto vs >5 foto?",
    options: [
      {
        id: "a",
        text: "Zero photos suffers 62.5% long-stay wait vs 18.5% with 5+ photos (>3x risk!).",
        textBm: "0 foto mencatat 62.5% risiko tunggu lama berbanding 18.5% untuk 5+ foto (>3x!).",
        correct: true,
      },
      {
        id: "b",
        text: "Photo count makes under 3% difference once breed is listed.",
        textBm: "Bilangan foto hanya memberi kesan kurang 3%.",
        correct: false,
      },
    ],
    explanation:
      "Adding 4–5 clear photos is the #1 zero-cost action any solo rescuer can take today to pull a stray out of long-stay backlog.",
    explanationBm:
      "Menambah 4–5 gambar jelas ialah langkah percuma paling berkesan untuk mengurangkan tempoh menunggu.",
  },
  {
    id: "simpson-paradox",
    tag: "Confounding Myth-Buster",
    question:
      "Raw data shows 'Sterilized = Yes' pets stay >100d more often (41.6%) than unsterilized pets (21.4%). Why must an AI advisor NEVER tell shelters to skip sterilization?",
    questionBm:
      "Data mentah menunjukkan haiwan mandul lebih kerap menunggu >100 hari (41.6% vs 21.4%). Mengapa AI TIDAK boleh menasihatkan agar mengelak pemandulan?",
    options: [
      {
        id: "a",
        text: "Because 53% of listings are babies <=3 months (18.5% wait rate) too young for surgery — stratifying by age removes the illusion!",
        textBm: "Kerana 53% penyenaraian ialah bayi <=3 bulan yang belum cukup umur — menyemak ikut umur membuktikan kesan sebenar!",
        correct: true,
      },
      {
        id: "b",
        text: "Because Malaysian adopters secretly prefer unsterilized senior dogs.",
        textBm: "Kerana pengadopsi Malaysia lebih suka anjing tua belum dimandulkan.",
        correct: false,
      },
    ],
    explanation:
      "Simpson's Paradox! Adults are both older (harder to adopt) and sterilized, while young puppies/kittens are fast-adopted before surgery.",
    explanationBm:
      "Ini ialah Paradoks Simpson! Haiwan dewasa lebih tua dan telah dimandulkan, manakala anak kucing/anjing cepat diadopsi sebelum pembedahan.",
  },
  {
    id: "regional-equity",
    tag: "Malaysian Shelter Equity",
    question:
      "Why does FurGood's Knapsack Allocator weight regional states outside Klang Valley higher than Selangor alone?",
    questionBm:
      "Mengapakah Peruntukan Ekuiti FurGood memberi keutamaan tambahan kepada negeri di luar Lembah Klang?",
    options: [
      {
        id: "a",
        text: "Melaka (58.4%) & N. Sembilan (42.7%) face ~2x longer wait rates than Selangor (24.7%).",
        textBm: "Melaka (58.4%) & Negeri Sembilan (42.7%) mencatat risiko menunggu ~2x ganda lebih tinggi berbanding Selangor (24.7%).",
        correct: true,
      },
      {
        id: "b",
        text: "Because Selangor has zero stray rescues listed on PetFinder.my.",
        textBm: "Kerana tiada haiwan penyelamat di Selangor.",
        correct: false,
      },
    ],
    explanation:
      "Adopter density concentrates in KL/Selangor, starving regional rescuers unless matching funds explicitly weight backlog risk.",
    explanationBm:
      "Pengadopsi tertumpu di KL/Selangor, jadi negeri seperti Melaka & N. Sembilan memerlukan penimbangan ekuiti sumbangan.",
  },
  {
    id: "solo-rescuers",
    tag: "Community Reality",
    question:
      "What share of PetFinder rescuers only ever list 5 or fewer pets (meaning enterprise shelter CRMs fail them)?",
    questionBm:
      "Berapakah peratus penyelamat PetFinder yang hanya menyenaraikan <=5 haiwan?",
    options: [
      {
        id: "a",
        text: "92.9% of rescuers (and 67.6% list just 1 stray!), accounting for 50.8% of all animals.",
        textBm: "92.9% penyelamat (67.6% hanya menyenaraikan 1 ekor!), merangkumi 50.8% kesemua haiwan.",
        correct: true,
      },
      {
        id: "b",
        text: "Under 15%; almost all listings come from 3 mega shelters.",
        textBm: "Kurang 15%; hampir semua daripada 3 pusat perlindungan besar.",
        correct: false,
      },
    ],
    explanation:
      "Designing for ordinary citizens rescuing 1 street pet on WhatsApp—not just SaaS shelter dashboards—wins real-world Malaysian adoption impact.",
    explanationBm:
      "Rekaan pantas untuk orang awam yang menyelamatkan 1 haiwan di jalanan memberi impak paling luas.",
  },
  {
    id: "cost-architecture",
    tag: "Budget Engineering",
    question:
      "How does FurGood process unlimited shelter photos & triage without burning scarce sponsor Ringgit on server bills?",
    questionBm:
      "Bagaimanakah FurGood memproses foto tanpa had dengan kos pelayan RM 0 untuk sumbangan penaja?",
    options: [
      {
        id: "a",
        text: "Distilled client-side ONNX WebAssembly + pure-JS Gradient Boosted Trees run on the user's device ($0/mo AI bill).",
        textBm: "ONNX WebAssembly dalam pelayar + model LightGBM JS tulen berjalan terus di peranti pengguna (kos $0/bln).",
        correct: true,
      },
      {
        id: "b",
        text: "Queueing every pet photo through a metered cloud VLM API ($0.01/image).",
        textBm: "Menghantar semua foto ke API VLM awan berbayar setiap kali.",
        correct: false,
      },
    ],
    explanation:
      "At $0.008/call + hosting, metered VLM APIs burn ~716+ donors' gifts just on compute! Edge WASM preserves 99%+ margin for animals.",
    explanationBm:
      "Inferens di tepi (client-side WASM) menjimatkan hampir 100% kos berbanding API berbayar supaya dana terus sampai kepada haiwan.",
  },
];

interface RescueDuelTabProps {
  lang: LanguageMode;
  botVerdict: BotGuardVerdict;
  ledgerEntries: LedgerEntry[];
  ledgerSummary: LedgerSummary | null;
  onRecordInteraction: () => void;
  onClaimMatch: (score: number, total: number) => Promise<boolean>;
}

export default function RescueDuelTab({
  lang,
  botVerdict,
  ledgerEntries,
  ledgerSummary,
  onRecordInteraction,
  onClaimMatch,
}: RescueDuelTabProps) {
  const [step, setStep] = useState(0);
  const [answers, setAnswers] = useState<Record<string, { picked: string; ok: boolean }>>({});
  const [claimed, setClaimed] = useState(false);
  const [claiming, setClaiming] = useState(false);
  const [copiedGrid, setCopiedGrid] = useState(false);
  const [streakDays, setStreakDays] = useState(4);

  const current = DUEL_ROUNDS[step];
  const answeredCount = Object.keys(answers).length;
  const correctCount = useMemo(
    () => Object.values(answers).filter((a) => a.ok).length,
    [answers]
  );
  const allDone = answeredCount === DUEL_ROUNDS.length;

  const emojiGrid = DUEL_ROUNDS.map((r) => {
    const a = answers[r.id];
    if (!a) return "⬜";
    return a.ok ? "🟩" : "🟨";
  }).join("");

  const handlePick = (round: DuelRound, optId: string, correct: boolean) => {
    if (answers[round.id]) return;
    onRecordInteraction();
    setAnswers((prev) => ({
      ...prev,
      [round.id]: { picked: optId, ok: correct },
    }));
  };

  const handleClaimSponsorMatch = async () => {
    if (claiming || claimed) return;
    setClaiming(true);
    const ok = await onClaimMatch(correctCount, DUEL_ROUNDS.length);
    if (ok) {
      setClaimed(true);
      setStreakDays((d) => d + 1);
    }
    setClaiming(false);
  };

  const handleCopyShare = async () => {
    const text = `FurGood Daily Rescue Duel · PetFinder.my 🐾\nScore: ${correctCount}/${DUEL_ROUNDS.length} | Streak: ${streakDays}d 🔥\n${emojiGrid}\nPlay free & unlock RM 2 shelter kibble match (bot-verified)!`;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedGrid(true);
      setTimeout(() => setCopiedGrid(false), 2500);
    } catch {
      // ignore clipboard fallback
    }
  };

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Left: 5-Round Interactive Daily Duel */}
      <div className="fg-card p-6 lg:col-span-7">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#EFEAE0] pb-4">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-amber-100 px-3 py-1 text-xs font-bold text-amber-900">
              <Flame className="h-3.5 w-3.5 text-orange-600" />
              <span>
                Daily Streak: {streakDays} {lang === "bm" ? "Hari" : "Days"}
              </span>
            </div>
            <h2 className="mt-2 font-display text-2xl font-bold text-[#0F2F28]">
              {lang === "bm" ? "Cabaran Harian Rescue Duel" : "Daily Rescue Duel (5 Rounds)"}
            </h2>
          </div>

          <div className="flex items-center gap-1.5">
            {DUEL_ROUNDS.map((r, idx) => {
              const a = answers[r.id];
              return (
                <button
                  key={r.id}
                  type="button"
                  onClick={() => setStep(idx)}
                  className={`flex h-9 w-9 items-center justify-center rounded-lg border text-xs font-bold transition ${
                    step === idx
                      ? "border-[#0F2F28] ring-2 ring-[#0F2F28]"
                      : "border-[#E6DFD2]"
                  } ${
                    a
                      ? a.ok
                        ? "bg-emerald-600 text-white"
                        : "bg-amber-400 text-[#0F2F28]"
                      : "bg-[#FFFBF4] text-[#0F2F28]"
                  }`}
                >
                  {idx + 1}
                </button>
              );
            })}
          </div>
        </div>

        {/* Active Round Card */}
        <div className="mt-5">
          <div className="text-xs font-bold uppercase tracking-wider text-[#0D9488]">
            Round {step + 1} / {DUEL_ROUNDS.length} · {current.tag}
          </div>
          <h3 className="mt-1.5 text-lg font-bold text-[#0F2F28]">
            {lang === "bm" ? current.questionBm : current.question}
          </h3>

          <div className="mt-4 space-y-3">
            {current.options.map((opt) => {
              const ans = answers[current.id];
              const isPicked = ans?.picked === opt.id;
              let styleClass = "border-[#E6DFD2] bg-white hover:border-[#0D9488]";
              if (ans) {
                if (opt.correct) {
                  styleClass = "border-emerald-500 bg-emerald-50 text-emerald-950";
                } else if (isPicked) {
                  styleClass = "border-rose-400 bg-rose-50 text-rose-950";
                } else {
                  styleClass = "border-[#E6DFD2] bg-stone-50 opacity-70";
                }
              }

              return (
                <button
                  key={opt.id}
                  type="button"
                  disabled={Boolean(ans)}
                  onClick={() => handlePick(current, opt.id, opt.correct)}
                  className={`flex w-full items-start gap-3 rounded-xl border p-4 text-left text-sm font-medium transition ${styleClass}`}
                >
                  <span className="mt-0.5 font-mono text-xs font-bold uppercase text-[#6B7280]">
                    {opt.id}.
                  </span>
                  <span className="flex-1">{lang === "bm" ? opt.textBm : opt.text}</span>
                  {ans && opt.correct && (
                    <CheckCircle2 className="h-5 w-5 shrink-0 text-emerald-600" />
                  )}
                  {ans && !opt.correct && isPicked && (
                    <XCircle className="h-5 w-5 shrink-0 text-rose-600" />
                  )}
                </button>
              );
            })}
          </div>

          {answers[current.id] && (
            <div className="mt-4 rounded-xl border border-teal-200 bg-teal-50/70 p-4 text-sm text-[#0F2F28]">
              <div className="font-bold text-teal-900">Why this matters for Malaysian Pets</div>
              <p className="mt-1 text-xs leading-relaxed">
                {lang === "bm" ? current.explanationBm : current.explanation}
              </p>
            </div>
          )}

          <div className="mt-5 flex items-center justify-between">
            <button
              type="button"
              disabled={step === 0}
              onClick={() => setStep((s) => Math.max(0, s - 1))}
              className="rounded-lg border border-[#D6CFC2] px-3 py-1.5 text-xs font-bold disabled:opacity-40"
            >
              ← Prev
            </button>
            <button
              type="button"
              disabled={step === DUEL_ROUNDS.length - 1}
              onClick={() => setStep((s) => Math.min(DUEL_ROUNDS.length - 1, s + 1))}
              className="rounded-lg bg-[#0F2F28] px-4 py-1.5 text-xs font-bold text-[#FDE68A] disabled:opacity-40"
            >
              Next Question →
            </button>
          </div>
        </div>

        {/* Completion + Sponsor Match Unlock + Viral Emoji Grid */}
        {allDone && (
          <div className="mt-6 rounded-2xl border border-amber-300 bg-gradient-to-r from-amber-50 to-teal-50 p-5">
            <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <div className="flex items-center gap-2 text-lg font-extrabold text-[#0F2F28]">
                  <Award className="h-5 w-5 text-amber-600" />
                  <span>
                    Duel Complete: {correctCount}/{DUEL_ROUNDS.length} ·{" "}
                    <span className="font-mono">{emojiGrid}</span>
                  </span>
                </div>
                <p className="mt-1 text-xs text-[#374151]">
                  Layer-4 BotGuard evaluates your real session telemetry before releasing Sponsor Pool funds.
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={handleCopyShare}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-[#0F2F28] bg-white px-3 py-2 text-xs font-bold text-[#0F2F28]"
                >
                  <Copy className="h-3.5 w-3.5" />
                  {copiedGrid ? "Copied WhatsApp Grid!" : "Share Grid"}
                </button>
                <button
                  type="button"
                  disabled={claimed || claiming || botVerdict.isFlaggedBot}
                  onClick={handleClaimSponsorMatch}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-[#0D9488] px-4 py-2 text-xs font-bold text-white transition hover:bg-[#0F766E] disabled:opacity-50"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  {claimed
                    ? "RM 2.00 Match Unlocked!"
                    : claiming
                      ? "Verifying Telemetry..."
                      : "Claim RM 2 Sponsor Match"}
                </button>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Right: BotGuard Protection Status + Transparent Sponsor Pool Ledger */}
      <div className="space-y-4 lg:col-span-5">
        <div
          className={`fg-card p-5 border ${
            botVerdict.isFlaggedBot ? "border-rose-300 bg-rose-50/50" : "border-emerald-200"
          }`}
        >
          <div className="flex items-center justify-between">
            <h3 className="flex items-center gap-2 font-semibold text-[#0F2F28]">
              {botVerdict.isFlaggedBot ? (
                <ShieldAlert className="h-4 w-4 text-rose-600" />
              ) : (
                <ShieldCheck className="h-4 w-4 text-emerald-600" />
              )}
              Live Sponsor-Pool BotGuard Telemetry
            </h3>
            <span className="font-mono text-sm font-bold text-[#0F2F28]">
              Trust {botVerdict.trustScore}/100
            </span>
          </div>
          <p className="mt-1.5 text-xs text-[#4B5563]">
            Evaluates pointer curvature entropy, inter-click cadence CV, dwell log-seconds & multi-account device burst signals locally before corporate matching.
          </p>
          <div className="mt-3 grid grid-cols-3 gap-2 text-center font-mono text-xs">
            <div className="rounded-lg bg-[#FFFBF4] p-2 border border-[#E6DFD2]">
              <div className="text-[10px] text-[#6B7280]">Pointer H</div>
              <div className="font-bold">{(botVerdict.features.pointer_entropy ?? 0).toFixed(2)}</div>
            </div>
            <div className="rounded-lg bg-[#FFFBF4] p-2 border border-[#E6DFD2]">
              <div className="text-[10px] text-[#6B7280]">Click CV</div>
              <div className="font-bold">{(botVerdict.features.inter_click_cv ?? 0).toFixed(2)}</div>
            </div>
            <div className="rounded-lg bg-[#FFFBF4] p-2 border border-[#E6DFD2]">
              <div className="text-[10px] text-[#6B7280]">Bot Prob</div>
              <div className="font-bold">{(botVerdict.botProbability * 100).toFixed(1)}%</div>
            </div>
          </div>
        </div>

        {/* Live Community Ledger */}
        <div className="fg-card p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="font-semibold text-[#0F2F28]">
              Transparent Community &amp; Sponsor Ledger
            </h3>
            {ledgerSummary && (
              <span className="rounded-full border border-emerald-200 bg-emerald-50 px-2 py-0.5 font-mono text-[10px] font-bold text-emerald-900">
                {ledgerSummary.blobActive ? "Vercel Blob Durable" : "HMAC Sandbox"}
              </span>
            )}
          </div>
          <p className="mt-1 text-xs text-[#6B7280]">
            Real-time audit trail showing payment rail fees vs net RM reaching shelter medical pools.
          </p>
          {ledgerSummary && (
            <div className="fg-hero-dark mt-3 grid grid-cols-2 gap-2.5 p-3 text-xs text-white">
              <div className="fg-dark-tile rounded-xl px-3 py-2.5">
                <div className="text-[10px] text-teal-200">Net Pool ({ledgerSummary.count} gifts)</div>
                <div className="mt-0.5 font-mono text-base font-extrabold text-[#FDE68A] tabular-nums">
                  RM {ledgerSummary.totalNetRm.toFixed(2)}
                </div>
              </div>
              <div className="fg-dark-tile rounded-xl px-3 py-2.5">
                <div className="text-[10px] text-teal-200">Saved vs Card Fees</div>
                <div className="mt-0.5 font-mono text-base font-extrabold text-emerald-300 tabular-nums">
                  +RM {ledgerSummary.totalFeesSavedVsCardRm.toFixed(2)}
                </div>
              </div>
            </div>
          )}
          <div className="mt-3 max-h-80 space-y-2 overflow-y-auto pr-1">
            {ledgerEntries.slice(0, 8).map((entry) => (
              <div
                key={entry.id}
                className="flex items-center justify-between rounded-xl border border-[#EFEAE0] bg-[#FFFBF4] px-3 py-2 text-xs"
              >
                <div className="min-w-0 pr-2">
                  <div className="truncate font-bold text-[#0F2F28]">{entry.petName}</div>
                  <div className="text-[11px] text-[#6B7280]">
                    {entry.stateName} · {entry.type.replace("_", " ")} · {entry.paymentRail}
                  </div>
                </div>
                <div className="shrink-0 text-right font-mono">
                  <div className="font-bold text-emerald-700">+RM {entry.netShelterRm.toFixed(2)}</div>
                  <div className="text-[10px] text-[#6B7280]">fee RM {entry.railFeeRm.toFixed(2)}</div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
