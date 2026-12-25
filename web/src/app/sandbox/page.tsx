"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { ArrowLeft, CheckCircle2, Code2, ShieldCheck, Sparkles } from "lucide-react";
import { evaluateBotGuard } from "@/lib/botGuard";
import { SAMPLE_SCENARIOS } from "@/lib/sampleCatalogue";
import { liveTelemetry } from "@/lib/telemetryClient";

const STATE_NAMES: Record<number, string> = {
  41324: "Melaka",
  41326: "Selangor",
  41327: "Pulau Pinang",
  41330: "Perak",
  41332: "Negeri Sembilan",
  41335: "Sabah",
  41336: "Johor",
  41401: "Kuala Lumpur",
};

export default function PetFinderSandboxPage() {
  const [poolTotalRm, setPoolTotalRm] = useState(119.65);
  const [blobActive, setBlobActive] = useState(false);
  const [lastReceipt, setLastReceipt] = useState<string | null>(null);
  const [trustScore, setTrustScore] = useState(98);

  const refreshPool = useCallback(async () => {
    try {
      const r = await fetch("/api/ledger", { cache: "no-store" });
      if (!r.ok) return;
      const d = (await r.json()) as { summary: { totalNetRm: number; blobActive?: boolean } };
      setPoolTotalRm(d.summary.totalNetRm);
      if (typeof d.summary.blobActive === "boolean") setBlobActive(d.summary.blobActive);
    } catch {
      // ignore fetch issue
    }
  }, []);

  useEffect(() => {
    liveTelemetry.init();
    setTrustScore(evaluateBotGuard(liveTelemetry.snapshot()).trustScore);
    void refreshPool();

    const mountWidgets = () => {
      const w = window as unknown as {
        FurGoodWidget?: { mountAll: () => void };
      };
      w.FurGoodWidget?.mountAll();
    };

    const existing = document.querySelector<HTMLScriptElement>(
      'script[data-furgood-sandbox-widget="1"]'
    );
    if (!existing) {
      const sc = document.createElement("script");
      sc.src = "/widget.js";
      sc.async = true;
      sc.setAttribute("data-furgood-sandbox-widget", "1");
      sc.onload = mountWidgets;
      document.body.appendChild(sc);
    } else {
      mountWidgets();
    }

    const onWidgetPledge = async (ev: Event) => {
      const custom = ev as CustomEvent<{
        petName: string;
        stateName: string;
        amountRm: number;
      }>;
      if (!custom.detail) return;
      liveTelemetry.recordShare();
      const verdict = evaluateBotGuard(liveTelemetry.snapshot());
      setTrustScore(verdict.trustScore);
      try {
        const res = await fetch("/api/ledger", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            type: "pledge",
            petName: custom.detail.petName,
            stateName: custom.detail.stateName,
            grossRm: custom.detail.amountRm,
            paymentRail: "DuitNow QR",
            verifiedHuman: !verdict.isFlaggedBot,
            botScore: verdict.botProbability,
          }),
        });
        if (res.ok) {
          setLastReceipt(
            `Logged RM ${custom.detail.amountRm.toFixed(2)} DuitNow QR sandbox pledge for ${custom.detail.petName} (${custom.detail.stateName})`
          );
          await refreshPool();
        }
      } catch {
        // ignore
      }
    };

    document.addEventListener("furgood:pledge", onWidgetPledge);
    return () => document.removeEventListener("furgood:pledge", onWidgetPledge);
  }, [refreshPool]);

  return (
    <div className="min-h-screen pb-16">
      {/* Simulated Host Portal Navbar */}
      <header className="fg-header-glass sticky top-0 z-30">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <Link
              href="/"
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#D6CFC2] bg-white px-3 py-1.5 text-xs font-bold text-[#0F2F28] transition hover:bg-[#F5EFE6]"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              <span>Back to FurGood AI Studio</span>
            </Link>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-display text-lg font-extrabold text-[#0F2F28]">
                  Simulated PetFinder.my Host Directory
                </span>
                <span className="rounded-full bg-amber-100 px-2 py-0.5 font-mono text-[10px] font-bold text-amber-900">
                  LIVE /widget.js TESTBED
                </span>
              </div>
              <p className="text-[11px] text-[#4B5563]">
                Synthetic rescue portraits only (zero live PetFinder.my scraping). Every card mounts an isolated Shadow-DOM widget via &lt;script src=&quot;/widget.js&quot;&gt;.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {blobActive && (
              <span className="inline-flex items-center rounded-full border border-teal-200 bg-teal-50 px-2.5 py-1 font-mono text-[10px] font-bold text-teal-900">
                Blob Durable (sin1)
              </span>
            )}
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-1 font-mono text-[11px] font-bold text-emerald-900">
              <ShieldCheck className="h-3.5 w-3.5" />
              Trust {trustScore}%
            </span>
            <span className="rounded-full bg-[#0F2F28] px-3 py-1 font-mono text-[11px] font-bold text-[#FDE68A] tabular-nums">
              Sandbox Pool: RM {poolTotalRm.toFixed(2)}
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto mt-6 max-w-7xl px-4 sm:px-6">
        <div className="mb-5 flex flex-col justify-between gap-3 rounded-2xl border border-teal-200 bg-gradient-to-r from-teal-50/90 via-white to-amber-50/80 p-4 sm:flex-row sm:items-center">
          <div className="flex items-start gap-3">
            <Code2 className="mt-0.5 h-5 w-5 shrink-0 text-[#0D9488]" />
            <div className="text-xs text-[#374151]">
              <strong className="text-[#0F2F28]">Drop-In Integration Proof (&lt;10 KB, $0 Server Calls):</strong>{" "}
              Each synthetic PetFinder card embeds a single{" "}
              <code className="rounded bg-white px-1.5 py-0.5 font-mono text-[11px] text-[#0F2F28] border border-stone-200">
                div.furgood-widget
              </code>{" "}
              element. Click any <strong>Sponsor RM 15 Care</strong> button inside a Shadow DOM card to persist a live verified receipt via HMAC cookie + edge ledger.
            </div>
          </div>
          <span className="inline-flex shrink-0 items-center gap-1 rounded-full bg-white px-3 py-1 font-mono text-[11px] font-bold text-[#0F2F28] border border-[#E6DFD2]">
            <Sparkles className="h-3.5 w-3.5 text-amber-600" />6 Synthetic Cohorts
          </span>
        </div>

        {lastReceipt && (
          <div className="mb-5 flex items-center gap-2 rounded-xl border border-emerald-300 bg-emerald-50 px-4 py-2.5 text-xs font-bold text-emerald-950 shadow-xs">
            <CheckCircle2 className="h-4 w-4 text-emerald-700" />
            <span>{lastReceipt}</span>
          </div>
        )}

        <div className="grid grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-3">
          {SAMPLE_SCENARIOS.map((s) => {
            const p = s.defaultPet;
            const stName = STATE_NAMES[p.stateId] ?? "Malaysia";
            return (
              <article key={s.id} className="fg-card fg-card-hover overflow-hidden flex flex-col">
                <div className="relative h-52 w-full bg-stone-100">
                  <img
                    src={s.src}
                    alt={p.name}
                    className="h-full w-full object-cover"
                  />
                  <span className="absolute left-3 top-3 rounded-full bg-[#0F2F28]/85 px-2.5 py-1 font-mono text-[10px] font-bold text-[#FDE68A] backdrop-blur-xs">
                    {p.species === "dog" ? "DOG" : "CAT"} · {p.ageMonths}m · {stName}
                  </span>
                </div>

                <div className="flex flex-1 flex-col p-4">
                  <div className="flex items-baseline justify-between gap-2">
                    <h2 className="font-display text-lg font-bold text-[#0F2F28]">
                      {p.name}
                    </h2>
                    <span className="font-mono text-[11px] font-semibold text-[#6B7280]">
                      {p.photoAmt} photos
                    </span>
                  </div>
                  <p className="mt-1.5 line-clamp-2 text-xs text-[#4B5563]">
                    {p.description}
                  </p>

                  {/* Actual Shadow-DOM widget mount target rendered by public/widget.js */}
                  <div className="mt-4 pt-3 border-t border-[#EFEAE0]">
                    <div
                      className="furgood-widget"
                      data-pet-name={p.name}
                      data-type={p.species === "dog" ? "1" : "2"}
                      data-age={String(p.ageMonths)}
                      data-photos={String(p.photoAmt)}
                      data-sterilized={String(p.sterilized)}
                      data-color1={String(p.color1)}
                      data-state={stName}
                      data-hub-url="/"
                    />
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      </main>
    </div>
  );
}