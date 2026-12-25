"use client";

import React, { useMemo, useState } from "react";
import {
  CheckCircle2,
  Landmark,
  QrCode,
  ShieldCheck,
  Sparkles,
  X,
} from "lucide-react";
import labelsData from "@/data/petfinderLabels.json";
import type { LanguageMode, LedgerEntry } from "@/lib/types";

export interface CheckoutRequest {
  type: "pledge" | "supporter_pass" | "rescue_triage";
  title: string;
  titleBm: string;
  petName: string;
  defaultStateName: string;
  defaultRm: number;
}

interface SandboxCheckoutModalProps {
  open: boolean;
  lang: LanguageMode;
  request: CheckoutRequest | null;
  blobActive: boolean;
  onClose: () => void;
  onConfirm: (payload: {
    type: "pledge" | "supporter_pass" | "rescue_triage";
    petName: string;
    stateName: string;
    grossRm: number;
    paymentRail: "DuitNow QR" | "FPX";
  }) => Promise<LedgerEntry | null>;
}

const PRESET_AMOUNTS = [5, 15, 50, 350] as const;

const REGIONAL_URGENT_STATES: Record<string, string> = {
  Melaka: "58.4% >100d wait",
  "Negeri Sembilan": "42.7% >100d wait",
  Perak: "36.1% >100d wait",
  Sabah: "Priority East MY",
};

/**
 * Deterministic 21x21 sandbox QR visual matrix with standard 3 finder corners.
 * Explicitly watermarked for simulation transparency (zero real charges).
 */
function buildSandboxQrCells(seedText: string): boolean[] {
  const N = 21;
  const grid = new Array<boolean>(N * N).fill(false);

  const stampFinder = (r0: number, c0: number) => {
    for (let r = 0; r < 7; r++) {
      for (let c = 0; c < 7; c++) {
        const isBorder = r === 0 || r === 6 || c === 0 || c === 6;
        const isCore = r >= 2 && r <= 4 && c >= 2 && c <= 4;
        grid[(r0 + r) * N + (c0 + c)] = isBorder || isCore;
      }
    }
  };
  stampFinder(0, 0);
  stampFinder(0, N - 7);
  stampFinder(N - 7, 0);

  let h = 2166136261;
  for (let i = 0; i < seedText.length; i++) {
    h ^= seedText.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }

  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const inTL = r < 8 && c < 8;
      const inTR = r < 8 && c >= N - 8;
      const inBL = r >= N - 8 && c < 8;
      if (inTL || inTR || inBL) continue;
      h ^= r * 31 + c * 17;
      h = Math.imul(h, 16777619);
      grid[r * N + c] = (h & 3) === 0 || (h & 3) === 2;
    }
  }
  return grid;
}

export default function SandboxCheckoutModal({
  open,
  lang,
  request,
  blobActive,
  onClose,
  onConfirm,
}: SandboxCheckoutModalProps) {
  const [amountRm, setAmountRm] = useState<number>(request?.defaultRm ?? 15);
  const [stateName, setStateName] = useState<string>(request?.defaultStateName ?? "Melaka");
  const [submitting, setSubmitting] = useState(false);
  const [receipt, setReceipt] = useState<LedgerEntry | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  React.useEffect(() => {
    if (request) {
      setAmountRm(request.defaultRm);
      setStateName(request.defaultStateName);
      setReceipt(null);
      setErrorMsg(null);
    }
  }, [request]);

  const recommendedRail: "DuitNow QR" | "FPX" = amountRm > 285.71 ? "FPX" : "DuitNow QR";
  const duitNowFee = Number((amountRm * 0.0035).toFixed(2));
  const fpxFee = 1.0;
  const cardFee = Number((amountRm * 0.025 + 1.0).toFixed(2));
  const chosenFee = recommendedRail === "DuitNow QR" ? duitNowFee : fpxFee;
  const netRm = Number(Math.max(0, amountRm - chosenFee).toFixed(2));
  const savedVsCard = Number(Math.max(0, cardFee - chosenFee).toFixed(2));

  const qrCells = useMemo(
    () => buildSandboxQrCells(`${request?.petName ?? "Pet"}|${stateName}|${amountRm}`),
    [request?.petName, stateName, amountRm]
  );

  if (!open || !request) return null;

  const handleConfirm = async () => {
    if (submitting) return;
    setSubmitting(true);
    setErrorMsg(null);
    const created = await onConfirm({
      type: request.type,
      petName: request.petName,
      stateName,
      grossRm: amountRm,
      paymentRail: recommendedRail,
    });
    if (created) {
      setReceipt(created);
    } else {
      setErrorMsg("Blocked or unavailable: ensure Layer-4 BotGuard telemetry is verified.");
    }
    setSubmitting(false);
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 p-4 backdrop-blur-xs"
      role="dialog"
      aria-modal="true"
      aria-labelledby="fg-checkout-title"
    >
      <div className="relative w-full max-w-lg overflow-hidden rounded-2xl border border-[#D6CFC2] bg-[#FFFBF4] shadow-2xl">
        {/* Modal Header */}
        <div className="flex items-start justify-between border-b border-[#E6DFD2] bg-[#0F2F28] px-5 py-4 text-white">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-amber-400/20 px-2.5 py-0.5 font-mono text-[10px] font-bold text-[#FDE68A]">
              <ShieldCheck className="h-3 w-3" />
              <span>SANDBOX SIMULATION · ZERO REAL CHARGE</span>
            </div>
            <h3 id="fg-checkout-title" className="mt-1.5 font-display text-lg font-bold">
              {lang === "bm" ? request.titleBm : request.title}
            </h3>
            <p className="text-xs text-teal-100/90">
              {request.petName} · Auto-routed to lowest-fee Malaysian rail
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-stone-200 transition hover:bg-white/10"
            aria-label="Close sandbox checkout"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="space-y-4 p-5 text-xs">
          {/* Amount & State Selector */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <span className="font-bold text-[#0F2F28]">Pledge Amount (RM)</span>
              <div className="mt-1.5 flex flex-wrap gap-1.5">
                {PRESET_AMOUNTS.map((amt) => (
                  <button
                    key={amt}
                    type="button"
                    onClick={() => {
                      setAmountRm(amt);
                      setReceipt(null);
                    }}
                    className={`rounded-lg px-2.5 py-1.5 font-mono font-bold transition ${
                      amountRm === amt
                        ? "bg-[#0F2F28] text-[#FDE68A]"
                        : "border border-[#D6CFC2] bg-white text-[#0F2F28]"
                    }`}
                  >
                    RM {amt}
                  </button>
                ))}
              </div>
              <input
                type="number"
                min={1}
                max={5000}
                value={amountRm}
                onChange={(e) => {
                  setAmountRm(Math.max(1, Math.min(5000, Number(e.target.value) || 1)));
                  setReceipt(null);
                }}
                className="mt-2 w-full rounded-lg border border-[#D6CFC2] bg-white px-2.5 py-1.5 font-mono font-bold text-[#0F2F28]"
              />
            </div>

            <div>
              <span className="font-bold text-[#0F2F28]">Destination Shelter State</span>
              <select
                value={stateName}
                onChange={(e) => {
                  setStateName(e.target.value);
                  setReceipt(null);
                }}
                className="mt-1.5 w-full rounded-lg border border-[#D6CFC2] bg-white px-2.5 py-2 font-semibold text-[#0F2F28]"
              >
                {labelsData.states.map((s) => (
                  <option key={s.id} value={s.name}>
                    {s.name}
                    {REGIONAL_URGENT_STATES[s.name]
                      ? ` (${REGIONAL_URGENT_STATES[s.name]})`
                      : ""}
                  </option>
                ))}
              </select>
              <p className="mt-1.5 text-[11px] text-[#6B7280]">
                100% net funds allocate to medical/kibble partner pools in{" "}
                <strong className="text-[#0F2F28]">{stateName}</strong>.
              </p>
            </div>
          </div>

          {/* Rail Comparison + Deterministic QR Visual */}
          <div className="grid grid-cols-1 gap-4 rounded-xl border border-[#E6DFD2] bg-white p-3.5 sm:grid-cols-12 sm:items-center">
            <div className="flex flex-col items-center justify-center sm:col-span-5">
              {recommendedRail === "DuitNow QR" ? (
                <div className="rounded-xl border-2 border-[#EC4899]/60 bg-white p-2.5 text-center shadow-xs">
                  <div className="mb-1.5 inline-flex items-center gap-1 rounded bg-[#EC4899]/10 px-2 py-0.5 font-mono text-[10px] font-extrabold text-[#9D174D]">
                    <QrCode className="h-3 w-3" />
                    <span>DuitNow QR (0.35%)</span>
                  </div>
                  <svg
                    viewBox="0 0 21 21"
                    className="mx-auto h-28 w-28"
                    shapeRendering="crispEdges"
                    aria-label="Simulated DuitNow QR Matrix"
                  >
                    <rect width="21" height="21" fill="#FFFFFF" />
                    {qrCells.map((on, idx) =>
                      on ? (
                        <rect
                          key={idx}
                          x={idx % 21}
                          y={Math.floor(idx / 21)}
                          width="1"
                          height="1"
                          fill="#0F2F28"
                        />
                      ) : null
                    )}
                  </svg>
                  <div className="mt-1 font-mono text-[10px] font-bold text-[#0F2F28]">
                    RM {amountRm.toFixed(2)} · DEMO ONLY
                  </div>
                </div>
              ) : (
                <div className="w-full rounded-xl border-2 border-[#0D9488] bg-teal-50/70 p-3 text-center">
                  <Landmark className="mx-auto h-8 w-8 text-[#0D9488]" />
                  <div className="mt-1.5 font-bold text-[#0F2F28]">FPX Smart Switch Active</div>
                  <div className="mt-0.5 font-mono text-[11px] text-teal-900">
                    Flat RM 1.00 beats 0.35% (&gt; RM 285.71)
                  </div>
                </div>
              )}
            </div>

            <div className="space-y-2 sm:col-span-7">
              <div className="flex items-center justify-between rounded-lg bg-[#FFFBF4] px-2.5 py-2 border border-[#EFEAE0]">
                <span className="font-semibold text-[#374151]">Auto-Selected Rail</span>
                <span className="font-mono font-extrabold text-[#0D9488]">
                  {recommendedRail} (fee RM {chosenFee.toFixed(2)})
                </span>
              </div>
              <div className="flex items-center justify-between rounded-lg bg-emerald-50 px-2.5 py-2 border border-emerald-200">
                <span className="font-semibold text-emerald-950">Net Reaching Shelter</span>
                <span className="font-mono text-sm font-extrabold text-emerald-800">
                  RM {netRm.toFixed(2)} ({((netRm / amountRm) * 100).toFixed(2)}%)
                </span>
              </div>
              <div className="flex items-center justify-between rounded-lg bg-amber-50/70 px-2.5 py-1.5 border border-amber-200">
                <span className="text-[#6B7280]">Saved vs Credit Card (2.5%+RM1)</span>
                <span className="font-mono font-bold text-amber-900">+RM {savedVsCard.toFixed(2)}</span>
              </div>
              <div className="text-[10px] text-[#6B7280]">
                Ledger tier:{" "}
                <span className="font-mono font-semibold text-[#0F2F28]">
                  {blobActive ? "Vercel Blob Private Store (sin1)" : "HMAC-SHA256 Signed Cookie"}
                </span>
              </div>
            </div>
          </div>

          {errorMsg && (
            <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 font-semibold text-rose-900">
              {errorMsg}
            </div>
          )}

          {receipt ? (
            <div className="rounded-xl border border-emerald-300 bg-emerald-50 p-3.5 text-emerald-950">
              <div className="flex items-center gap-2 font-bold text-sm">
                <CheckCircle2 className="h-4 w-4 text-emerald-700" />
                <span>Simulated Pledge Confirmed &amp; Persisted</span>
              </div>
              <div className="mt-1.5 grid grid-cols-2 gap-1 font-mono text-[11px]">
                <span>Receipt ID: {receipt.id}</span>
                <span>Rail: {receipt.paymentRail}</span>
                <span>Net Pool: +RM {receipt.netShelterRm.toFixed(2)}</span>
                <span>State: {receipt.stateName}</span>
              </div>
            </div>
          ) : (
            <div className="flex items-center justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={onClose}
                className="rounded-xl border border-[#D6CFC2] bg-white px-4 py-2 font-bold text-[#374151]"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleConfirm}
                disabled={submitting}
                className="inline-flex items-center gap-1.5 rounded-xl bg-[#0D9488] px-4 py-2 font-bold text-white shadow-sm transition hover:bg-[#0F766E] disabled:opacity-60"
              >
                <Sparkles className="h-4 w-4" />
                <span>
                  {submitting
                    ? "Logging Pledge..."
                    : `Confirm Simulated ${recommendedRail} (RM ${amountRm})`}
                </span>
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
