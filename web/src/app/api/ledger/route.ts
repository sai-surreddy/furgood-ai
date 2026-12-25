import { createHmac, timingSafeEqual } from "node:crypto";
import { get, list, put } from "@vercel/blob";
import { NextResponse } from "next/server";
import type { LedgerEntry, LedgerSummary } from "@/lib/types";

const COOKIE_NAME = "furgood_ledger_v1";
const BLOB_PREFIX = "ledger/";
// Sandbox demo HMAC key (simulated sandbox pledges only — zero real financial instruments)
const LEDGER_SECRET =
  process.env.LEDGER_HMAC_SECRET || "furgood-demo-sandbox-hmac-2027-petfinder";

// Seeded realistic sandbox shelter ledger so the live app boots cleanly at $0 DB cost
// while recording interactive pledges, Daily Rescue Duel sponsor matches, and Supporter Passes.
const SEED_ENTRIES: LedgerEntry[] = [
  {
    id: "seed-melaka-01",
    timestamp: "2026-12-24T09:15:00.000Z",
    type: "pledge",
    petName: "Kopi (Senior Mixed Terrier)",
    stateName: "Melaka",
    grossRm: 50,
    railFeeRm: 0.18,
    netShelterRm: 49.82,
    paymentRail: "DuitNow QR",
    verifiedHuman: true,
  },
  {
    id: "seed-n9-02",
    timestamp: "2026-12-24T10:42:00.000Z",
    type: "supporter_pass",
    petName: "Milo (Window Tabby)",
    stateName: "Negeri Sembilan",
    grossRm: 15,
    railFeeRm: 0.05,
    netShelterRm: 14.95,
    paymentRail: "DuitNow QR",
    verifiedHuman: true,
  },
  {
    id: "seed-penang-03",
    timestamp: "2026-12-24T11:20:00.000Z",
    type: "duel_match",
    petName: "Daily Rescue Duel Pool (Batch #14)",
    stateName: "Pulau Pinang",
    grossRm: 20,
    railFeeRm: 0,
    netShelterRm: 20.0,
    paymentRail: "DuitNow QR",
    verifiedHuman: true,
  },
  {
    id: "seed-sabah-04",
    timestamp: "2026-12-24T12:08:00.000Z",
    type: "rescue_triage",
    petName: "Oreo (Shadow-Floor Cat)",
    stateName: "Sabah",
    grossRm: 35,
    railFeeRm: 0.12,
    netShelterRm: 34.88,
    paymentRail: "DuitNow QR",
    verifiedHuman: true,
  },
];

// Global instance cache persists immutable Blob parses + warm container entries
const globalForLedger = globalThis as unknown as {
  __furgoodLedger?: LedgerEntry[];
  __furgoodBlobEntries?: Map<string, LedgerEntry>;
};

function getWarmLedger(): LedgerEntry[] {
  if (!globalForLedger.__furgoodLedger) {
    globalForLedger.__furgoodLedger = [];
  }
  return globalForLedger.__furgoodLedger;
}

function getBlobCache(): Map<string, LedgerEntry> {
  if (!globalForLedger.__furgoodBlobEntries) {
    globalForLedger.__furgoodBlobEntries = new Map<string, LedgerEntry>();
  }
  return globalForLedger.__furgoodBlobEntries;
}

function isBlobEnabled(): boolean {
  return Boolean(process.env.BLOB_READ_WRITE_TOKEN);
}

function isValidLedgerEntry(item: unknown): item is LedgerEntry {
  if (!item || typeof item !== "object") return false;
  const obj = item as Partial<LedgerEntry>;
  return (
    typeof obj.id === "string" &&
    typeof obj.netShelterRm === "number" &&
    typeof obj.petName === "string"
  );
}

async function readBlobEntries(): Promise<LedgerEntry[]> {
  if (!isBlobEnabled()) return [];
  const cache = getBlobCache();
  try {
    const { blobs } = await list({ prefix: BLOB_PREFIX, limit: 35 });
    const missing = blobs.filter((b) => !cache.has(b.pathname));
    if (missing.length > 0) {
      await Promise.all(
        missing.map(async (b) => {
          try {
            const res = await get(b.pathname, { access: "private" });
            if (res?.statusCode === 200 && res.stream) {
              const parsed = (await new Response(res.stream).json()) as unknown;
              if (isValidLedgerEntry(parsed)) {
                cache.set(b.pathname, parsed);
              }
            }
          } catch {
            // Skip individual unreadable blob cleanly without failing ledger GET
          }
        })
      );
    }
    return blobs
      .map((b) => cache.get(b.pathname))
      .filter((e): e is LedgerEntry => Boolean(e));
  } catch {
    return Array.from(cache.values());
  }
}

async function writeBlobEntry(entry: LedgerEntry): Promise<boolean> {
  if (!isBlobEnabled()) return false;
  try {
    // Reversed epoch keeps newest immutable ledger entries first in Blob list()
    const revTs = String(Math.max(0, 9999999999999 - Date.now())).padStart(13, "0");
    const pathname = `${BLOB_PREFIX}${revTs}-${entry.id}.json`;
    await put(pathname, JSON.stringify(entry), {
      access: "private",
      addRandomSuffix: false,
      contentType: "application/json",
    });
    getBlobCache().set(pathname, entry);
    return true;
  } catch {
    return false;
  }
}

function signPayload(payloadB64: string): string {
  return createHmac("sha256", LEDGER_SECRET).update(payloadB64).digest("base64url");
}

function parseCookieHeader(cookieHeader: string | null): Record<string, string> {
  const map: Record<string, string> = {};
  if (!cookieHeader) return map;
  for (const part of cookieHeader.split(";")) {
    const eq = part.indexOf("=");
    if (eq <= 0) continue;
    const k = part.slice(0, eq).trim();
    const v = part.slice(eq + 1).trim();
    map[k] = v;
  }
  return map;
}

function readSignedCookieEntries(request: Request): LedgerEntry[] {
  try {
    const cookies = parseCookieHeader(request.headers.get("cookie"));
    const raw = cookies[COOKIE_NAME];
    if (!raw || !raw.includes(".")) return [];
    const [payloadB64, sig] = raw.split(".", 2);
    if (!payloadB64 || !sig) return [];
    const expectedSig = signPayload(payloadB64);
    const sigBuf = Buffer.from(sig);
    const expBuf = Buffer.from(expectedSig);
    if (sigBuf.length !== expBuf.length || !timingSafeEqual(sigBuf, expBuf)) {
      return [];
    }
    const decoded = JSON.parse(Buffer.from(payloadB64, "base64url").toString("utf8"));
    if (!Array.isArray(decoded)) return [];
    return decoded.filter(isValidLedgerEntry);
  } catch {
    return [];
  }
}

function encodeSignedCookieValue(userEntries: LedgerEntry[]): string {
  const compact = userEntries.slice(0, 18);
  const payloadB64 = Buffer.from(JSON.stringify(compact), "utf8").toString("base64url");
  return `${payloadB64}.${signPayload(payloadB64)}`;
}

function mergeLedger(
  blobEntries: LedgerEntry[],
  cookieEntries: LedgerEntry[]
): LedgerEntry[] {
  const seen = new Set<string>();
  const combined: LedgerEntry[] = [];
  for (const source of [blobEntries, cookieEntries, getWarmLedger(), SEED_ENTRIES]) {
    for (const item of source) {
      if (!seen.has(item.id)) {
        seen.add(item.id);
        combined.push(item);
      }
    }
  }
  return combined.sort((a, b) => (a.timestamp < b.timestamp ? 1 : -1));
}

function computeRailFee(
  amountRm: number,
  rail: "DuitNow QR" | "FPX" | "Card"
): number {
  if (rail === "DuitNow QR") {
    // 0.35% MDR estimate (beats RM 1.00 flat FPX below RM 285.71)
    return Number((amountRm * 0.0035).toFixed(2));
  }
  if (rail === "FPX") {
    return 1.0;
  }
  return Number((amountRm * 0.025 + 1.0).toFixed(2));
}

function buildSummary(entries: LedgerEntry[], blobActive: boolean): LedgerSummary {
  const stateMap = new Map<string, { netRm: number; count: number }>();
  let totalGrossRm = 0;
  let totalNetRm = 0;
  let totalFeesSavedVsCardRm = 0;

  for (const e of entries) {
    totalGrossRm += e.grossRm;
    totalNetRm += e.netShelterRm;
    const cardFee = e.grossRm * 0.025 + 1.0;
    totalFeesSavedVsCardRm += Math.max(0, cardFee - e.railFeeRm);
    const prev = stateMap.get(e.stateName) ?? { netRm: 0, count: 0 };
    stateMap.set(e.stateName, {
      netRm: Number((prev.netRm + e.netShelterRm).toFixed(2)),
      count: prev.count + 1,
    });
  }

  const byState = Array.from(stateMap.entries())
    .map(([stateName, agg]) => ({ stateName, ...agg }))
    .sort((a, b) => b.netRm - a.netRm)
    .slice(0, 6);

  return {
    count: entries.length,
    totalGrossRm: Number(totalGrossRm.toFixed(2)),
    totalNetRm: Number(totalNetRm.toFixed(2)),
    totalFeesSavedVsCardRm: Number(totalFeesSavedVsCardRm.toFixed(2)),
    blobActive,
    persistedMode: blobActive
      ? "Vercel Blob Private Ledger (sin1) + HMAC Cookie ($0/mo Free Tier)"
      : "HMAC-SHA256 Signed Session + Warm Edge Ledger ($0 DB cost)",
    feeSavingsNote:
      "DuitNow QR saves vs flat RM 1.00 FPX for all gifts <= RM 285.71",
    byState,
  };
}

export async function GET(request: Request) {
  const blobActive = isBlobEnabled();
  const [blobEntries, cookieEntries] = await Promise.all([
    readBlobEntries(),
    Promise.resolve(readSignedCookieEntries(request)),
  ]);
  const entries = mergeLedger(blobEntries, cookieEntries);
  const summary = buildSummary(entries, blobActive);

  return NextResponse.json(
    {
      entries: entries.slice(0, 40),
      summary,
    },
    {
      headers: {
        "Cache-Control": "no-store",
      },
    }
  );
}

export async function POST(request: Request) {
  try {
    const body = (await request.json()) as Partial<{
      type: LedgerEntry["type"];
      petName: string;
      stateName: string;
      grossRm: number;
      paymentRail: LedgerEntry["paymentRail"];
      verifiedHuman: boolean;
      botScore: number;
    }>;

    // Anti-Sybil guard for sponsor-matched / duel payouts
    if (
      body.verifiedHuman === false ||
      (typeof body.botScore === "number" && body.botScore >= 0.72)
    ) {
      return NextResponse.json(
        {
          error: "Blocked by Layer-4 Anti-Abuse Guard",
          reason: "Automated / high-risk telemetry detected; sponsor pool protected.",
        },
        { status: 403 }
      );
    }

    const grossRm = Number(body.grossRm);
    if (!Number.isFinite(grossRm) || grossRm < 1 || grossRm > 5000) {
      return NextResponse.json(
        { error: "Donation amount must be between RM 1 and RM 5,000" },
        { status: 400 }
      );
    }

    const allowedTypes: LedgerEntry["type"][] = [
      "pledge",
      "supporter_pass",
      "duel_match",
      "rescue_triage",
    ];
    const type = allowedTypes.includes(body.type as LedgerEntry["type"])
      ? (body.type as LedgerEntry["type"])
      : "pledge";

    const allowedRails: LedgerEntry["paymentRail"][] = [
      "DuitNow QR",
      "FPX",
      "Card",
    ];
    const paymentRail = allowedRails.includes(
      body.paymentRail as LedgerEntry["paymentRail"]
    )
      ? (body.paymentRail as LedgerEntry["paymentRail"])
      : grossRm > 285.71
        ? "FPX"
        : "DuitNow QR";

    const petName = String(body.petName || "Community Shelter Pet")
      .replace(/[<>]/g, "")
      .trim()
      .slice(0, 64);
    const stateName = String(body.stateName || "Selangor")
      .replace(/[<>]/g, "")
      .trim()
      .slice(0, 32);

    const railFeeRm = computeRailFee(grossRm, paymentRail);
    const netShelterRm = Number(Math.max(0, grossRm - railFeeRm).toFixed(2));

    const entry: LedgerEntry = {
      id: `fg-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`,
      timestamp: new Date().toISOString(),
      type,
      petName: petName || "Community Shelter Pet",
      stateName: stateName || "Selangor",
      grossRm: Number(grossRm.toFixed(2)),
      railFeeRm,
      netShelterRm,
      paymentRail,
      verifiedHuman: true,
    };

    const existingCookieEntries = readSignedCookieEntries(request);
    const updatedUserEntries = [entry, ...existingCookieEntries].slice(0, 18);

    const warmLedger = getWarmLedger();
    warmLedger.unshift(entry);
    if (warmLedger.length > 120) {
      warmLedger.length = 120;
    }

    const blobPersisted = await writeBlobEntry(entry);

    const res = NextResponse.json(
      { entry, ok: true, blobPersisted },
      { status: 201 }
    );
    res.cookies.set(COOKIE_NAME, encodeSignedCookieValue(updatedUserEntries), {
      httpOnly: true,
      sameSite: "lax",
      path: "/",
      maxAge: 60 * 60 * 24 * 30,
    });
    return res;
  } catch {
    return NextResponse.json({ error: "Invalid JSON body" }, { status: 400 });
  }
}
