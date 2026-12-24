import type {
  AdoptionRiskResult,
  LanguageMode,
  PetProfileInput,
  TwinArchetypeMatch,
  VisionOnnxResult,
} from "./types";

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function wrapText(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  maxWidth: number,
  lineHeight: number,
  maxLines: number
) {
  const words = text.split(/\s+/);
  let line = "";
  let lineCount = 0;
  for (let n = 0; n < words.length; n++) {
    const testLine = line ? `${line} ${words[n]}` : words[n];
    if (ctx.measureText(testLine).width > maxWidth && line) {
      ctx.fillText(line, x, y + lineCount * lineHeight);
      line = words[n];
      lineCount += 1;
      if (lineCount >= maxLines) return;
    } else {
      line = testLine;
    }
  }
  if (line && lineCount < maxLines) {
    ctx.fillText(line, x, y + lineCount * lineHeight);
  }
}

export async function exportWhatsAppRescuePoster(params: {
  imageDataUrl: string;
  pet: PetProfileInput;
  stateName: string;
  vision: VisionOnnxResult;
  risk: AdoptionRiskResult;
  lang: LanguageMode;
}): Promise<string> {
  const W = 1080;
  const H = 1350;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas 2D unavailable");

  // Warm cream editorial shelter backdrop
  ctx.fillStyle = "#FFFBF4";
  ctx.fillRect(0, 0, W, H);

  // Header band
  ctx.fillStyle = "#0F2F28";
  ctx.fillRect(0, 0, W, 148);
  ctx.fillStyle = "#F59E0B";
  ctx.font = "700 24px system-ui, sans-serif";
  ctx.fillText(
    params.lang === "bm"
      ? "PETFINDER.MY × FURGOOD AI · POSTER PENYELAMATAN"
      : "PETFINDER.MY × FURGOOD AI · ADOPT & SPONSOR CARD",
    56,
    56
  );
  ctx.fillStyle = "#FFFFFF";
  ctx.font = "800 50px system-ui, sans-serif";
  const petTitle = (params.pet.name || "Shelter Sweetheart").slice(0, 26);
  ctx.fillText(petTitle, 56, 114);

  // Risk / urgency pill top-right
  const urgent = params.risk.pLongStayCalibrated >= 0.35;
  ctx.fillStyle = urgent ? "#DC2626" : "#0D9488";
  drawRoundedRect(ctx, W - 360, 42, 304, 62, 16);
  ctx.fill();
  ctx.fillStyle = "#FFFFFF";
  ctx.font = "700 24px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(
    urgent
      ? params.lang === "bm"
        ? `RISIKO TINGGI · ${Math.round(params.risk.pLongStayCalibrated * 100)}%`
        : `PRIORITY CARE · ${Math.round(params.risk.pLongStayCalibrated * 100)}%`
      : params.lang === "bm"
        ? `SIAP ADOPSI · SKOR ${Math.round(params.vision.pawpularity)}`
        : `PHOTO APPEAL · ${Math.round(params.vision.pawpularity)}/100`,
    W - 208,
    82
  );
  ctx.textAlign = "left";

  // Main photo frame
  const img = new Image();
  img.crossOrigin = "anonymous";
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error("Image load failed"));
    img.src = params.imageDataUrl;
  });

  const px = 56;
  const py = 182;
  const pw = W - 112;
  const ph = 650;
  ctx.save();
  drawRoundedRect(ctx, px, py, pw, ph, 28);
  ctx.clip();
  const scale = Math.max(pw / img.width, ph / img.height);
  const dw = img.width * scale;
  const dh = img.height * scale;
  ctx.drawImage(img, px + (pw - dw) / 2, py + (ph - dh) / 2, dw, dh);
  ctx.restore();

  // Photo overlay pill
  ctx.fillStyle = "rgba(15, 47, 40, 0.86)";
  drawRoundedRect(ctx, px + 24, py + ph - 74, 410, 52, 14);
  ctx.fill();
  ctx.fillStyle = "#FDE68A";
  ctx.font = "700 22px system-ui, sans-serif";
  const ageLabel =
    params.pet.ageMonths >= 12
      ? `${(params.pet.ageMonths / 12).toFixed(1)} yrs`
      : `${params.pet.ageMonths} mos`;
  ctx.fillText(
    `${params.pet.species === "dog" ? "Dog" : "Cat"} · ${ageLabel} · ${params.stateName}`,
    px + 44,
    py + ph - 40
  );

  // Care readiness badges
  const badges = [
    params.pet.vaccinated === 1 ? "Vaccinated" : "Needs Vaccine",
    params.pet.dewormed === 1 ? "Dewormed" : "Deworm Pending",
    params.pet.sterilized === 1 ? "Sterilized" : "Unsterilized",
    params.pet.feeRm === 0 ? "RM 0 Fee" : `RM ${params.pet.feeRm} Fee`,
  ];
  let bx = 56;
  const by = 864;
  ctx.font = "700 22px system-ui, sans-serif";
  for (const badge of badges) {
    const bw = ctx.measureText(badge).width + 38;
    ctx.fillStyle = badge.startsWith("Needs") || badge.startsWith("Deworm P")
      ? "#FEF3C7"
      : "#CCFBF1";
    drawRoundedRect(ctx, bx, by, bw, 48, 12);
    ctx.fill();
    ctx.fillStyle = "#0F2F28";
    ctx.fillText(badge, bx + 19, by + 31);
    bx += bw + 14;
  }

  // Story summary box
  ctx.fillStyle = "#FFFFFF";
  ctx.strokeStyle = "#E5E7EB";
  ctx.lineWidth = 2;
  drawRoundedRect(ctx, 56, 940, W - 112, 238, 22);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#0F2F28";
  ctx.font = "700 25px system-ui, sans-serif";
  ctx.fillText(
    params.lang === "bm" ? "Nota Ringkas Penyelamat" : "Rescuer Story & Adoption Notes",
    84,
    986
  );
  ctx.fillStyle = "#374151";
  ctx.font = "400 24px system-ui, sans-serif";
  const bio =
    params.pet.description.trim() ||
    (params.lang === "bm"
      ? "Haiwan penyelamat penyayang di Malaysia sedang mencari rumah kekal atau tajaan perubatan sementara."
      : "Gentle rescued companion looking for a loving Malaysian home or partial shelter vet sponsorship.");
  wrapText(ctx, bio, 84, 1028, W - 168, 34, 4);

  // Footer strip
  ctx.fillStyle = "#0F2F28";
  drawRoundedRect(ctx, 56, 1208, W - 112, 98, 20);
  ctx.fill();
  ctx.fillStyle = "#FFFFFF";
  ctx.font = "700 24px system-ui, sans-serif";
  ctx.fillText(
    `Est. Monthly Care: RM ${params.risk.estimatedCareCostRm} · Vet Gap: RM ${params.risk.vetDeficitRm}`,
    84,
    1250
  );
  ctx.fillStyle = "#99F6E4";
  ctx.font = "500 20px system-ui, sans-serif";
  ctx.fillText(
    "Generated locally at $0.00 AI cost · Share on WhatsApp / PetFinder.my · CC BY 4.0",
    84,
    1284
  );

  return canvas.toDataURL("image/png");
}

export async function exportSupporterCollectorCard(params: {
  imageDataUrl: string;
  twin: TwinArchetypeMatch;
  vision: VisionOnnxResult;
  pledgeRm: number;
}): Promise<string> {
  const W = 1080;
  const H = 640;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas 2D unavailable");

  // Deep emerald foil gradient card
  const grad = ctx.createLinearGradient(0, 0, W, H);
  grad.addColorStop(0, "#0A221D");
  grad.addColorStop(0.55, "#113830");
  grad.addColorStop(1, "#1D3B36");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, H);

  ctx.strokeStyle = "#FBBF24";
  ctx.lineWidth = 4;
  drawRoundedRect(ctx, 20, 20, W - 40, H - 40, 24);
  ctx.stroke();

  ctx.fillStyle = "#FCD34D";
  ctx.font = "700 20px system-ui, sans-serif";
  ctx.fillText("FURGOOD STUDIO · SUPPORTER COLLECTOR PASS", 54, 70);
  ctx.fillStyle = "#FFFFFF";
  ctx.font = "800 40px system-ui, sans-serif";
  ctx.fillText(`Shelter Twin: ${params.twin.archetypeName}`, 54, 122);

  // User image
  const img = new Image();
  img.crossOrigin = "anonymous";
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error("Card image error"));
    img.src = params.imageDataUrl;
  });

  ctx.save();
  drawRoundedRect(ctx, 54, 158, 340, 340, 20);
  ctx.clip();
  const s = Math.max(340 / img.width, 340 / img.height);
  ctx.drawImage(
    img,
    54 + (340 - img.width * s) / 2,
    158 + (340 - img.height * s) / 2,
    img.width * s,
    img.height * s
  );
  ctx.restore();

  // Stats panel
  ctx.fillStyle = "rgba(255,255,255,0.08)";
  drawRoundedRect(ctx, 430, 158, 594, 340, 20);
  ctx.fill();

  const rows = [
    ["64-D Visual Cosine Similarity", `${Math.round(params.twin.similarity * 100)}% match`],
    ["Visual Appeal Score (ONNX)", `${params.vision.pawpularity.toFixed(1)} / 100`],
    ["Matched Shelter Cohort", `${params.twin.breedLabel} · ${params.twin.stateName}`],
    ["Adopted <30 Days Benchmark", `${params.twin.cohortAdoptedUnder30dPct}%`],
    ["Simulated DuitNow Impact", `RM ${params.pledgeRm.toFixed(2)} (RM 0 fee <= RM 285)`],
  ];

  let ry = 212;
  for (const [k, v] of rows) {
    ctx.fillStyle = "#A7F3D0";
    ctx.font = "600 20px system-ui, sans-serif";
    ctx.fillText(k, 462, ry);
    ctx.fillStyle = "#FFFFFF";
    ctx.font = "700 24px system-ui, sans-serif";
    ctx.fillText(v, 462, ry + 30);
    ry += 62;
  }

  ctx.fillStyle = "#FDE68A";
  ctx.font = "600 18px system-ui, sans-serif";
  ctx.fillText(
    "Verified 100% browser-side inference ($0 server GPU cost) · Keeps core animal welfare triage free.",
    54,
    562
  );

  return canvas.toDataURL("image/png");
}
