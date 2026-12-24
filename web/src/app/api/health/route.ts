import { NextResponse } from "next/server";
import fs from "node:fs";
import path from "node:path";

export async function GET() {
  const modelsDir = path.join(process.cwd(), "public", "models");
  const ortDir = path.join(process.cwd(), "public", "ort");

  const modelFiles = [
    "furgood_vision_fp16w.onnx",
    "edge_adoption_model.json",
    "shelter_twins_index.json",
    "anti_abuse_manifold.json",
    "metrics.json",
  ];

  const assets = modelFiles.map((file) => {
    const fullPath = path.join(modelsDir, file);
    const exists = fs.existsSync(fullPath);
    const sizeBytes = exists ? fs.statSync(fullPath).size : 0;
    return { file, exists, sizeBytes };
  });

  const ortWasmReady = fs.existsSync(
    path.join(ortDir, "ort-wasm-simd-threaded.wasm")
  );

  return NextResponse.json(
    {
      status: "ok",
      service: "FurGood AI (PetFinder.my AI Fur Good)",
      runtime: "edge-client-onnx-wasm + fluid-compute-api",
      inferenceCostPer1kMauUsd: 0.0,
      ortWasmReady,
      assets,
      timestamp: new Date().toISOString(),
    },
    {
      headers: {
        "Cache-Control": "no-store",
      },
    }
  );
}
