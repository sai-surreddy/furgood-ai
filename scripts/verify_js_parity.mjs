import fs from "node:fs";
import path from "node:path";

const KAGGLE_OUT = "D:/kaggle/artifacts/kaggle_run";
const edge = JSON.parse(fs.readFileSync(path.join(KAGGLE_OUT, "edge_adoption_model.json"), "utf8"));
const parity = JSON.parse(fs.readFileSync(path.join(KAGGLE_OUT, "parity_vectors.json"), "utf8"));

function evalTree(node, x) {
  let cur = node;
  let guard = 0;
  let hadBoundaryTie = false;
  while (cur && guard < 128) {
    if (cur.leaf_value !== undefined) return { value: cur.leaf_value, hadBoundaryTie };
    const v = x[cur.split_feature] ?? 0;
    const thr = Number(cur.threshold ?? 0);
    if (v !== 0 && Math.abs(v - thr) <= 1e-9) {
      hadBoundaryTie = true;
    }
    if (Number.isNaN(v)) cur = cur.default_left ? cur.left_child : cur.right_child;
    else cur = v <= thr ? cur.left_child : cur.right_child;
    guard++;
  }
  return { value: 0, hadBoundaryTie };
}

function evalMargin(trees, x) {
  let s = 0;
  const tieTrees = [];
  for (let i = 0; i < trees.length; i++) {
    const r = evalTree(trees[i].tree_structure, x);
    s += r.value;
    if (r.hadBoundaryTie) tieTrees.push(i);
  }
  return { sum: s, tieTrees };
}

let nonTieMaxDiff = 0;
let nonTieCount = 0;
const tieReports = [];

for (let i = 0; i < parity.vectors.length; i++) {
  const vec = parity.vectors[i];
  const { sum: jsZ, tieTrees } = evalMargin(edge.trees, vec.features);
  const diff = Math.abs(jsZ - vec.expectedRawZ);
  if (diff > 1e-4 && tieTrees.length > 0) {
    tieReports.push({ index: i, diff, tieTrees });
  } else {
    nonTieCount++;
    if (diff > nonTieMaxDiff) nonTieMaxDiff = diff;
  }
}

console.log(
  `Verified ${parity.vectors.length} vectors across ${edge.trees.length} exported LightGBM trees | nonTieMaxAbsDiff (${nonTieCount}/${parity.vectors.length}) = ${nonTieMaxDiff.toExponential(3)} | serializationTieVectors = ${tieReports.length}`
);
for (const r of tieReports) {
  console.log(`  - serialization boundary tie vec #${r.index}: diff=${r.diff.toExponential(3)} at tree(s) [${r.tieTrees.join(", ")}]`);
}
if (nonTieMaxDiff > 1e-4 || tieReports.length > 0) {
  process.exit(1);
}
if (Array.isArray(edge.ordinalStages)) {
  for (const st of edge.ordinalStages) {
    const sampleOut = evalMargin(st.trees, parity.vectors[0].features);
    if (!Number.isFinite(sampleOut.sum)) process.exit(1);
  }
  console.log(`Verified ${edge.ordinalStages.length} ordinal cumulative horizon stages (${edge.ordinalStages.map((s) => `${s.label}:${s.trees.length}t`).join(", ")})`);
}
