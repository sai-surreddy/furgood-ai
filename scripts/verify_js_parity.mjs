import fs from "node:fs";
import path from "node:path";

const KAGGLE_OUT = "D:/kaggle/artifacts/kaggle_run";
const edge = JSON.parse(fs.readFileSync(path.join(KAGGLE_OUT, "edge_adoption_model.json"), "utf8"));
const parity = JSON.parse(fs.readFileSync(path.join(KAGGLE_OUT, "parity_vectors.json"), "utf8"));

function evalTree(node, x) {
  let cur = node;
  let guard = 0;
  while (cur && guard < 128) {
    if (cur.leaf_value !== undefined) return cur.leaf_value;
    const v = x[cur.split_feature] ?? 0;
    const thr = Number(cur.threshold ?? 0);
    if (Number.isNaN(v)) cur = cur.default_left ? cur.left_child : cur.right_child;
    else cur = v <= thr ? cur.left_child : cur.right_child;
    guard++;
  }
  return 0;
}

function evalMargin(trees, x) {
  let s = 0;
  for (let i = 0; i < trees.length; i++) s += evalTree(trees[i].tree_structure, x);
  return s;
}

let maxDiff = 0;
for (let i = 0; i < parity.vectors.length; i++) {
  const vec = parity.vectors[i];
  const jsZ = evalMargin(edge.trees, vec.features);
  const diff = Math.abs(jsZ - vec.expectedRawZ);
  if (diff > maxDiff) maxDiff = diff;
}

console.log(
  `Verified ${parity.vectors.length} vectors across ${edge.trees.length} exported LightGBM trees | maxAbsDiff = ${maxDiff.toExponential(3)}`
);
if (maxDiff > 1e-4) {
  process.exit(1);
}
