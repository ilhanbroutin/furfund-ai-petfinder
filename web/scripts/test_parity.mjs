/**
 * Mandatory Python-vs-TypeScript numerical parity test for exported LightGBM JSON models.
 * Asserts max abs diff < 1e-4 across 20 held-out reference rows for BOTH models.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..', '..');
const modelsDir = path.join(root, 'artifacts', 'models');

function evalTree(node, x) {
  let cur = node;
  while (Array.isArray(cur)) {
    const [feat, thr, left, right, dl] = cur;
    const v = x[feat];
    if (Number.isNaN(v)) cur = dl ? left : right;
    else cur = v <= thr ? left : right;
  }
  return cur;
}

function sigmoid(z) {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

function softmax(logits) {
  const m = Math.max(...logits);
  const ex = logits.map((v) => Math.exp(v - m));
  const s = ex.reduce((a, b) => a + b, 0);
  return ex.map((e) => e / s);
}

function checkAdoption() {
  const model = JSON.parse(fs.readFileSync(path.join(modelsDir, 'adoption_urgency_model.json'), 'utf8'));
  const ref = JSON.parse(fs.readFileSync(path.join(modelsDir, 'adoption_parity_ref.json'), 'utf8'));
  let maxDiff = 0;
  for (const row of ref.rows) {
    const raw = new Array(model.num_class).fill(0);
    for (let i = 0; i < model.trees.length; i++) {
      raw[i % model.num_class] += evalTree(model.trees[i], row.features);
    }
    const probs = softmax(raw.map((v) => v / model.temperature));
    for (let c = 0; c < 5; c++) {
      maxDiff = Math.max(maxDiff, Math.abs(probs[c] - row.expected_probs[c]));
    }
  }
  console.log(`[parity] Adoption-Urgency (20 rows x 5 classes): max abs diff = ${maxDiff.toExponential(3)}`);
  if (maxDiff >= 1e-4) throw new Error(`Adoption parity failed: ${maxDiff}`);
}

function checkAntiAbuse() {
  const model = JSON.parse(fs.readFileSync(path.join(modelsDir, 'anti_abuse_model.json'), 'utf8'));
  const ref = JSON.parse(fs.readFileSync(path.join(modelsDir, 'anti_abuse_parity_ref.json'), 'utf8'));
  let maxDiff = 0;
  for (const row of ref.rows) {
    let raw = 0;
    for (let i = 0; i < model.trees.length; i++) {
      raw += evalTree(model.trees[i], row.features);
    }
    const prob = sigmoid(raw);
    maxDiff = Math.max(maxDiff, Math.abs(prob - row.expected_prob));
  }
  console.log(`[parity] Anti-Abuse (20 rows): max abs diff = ${maxDiff.toExponential(3)}`);
  if (maxDiff >= 1e-4) throw new Error(`Anti-abuse parity failed: ${maxDiff}`);
}

checkAdoption();
checkAntiAbuse();
console.log('[ok] Both JS/TS LightGBM models passed exact numerical parity (< 1e-4)!');
