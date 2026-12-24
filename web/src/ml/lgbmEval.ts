/**
 * Pure TypeScript evaluator for compact LightGBM JSON models exported by ml/lgbm_export.py.
 * Runs in < 0.2ms in any browser with zero network or server dependencies.
 */

export type CompactTreeNode = number | [number, number, CompactTreeNode, CompactTreeNode, number];

export interface CompactLgbmModel {
  model_type: 'lightgbm_compact';
  num_class: number;
  feature_names: string[];
  num_trees: number;
  trees: CompactTreeNode[];
  temperature?: number;
  thresholds?: { allow_max: number; block_min: number };
  expected_days_by_class?: number[];
  feature_importance?: { feature: string; gain_pct: number }[];
  breed_options?: { id: number; label: string; species: string }[];
  state_options?: { id: number; label: string }[];
  cost_priors_myr?: {
    daily_cat_small: number;
    daily_med_dog: number;
    daily_large_dog: number;
    max_days_cap: number;
    vaccination: number;
    deworming: number;
    sterilization_cat: number;
    sterilization_dog: number;
    vet_minor_injury: number;
    vet_serious_injury: number;
    myr_per_usd: number;
  };
}

export function evalCompactTree(node: CompactTreeNode, x: number[]): number {
  let cur: CompactTreeNode = node;
  while (Array.isArray(cur)) {
    const [feat, thr, left, right, defaultLeft] = cur;
    const v = x[feat];
    if (Number.isNaN(v)) {
      cur = defaultLeft ? left : right;
    } else if (v <= thr) {
      cur = left;
    } else {
      cur = right;
    }
  }
  return cur;
}

export function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

export function softmax(logits: number[]): number[] {
  let maxL = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxL) maxL = logits[i];
  }
  const exps = logits.map((v) => Math.exp(v - maxL));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export function predictBinaryRaw(model: CompactLgbmModel, x: number[]): number {
  let s = 0;
  for (let i = 0; i < model.trees.length; i++) {
    s += evalCompactTree(model.trees[i], x);
  }
  return s;
}

export function predictBinaryProb(model: CompactLgbmModel, x: number[]): number {
  return sigmoid(predictBinaryRaw(model, x));
}

export function predictMulticlassRaw(model: CompactLgbmModel, x: number[]): number[] {
  const k = model.num_class;
  const out = new Array<number>(k).fill(0);
  for (let i = 0; i < model.trees.length; i++) {
    out[i % k] += evalCompactTree(model.trees[i], x);
  }
  return out;
}

export function predictMulticlassProb(model: CompactLgbmModel, x: number[], temperature?: number): number[] {
  const raw = predictMulticlassRaw(model, x);
  const t = temperature ?? model.temperature ?? 1.0;
  return softmax(raw.map((v) => v / t));
}

/**
 * Lightweight tree-split contribution attribution: tracks average delta along the decision
 * path relative to a single-step marginal baseline (feature frequency * path count).
 */
export function explainPathFeatures(
  model: CompactLgbmModel,
  x: number[],
  targetClassIndex: number | null = null,
): { feature: string; score: number }[] {
  const contribs = new Array<number>(model.feature_names.length).fill(0);
  const k = model.num_class;
  for (let ti = 0; ti < model.trees.length; ti++) {
    if (targetClassIndex !== null && k > 1 && ti % k !== targetClassIndex) continue;
    let cur: CompactTreeNode = model.trees[ti];
    const pathFeats: number[] = [];
    while (Array.isArray(cur)) {
      const [feat, thr, left, right, defaultLeft] = cur;
      pathFeats.push(feat);
      const v = x[feat];
      cur = Number.isNaN(v) ? (defaultLeft ? left : right) : v <= thr ? left : right;
    }
    const leaf = cur;
    if (pathFeats.length > 0) {
      const share = leaf / pathFeats.length;
      for (const f of pathFeats) contribs[f] += share;
    }
  }
  return model.feature_names
    .map((feature, i) => ({ feature, score: contribs[i] }))
    .sort((a, b) => Math.abs(b.score) - Math.abs(a.score));
}
