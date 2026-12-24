import * as ort from 'onnxruntime-web/wasm';

// Force single-threaded WASM so the static site works everywhere without COOP/COEP SharedArrayBuffer headers
// Resolve WASM paths from document baseURI so it works on root domains AND GitHub Pages subpaths
ort.env.wasm.wasmPaths = typeof window !== 'undefined' ? new URL('./ort/', document.baseURI).href : './ort/';
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;

export const ATTR_NAMES = [
  'Subject Focus',
  'Eyes',
  'Face',
  'Near',
  'Action',
  'Accessory',
  'Group',
  'Collage',
  'Human',
  'Occlusion',
  'Info',
  'Blur',
] as const;

export const NEGATIVE_ATTRS = new Set(['Collage', 'Occlusion', 'Info', 'Blur', 'Group']);

const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];
const IMG_SIZE = 224;

export interface PawpularityResult {
  score: number; // 0..100
  attrs: { name: string; prob: number; isWarning: boolean }[];
  tips: string[];
  latencyMs: number;
}

export interface CropCandidateResult {
  id: string;
  label: string;
  dataUrl: string;
  score: number;
  deltaFromOriginal: number;
  latencyMs: number;
}

let sessionPromise: Promise<ort.InferenceSession> | null = null;

export async function getPawpularitySession(): Promise<ort.InferenceSession> {
  if (!sessionPromise) {
    sessionPromise = ort.InferenceSession.create('./models/pawpularity_multitask.onnx', {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
  }
  return sessionPromise;
}

function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

function canvasToChwTensor(source: HTMLCanvasElement | HTMLImageElement): ort.Tensor {
  const tmp = document.createElement('canvas');
  tmp.width = IMG_SIZE;
  tmp.height = IMG_SIZE;
  const ctx = tmp.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Canvas 2D context unavailable');
  ctx.drawImage(source, 0, 0, IMG_SIZE, IMG_SIZE);
  const { data } = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);
  const hw = IMG_SIZE * IMG_SIZE;
  const floatData = new Float32Array(3 * hw);
  for (let i = 0; i < hw; i++) {
    const r = data[i * 4] / 255.0;
    const g = data[i * 4 + 1] / 255.0;
    const b = data[i * 4 + 2] / 255.0;
    floatData[i] = (r - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    floatData[hw + i] = (g - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    floatData[2 * hw + i] = (b - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }
  return new ort.Tensor('float32', floatData, [1, 3, IMG_SIZE, IMG_SIZE]);
}

function buildTips(attrs: { name: string; prob: number; isWarning: boolean }[], score: number): string[] {
  const tips: string[] = [];
  const map = new Map(attrs.map((a) => [a.name, a.prob]));
  if ((map.get('Blur') ?? 0) > 0.35) tips.push('Photo looks slightly soft — use a steadier crop or better daylight.');
  if ((map.get('Collage') ?? 0) > 0.25) tips.push('Single hero shots outperform collages; crop to one clear face.');
  if ((map.get('Occlusion') ?? 0) > 0.35) tips.push('Foreground clutter partially blocks your pet — tighten framing.');
  if ((map.get('Info') ?? 0) > 0.3) tips.push('Avoid overlaid text or borders on the main adoption photo.');
  if ((map.get('Eyes') ?? 0) < 0.65) tips.push('Clear eye contact lifts donor engagement — capture eye-level shots.');
  if ((map.get('Near') ?? 0) < 0.45) tips.push('Move slightly closer so your pet fills ~65–80% of the frame.');
  if ((map.get('Face') ?? 0) < 0.7) tips.push('Turn the camera slightly so the full face is centered.');
  if (tips.length === 0) {
    tips.push(score >= 45 ? 'Strong composition! Ready for high-converting rescue cards.' : 'Try upper-center framing & gentle brightness boost to test a higher score.');
  }
  return tips.slice(0, 3);
}

export async function scoreImageElement(source: HTMLCanvasElement | HTMLImageElement): Promise<PawpularityResult> {
  const sess = await getPawpularitySession();
  const t0 = performance.now();
  const inputTensor = canvasToChwTensor(source);
  const out = await sess.run({ input: inputTensor });
  const logits = out.logits.data as Float32Array;
  const latencyMs = Math.round(performance.now() - t0);

  const score = Math.round(Math.min(100, Math.max(1, logits[0])) * 10) / 10;
  const attrs = ATTR_NAMES.map((name, i) => ({
    name,
    prob: sigmoid(logits[i + 1]),
    isWarning: NEGATIVE_ATTRS.has(name),
  }));
  return {
    score,
    attrs,
    tips: buildTips(attrs, score),
    latencyMs,
  };
}

function makeEnhancedCanvas(
  src: HTMLImageElement | HTMLCanvasElement,
  sx: number,
  sy: number,
  sw: number,
  sh: number,
  enhance: boolean,
): HTMLCanvasElement {
  const maxDim = 640;
  const scale = Math.min(1, maxDim / Math.max(sw, sh));
  const dw = Math.max(64, Math.round(sw * scale));
  const dh = Math.max(64, Math.round(sh * scale));
  const c = document.createElement('canvas');
  c.width = dw;
  c.height = dh;
  const ctx = c.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D unavailable');
  if (enhance) {
    ctx.filter = 'brightness(1.06) contrast(1.08) saturate(1.05)';
  }
  ctx.drawImage(src, sx, sy, sw, sh, 0, 0, dw, dh);
  ctx.filter = 'none';
  return c;
}

function findSaliencyWindow(img: HTMLImageElement, w: number, h: number): [number, number, number, number] {
  const grid = 64;
  const c = document.createElement('canvas');
  c.width = grid;
  c.height = grid;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  if (!ctx) return [Math.round(w * 0.125), Math.round(h * 0.125), Math.round(w * 0.75), Math.round(h * 0.75)];
  ctx.drawImage(img, 0, 0, grid, grid);
  const { data } = ctx.getImageData(0, 0, grid, grid);
  const gray = new Float32Array(grid * grid);
  for (let i = 0; i < grid * grid; i++) {
    gray[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
  }
  const energy = new Float32Array(grid * grid);
  for (let y = 0; y < grid; y++) {
    for (let x = 0; x < grid; x++) {
      const idx = y * grid + x;
      const gx = x > 0 ? Math.abs(gray[idx] - gray[idx - 1]) : 0;
      const gy = y > 0 ? Math.abs(gray[idx] - gray[idx - grid]) : 0;
      energy[idx] = gx + gy;
    }
  }
  const win = 48;
  let bestE = -1;
  let bx = 8;
  let by = 8;
  for (let sy = 0; sy <= grid - win; sy += 4) {
    for (let sx = 0; sx <= grid - win; sx += 4) {
      let sum = 0;
      for (let yy = sy; yy < sy + win; yy++) {
        for (let xx = sx; xx < sx + win; xx++) sum += energy[yy * grid + xx];
      }
      if (sum > bestE) {
        bestE = sum;
        bx = sx;
        by = sy;
      }
    }
  }
  return [
    Math.round((bx / grid) * w),
    Math.round((by / grid) * h),
    Math.round((win / grid) * w),
    Math.round((win / grid) * h),
  ];
}

/**
 * Deterministic 6-candidate AI Auto-Crop & Enhance loop evaluated live through ONNX.
 */
export async function runAutoCropOptimize(img: HTMLImageElement): Promise<{
  candidates: CropCandidateResult[];
  best: CropCandidateResult;
  originalScore: number;
  totalMs: number;
}> {
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  const cw = Math.round(w * 0.85);
  const ch = Math.round(h * 0.85);
  const uw = Math.round(w * 0.8);
  const uh = Math.round(h * 0.8);
  const ux = Math.round((w - uw) / 2);
  const uy = Math.round((h - uh) * 0.25);
  const [ex, ey, ew, eh] = findSaliencyWindow(img, w, h);

  const specs = [
    { id: 'original', label: 'Original', sx: 0, sy: 0, sw: w, sh: h, enh: false },
    { id: 'center_85', label: 'Center 85%', sx: Math.round((w - cw) / 2), sy: Math.round((h - ch) / 2), sw: cw, sh: ch, enh: false },
    { id: 'upper_80', label: 'Upper-Center 80%', sx: ux, sy: uy, sw: uw, sh: uh, enh: false },
    { id: 'saliency_75', label: 'Edge-Saliency 75%', sx: ex, sy: ey, sw: ew, sh: eh, enh: false },
    { id: 'enhance_only', label: 'Warm Light Boost', sx: 0, sy: 0, sw: w, sh: h, enh: true },
    { id: 'upper_80_enhanced', label: 'Upper 80% + Light', sx: ux, sy: uy, sw: uw, sh: uh, enh: true },
  ];

  const t0 = performance.now();
  const candidates: CropCandidateResult[] = [];
  let originalScore = 0;

  for (const sp of specs) {
    const c = makeEnhancedCanvas(img, sp.sx, sp.sy, sp.sw, sp.sh, sp.enh);
    const res = await scoreImageElement(c);
    if (sp.id === 'original') originalScore = res.score;
    candidates.push({
      id: sp.id,
      label: sp.label,
      dataUrl: c.toDataURL('image/jpeg', 0.9),
      score: res.score,
      deltaFromOriginal: Math.round((res.score - originalScore) * 10) / 10,
      latencyMs: res.latencyMs,
    });
  }

  let best = candidates[0];
  for (const cand of candidates) {
    if (cand.score > best.score) best = cand;
  }
  return {
    candidates,
    best,
    originalScore,
    totalMs: Math.round(performance.now() - t0),
  };
}
