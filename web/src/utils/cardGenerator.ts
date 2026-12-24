/**
 * Canvas generator for shareable "FurFund AI Pawpularity & Rescue Supporter Card".
 * Free preview includes a gentle watermark; simulated micro-donation unlocks the clean HD PNG.
 */

export async function renderSupporterCard(opts: {
  photoUrl: string;
  petName: string;
  pawpularityScore: number;
  liftDelta: number;
  pairedRescueName: string;
  donationRm: number;
  unlocked: boolean;
}): Promise<string> {
  const width = opts.unlocked ? 1080 : 720;
  const height = opts.unlocked ? 1350 : 900;
  const s = width / 720;

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas unavailable');

  // Gradient background
  const bg = ctx.createLinearGradient(0, 0, width, height);
  bg.addColorStop(0, '#0f766e');
  bg.addColorStop(0.55, '#115e59');
  bg.addColorStop(1, '#134e4a');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, width, height);

  // Decorative circles
  ctx.fillStyle = 'rgba(255,255,255,0.06)';
  ctx.beginPath();
  ctx.arc(width * 0.9, height * 0.12, 180 * s, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.arc(width * 0.08, height * 0.88, 220 * s, 0, Math.PI * 2);
  ctx.fill();

  // White inner card
  const pad = 42 * s;
  ctx.fillStyle = '#ffffff';
  roundRect(ctx, pad, pad, width - pad * 2, height - pad * 2, 28 * s);
  ctx.fill();

  // Header brand pill
  ctx.fillStyle = '#f0fdfa';
  roundRect(ctx, pad + 32 * s, pad + 28 * s, 265 * s, 38 * s, 19 * s);
  ctx.fill();
  ctx.fillStyle = '#0f766e';
  ctx.font = `700 ${15 * s}px Inter, system-ui, sans-serif`;
  ctx.fillText('FURFUND AI  •  PETFINDER.MY', pad + 52 * s, pad + 52 * s);

  // Load pet image
  const img = await loadImage(opts.photoUrl);
  const ix = pad + 32 * s;
  const iy = pad + 88 * s;
  const iw = width - pad * 2 - 64 * s;
  const ih = 470 * s;

  ctx.save();
  roundRect(ctx, ix, iy, iw, ih, 20 * s);
  ctx.clip();
  // Cover fit
  const ir = img.naturalWidth / Math.max(img.naturalHeight, 1);
  const cr = iw / ih;
  let dw = iw;
  let dh = ih;
  let dx = ix;
  let dy = iy;
  if (ir > cr) {
    dw = ih * ir;
    dx = ix - (dw - iw) / 2;
  } else {
    dh = iw / ir;
    dy = iy - (dh - ih) / 2;
  }
  ctx.drawImage(img, dx, dy, dw, dh);
  ctx.restore();

  // Score badge overlay on photo
  const bx = ix + 20 * s;
  const by = iy + ih - 86 * s;
  ctx.fillStyle = 'rgba(15, 23, 42, 0.84)';
  roundRect(ctx, bx, by, 185 * s, 68 * s, 16 * s);
  ctx.fill();
  ctx.fillStyle = '#99f6e4';
  ctx.font = `600 ${11 * s}px Inter, system-ui, sans-serif`;
  ctx.fillText('PAWPULARITY SCORE', bx + 16 * s, by + 24 * s);
  ctx.fillStyle = '#ffffff';
  ctx.font = `800 ${28 * s}px Inter, system-ui, sans-serif`;
  ctx.fillText(`${opts.pawpularityScore.toFixed(1)}`, bx + 16 * s, by + 56 * s);
  if (opts.liftDelta > 0.05) {
    ctx.fillStyle = '#fdba74';
    ctx.font = `700 ${13 * s}px Inter, system-ui, sans-serif`;
    ctx.fillText(`+${opts.liftDelta.toFixed(1)} lift`, bx + 102 * s, by + 54 * s);
  }

  // Title & Impact copy
  const ty = iy + ih + 52 * s;
  ctx.fillStyle = '#0f172a';
  ctx.font = `800 ${34 * s}px Inter, system-ui, sans-serif`;
  ctx.fillText(opts.petName || 'My Best Friend', ix, ty);

  ctx.fillStyle = '#ea580c';
  ctx.font = `700 ${16 * s}px Inter, system-ui, sans-serif`;
  ctx.fillText(`Official FurFund Rescue Supporter Card`, ix, ty + 32 * s);

  ctx.fillStyle = '#f8fafc';
  roundRect(ctx, ix, ty + 54 * s, iw, 108 * s, 16 * s);
  ctx.fill();
  ctx.strokeStyle = '#e2e8f0';
  ctx.lineWidth = 1.5 * s;
  ctx.stroke();

  ctx.fillStyle = '#475569';
  ctx.font = `500 ${14 * s}px Inter, system-ui, sans-serif`;
  ctx.fillText(`Supporting urgent rescue care for`, ix + 20 * s, ty + 88 * s);
  ctx.fillStyle = '#0f172a';
  ctx.font = `700 ${20 * s}px Inter, system-ui, sans-serif`;
  ctx.fillText(`${opts.pairedRescueName}  •  RM ${opts.donationRm} pledged (simulated)`, ix + 20 * s, ty + 118 * s);
  ctx.fillStyle = '#0f766e';
  ctx.font = `600 ${13 * s}px Inter, system-ui, sans-serif`;
  ctx.fillText(`100% browser-native AI • $0.00 inference cost`, ix + 20 * s, ty + 144 * s);

  // Watermark if locked
  if (!opts.unlocked) {
    ctx.save();
    ctx.translate(width / 2, height * 0.44);
    ctx.rotate(-0.32);
    ctx.fillStyle = 'rgba(255, 255, 255, 0.46)';
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.35)';
    ctx.lineWidth = 2 * s;
    ctx.font = `800 ${46 * s}px Inter, system-ui, sans-serif`;
    ctx.textAlign = 'center';
    ctx.fillText('PREVIEW • DONATE TO UNLOCK HD', 0, 0);
    ctx.strokeText('PREVIEW • DONATE TO UNLOCK HD', 0, 0);
    ctx.restore();
  }

  return canvas.toDataURL('image/png');
}

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = (e) => reject(e);
    img.src = url;
  });
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}
