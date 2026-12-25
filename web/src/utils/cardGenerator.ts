/**
 * Canvas generator for the shareable FurFund rescue supporter card.
 * Matches the sunlit photo-lab print aesthetic: crisp white mount, harbor ink type,
 * cobalt registration corner marks, and marigold rescue note.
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

  // Cool daylight mat backing
  ctx.fillStyle = '#F2F5F7';
  ctx.fillRect(0, 0, width, height);

  // White print sheet with crisp hairline border
  const sheetX = 36 * s;
  const sheetY = 36 * s;
  const sheetW = width - 72 * s;
  const sheetH = height - 72 * s;
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(sheetX, sheetY, sheetW, sheetH);
  ctx.strokeStyle = '#D8E0E6';
  ctx.lineWidth = 1.5 * s;
  ctx.strokeRect(sheetX, sheetY, sheetW, sheetH);

  // Top header line
  const innerX = sheetX + 36 * s;
  const innerW = sheetW - 72 * s;
  ctx.fillStyle = '#16202A';
  ctx.font = `700 ${18 * s}px "Bricolage Grotesque", system-ui, sans-serif`;
  ctx.fillText('FurFund', innerX, sheetY + 46 * s);

  ctx.fillStyle = '#526273';
  ctx.font = `500 ${13 * s}px "DM Sans", system-ui, sans-serif`;
  ctx.textAlign = 'right';
  ctx.fillText('PetFinder.my supporter print', innerX + innerW, sheetY + 45 * s);
  ctx.textAlign = 'left';

  // Load and crop photo into crisp print window
  const img = await loadImage(opts.photoUrl);
  const imgY = sheetY + 68 * s;
  const imgH = 510 * s;

  ctx.save();
  ctx.beginPath();
  ctx.rect(innerX, imgY, innerW, imgH);
  ctx.clip();
  const ir = img.naturalWidth / Math.max(img.naturalHeight, 1);
  const cr = innerW / imgH;
  let dw = innerW;
  let dh = imgH;
  let dx = innerX;
  let dy = imgY;
  if (ir > cr) {
    dw = imgH * ir;
    dx = innerX - (dw - innerW) / 2;
  } else {
    dh = innerW / ir;
    dy = imgY - (dh - imgH) / 2;
  }
  ctx.drawImage(img, dx, dy, dw, dh);
  ctx.restore();

  // Cobalt registration corner brackets inside the photograph
  const m = 14 * s;
  const bLen = 22 * s;
  ctx.strokeStyle = '#1B4FD8';
  ctx.lineWidth = 3 * s;
  // TL
  ctx.beginPath();
  ctx.moveTo(innerX + m, imgY + m + bLen);
  ctx.lineTo(innerX + m, imgY + m);
  ctx.lineTo(innerX + m + bLen, imgY + m);
  ctx.stroke();
  // TR
  ctx.beginPath();
  ctx.moveTo(innerX + innerW - m - bLen, imgY + m);
  ctx.lineTo(innerX + innerW - m, imgY + m);
  ctx.lineTo(innerX + innerW - m, imgY + m + bLen);
  ctx.stroke();
  // BL
  ctx.beginPath();
  ctx.moveTo(innerX + m, imgY + imgH - m - bLen);
  ctx.lineTo(innerX + m, imgY + imgH - m);
  ctx.lineTo(innerX + m + bLen, imgY + imgH - m);
  ctx.stroke();
  // BR
  ctx.beginPath();
  ctx.moveTo(innerX + innerW - m - bLen, imgY + imgH - m);
  ctx.lineTo(innerX + innerW - m, imgY + imgH - m);
  ctx.lineTo(innerX + innerW - m, imgY + imgH - m - bLen);
  ctx.stroke();

  // Subtle corner preview stamp if locked (never blocks the pet's face)
  if (!opts.unlocked) {
    const tagW = 148 * s;
    const tagH = 30 * s;
    ctx.fillStyle = 'rgba(22, 32, 42, 0.84)';
    ctx.fillRect(innerX + innerW - tagW - 14 * s, imgY + 14 * s, tagW, tagH);
    ctx.fillStyle = '#FFFFFF';
    ctx.font = `600 ${12 * s}px "DM Sans", system-ui, sans-serif`;
    ctx.textAlign = 'center';
    ctx.fillText('Preview copy', innerX + innerW - 14 * s - tagW / 2, imgY + 34 * s);
    ctx.textAlign = 'left';
  }

  // Title row + right-aligned appeal score
  const captionY = imgY + imgH + 54 * s;
  ctx.fillStyle = '#16202A';
  ctx.font = `700 ${36 * s}px "Bricolage Grotesque", system-ui, sans-serif`;
  ctx.fillText((opts.petName || 'My pet').slice(0, 22), innerX, captionY);

  ctx.textAlign = 'right';
  ctx.fillStyle = '#1B4FD8';
  ctx.font = `700 ${34 * s}px "Bricolage Grotesque", system-ui, sans-serif`;
  ctx.fillText(`${opts.pawpularityScore.toFixed(1)}`, innerX + innerW, captionY);
  ctx.fillStyle = '#526273';
  ctx.font = `500 ${12 * s}px "DM Sans", system-ui, sans-serif`;
  const liftLabel = opts.liftDelta > 0.05 ? `Photo score (+${opts.liftDelta.toFixed(1)} crop lift)` : 'Photo score out of 100';
  ctx.fillText(liftLabel, innerX + innerW, captionY + 22 * s);
  ctx.textAlign = 'left';

  // Horizontal hairline rule
  const ruleY = captionY + 46 * s;
  ctx.strokeStyle = '#D8E0E6';
  ctx.lineWidth = 1.5 * s;
  ctx.beginPath();
  ctx.moveTo(innerX, ruleY);
  ctx.lineTo(innerX + innerW, ruleY);
  ctx.stroke();

  // Rescue pairing block
  ctx.fillStyle = '#D97706';
  ctx.fillRect(innerX, ruleY + 22 * s, 4 * s, 54 * s);

  ctx.fillStyle = '#526273';
  ctx.font = `500 ${13 * s}px "DM Sans", system-ui, sans-serif`;
  ctx.fillText('Paired shelter pledge (sandbox test)', innerX + 18 * s, ruleY + 42 * s);

  ctx.fillStyle = '#16202A';
  ctx.font = `700 ${19 * s}px "DM Sans", system-ui, sans-serif`;
  ctx.fillText(`${opts.pairedRescueName}, RM ${opts.donationRm}`, innerX + 18 * s, ruleY + 69 * s);

  // Subtle bottom line
  ctx.fillStyle = '#526273';
  ctx.font = `400 ${12 * s}px "DM Sans", system-ui, sans-serif`;
  ctx.fillText(
    opts.unlocked ? 'Full-resolution supporter edition (1080×1350)' : 'Donate to unlock clean 1080×1350 print PNG',
    innerX,
    sheetY + sheetH - 26 * s,
  );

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
