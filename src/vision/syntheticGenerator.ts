import { applyHomographyPoint, solveHomography } from './pipelineEngine';
import type { DatasetCategory, Point2D } from './types';

export interface SyntheticPresetOptions {
  category: DatasetCategory;
  seed: number;
  width?: number;
  height?: number;
  blurSigma?: number;
  addShadow?: boolean;
  addGradient?: boolean;
  rotationDeg?: number;
  perspectiveJitter?: number;
}

export interface GeneratedTestScene {
  imageData: ImageData;
  groundTruthCorners: Point2D[];
  destinationCorners: Point2D[];
  groundTruthHomography: number[];
  label: string;
}

// Deterministic Mulberry32 PRNG
function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s += 0x6d2b79f5;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function renderCleanDocumentCanvas(
  category: DatasetCategory,
  docW: number,
  docH: number
): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = docW;
  canvas.height = docH;
  const ctx = canvas.getContext('2d')!;

  // Paper base
  ctx.fillStyle = category === 'receipts' ? '#f7f5ef' : '#f8f7f3';
  ctx.fillRect(0, 0, docW, docH);

  // Subtle border inside page
  ctx.strokeStyle = '#d1d5db';
  ctx.lineWidth = 2;
  ctx.strokeRect(10, 10, docW - 20, docH - 20);

  if (category === 'receipts') {
    ctx.fillStyle = '#111827';
    ctx.font = 'bold 18px "JetBrains Mono", monospace';
    ctx.fillText('METRO GROCERY #408', 22, 42);
    ctx.font = '12px "JetBrains Mono", monospace';
    ctx.fillStyle = '#374151';
    ctx.fillText('2026-12-11  19:42:10  REG 04', 22, 64);

    ctx.strokeStyle = '#6b7280';
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(20, 78);
    ctx.lineTo(docW - 20, 78);
    ctx.stroke();
    ctx.setLineDash([]);

    const items = [
      ['ORGANIC ESPRESSO BEANS', '$14.50'],
      ['SOURDOUGH BOULE', '$6.25'],
      ['OLIVE OIL EXTRA VIRGIN', '$18.90'],
      ['SPARKLING MINERAL 6PK', '$7.40'],
      ['HEIRLOOM TOMATOES', '$4.80'],
      ['AGED PARMIGIANO 200G', '$11.60'],
      ['VALENCIA ORANGES 2LB', '$5.30'],
    ];
    let y = 108;
    ctx.fillStyle = '#111827';
    for (const [name, price] of items) {
      ctx.fillText(name, 22, y);
      ctx.fillText(price, docW - 76, y);
      y += 28;
    }
    ctx.fillRect(22, y + 6, docW - 44, 2);
    ctx.font = 'bold 16px "JetBrains Mono", monospace';
    ctx.fillText('TOTAL DUE', 22, y + 34);
    ctx.fillText('$68.75', docW - 84, y + 34);

    // Thermal barcode
    for (let x = 32; x < docW - 32; x += 5) {
      ctx.fillStyle = x % 15 === 0 ? '#111827' : '#1f2937';
      ctx.fillRect(x, docH - 74, x % 10 === 0 ? 3 : 1.5, 42);
    }
    return canvas;
  }

  // Standard A4 / Technical / Contract sheet
  ctx.fillStyle = '#1e293b';
  ctx.fillRect(24, 24, docW - 48, 44);
  ctx.fillStyle = '#f8fafc';
  ctx.font = 'bold 16px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('TECHNICAL SPECIFICATION  //  STAGE 1', 36, 52);

  ctx.fillStyle = '#0f172a';
  ctx.font = 'bold 13px "DM Sans", sans-serif';
  ctx.fillText('1. Projective Rectification & Adaptive Thresholding', 26, 94);

  const lines = [
    'All geometric corner estimates undergo clockwise topological validation',
    'prior to solving the 8-DOF planar homography via Direct Linear Transform.',
    'Illumination gradients and directional cast shadows are normalized via',
    'morphological background envelope estimation before Sauvola thresholding.',
    'Integral-image summed area tables guarantee O(W*H) runtime complexity',
    'independent of local window diameter across 300 DPI A4/Letter captures.',
    'Verification tolerance: corner error < 3.0 px, reprojection < 2.0 px.',
  ];

  ctx.fillStyle = '#1e293b';
  ctx.font = '11px "DM Sans", sans-serif';
  let y = 122;
  for (let block = 0; block < 2; block++) {
    for (const line of lines) {
      ctx.fillText(line, 26, y);
      y += 21;
    }
    // Structured table block between paragraphs
    if (block === 0) {
      y += 8;
      ctx.strokeStyle = '#334155';
      ctx.lineWidth = 1;
      ctx.strokeRect(26, y, docW - 52, 74);
      ctx.fillStyle = '#e2e8f0';
      ctx.fillRect(27, y + 1, docW - 54, 22);
      ctx.fillStyle = '#0f172a';
      ctx.font = 'bold 10px "JetBrains Mono", monospace';
      ctx.fillText('FORMAT           300 DPI SIZE        ASPECT', 34, y + 16);
      ctx.font = '10px "JetBrains Mono", monospace';
      ctx.fillText('A4 PORTRAIT      2480 x 3508 px      0.7070', 34, y + 40);
      ctx.fillText('LETTER PORTRAIT  2550 x 3300 px      0.7727', 34, y + 60);
      y += 96;
      ctx.font = '11px "DM Sans", sans-serif';
    }
  }

  // Wrinkled crease shading lines if category === 'wrinkled_pages'
  if (category === 'wrinkled_pages') {
    const grad = ctx.createLinearGradient(0, docH * 0.35, docW, docH * 0.55);
    grad.addColorStop(0, 'rgba(15,23,42,0.0)');
    grad.addColorStop(0.48, 'rgba(15,23,42,0.18)');
    grad.addColorStop(0.52, 'rgba(255,255,255,0.22)');
    grad.addColorStop(1, 'rgba(15,23,42,0.0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, docW, docH);
  }

  // Footer signature & barcode
  ctx.strokeStyle = '#334155';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(26, docH - 64, 130, 34);
  for (let x = 34; x < 146; x += 5) {
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(x, docH - 58, x % 10 === 0 ? 2.5 : 1, 22);
  }
  ctx.fillStyle = '#475569';
  ctx.font = '10px "JetBrains Mono", monospace';
  ctx.fillText('VERIFIED OFFLINE PIPELINE', docW - 185, docH - 42);

  return canvas;
}

export function generateSyntheticScene(opts: SyntheticPresetOptions): GeneratedTestScene {
  const rng = createRng(opts.seed);
  const w = opts.width ?? 760;
  const h = opts.height ?? 560;

  const isReceipt = opts.category === 'receipts';
  const docW = isReceipt ? 240 : 340;
  const docH = isReceipt ? 460 : 481; // A4 ratio ~ 1:1.414

  const docCanvas = renderCleanDocumentCanvas(opts.category, docW, docH);
  const docCtx = docCanvas.getContext('2d')!;
  const docData = docCtx.getImageData(0, 0, docW, docH);

  const destinationCorners: Point2D[] = [
    { x: 0, y: 0 },
    { x: docW - 1, y: 0 },
    { x: docW - 1, y: docH - 1 },
    { x: 0, y: docH - 1 },
  ];

  const maxRot =
    opts.rotationDeg ??
    (opts.category === 'angled_captures' ? 24 : 14);
  const jitterRatio =
    opts.perspectiveJitter ??
    (opts.category === 'angled_captures' ? 0.09 : 0.045);

  const angleRad = ((rng() * 2 - 1) * maxRot * Math.PI) / 180;
  const cosA = Math.cos(angleRad);
  const sinA = Math.sin(angleRad);

  const fitScale = Math.min((0.72 * w) / docW, (0.76 * h) / docH);
  const cx = w * 0.5;
  const cy = h * 0.5;

  const localPts: Point2D[] = [
    { x: -0.5 * docW * fitScale, y: -0.5 * docH * fitScale },
    { x: 0.5 * docW * fitScale, y: -0.5 * docH * fitScale },
    { x: 0.5 * docW * fitScale, y: 0.5 * docH * fitScale },
    { x: -0.5 * docW * fitScale, y: 0.5 * docH * fitScale },
  ];

  const groundTruthCorners: Point2D[] = localPts.map((lp) => {
    const rx = lp.x * cosA - lp.y * sinA;
    const ry = lp.x * sinA + lp.y * cosA;
    const jx = (rng() * 2 - 1) * jitterRatio * docW * fitScale;
    const jy = (rng() * 2 - 1) * jitterRatio * docH * fitScale;
    return {
      x: cx + rx + jx,
      y: cy + ry + jy,
    };
  });

  // Inverse homography: scene -> document (for fast backward warping onto desk scene)
  const { H: groundTruthHomography } = solveHomography(
    groundTruthCorners,
    destinationCorners
  );

  // Render dark desk surface with subtle wood/slate grain
  const sceneCanvas = document.createElement('canvas');
  sceneCanvas.width = w;
  sceneCanvas.height = h;
  const sCtx = sceneCanvas.getContext('2d')!;
  sCtx.fillStyle = '#1e242c';
  sCtx.fillRect(0, 0, w, h);

  const sceneImg = sCtx.getImageData(0, 0, w, h);
  const sd = sceneImg.data;
  const dd = docData.data;

  // Compute bounding box of projected quad
  const minX = Math.max(0, Math.floor(Math.min(...groundTruthCorners.map((p) => p.x))) - 1);
  const maxX = Math.min(w - 1, Math.ceil(Math.max(...groundTruthCorners.map((p) => p.x))) + 1);
  const minY = Math.max(0, Math.floor(Math.min(...groundTruthCorners.map((p) => p.y))) - 1);
  const maxY = Math.min(h - 1, Math.ceil(Math.max(...groundTruthCorners.map((p) => p.y))) + 1);

  for (let y = minY; y <= maxY; y++) {
    for (let x = minX; x <= maxX; x++) {
      const uv = applyHomographyPoint(groundTruthHomography, { x, y });
      if (uv.x >= 0 && uv.x < docW - 1 && uv.y >= 0 && uv.y < docH - 1) {
        const x0 = Math.floor(uv.x);
        const y0 = Math.floor(uv.y);
        const fx = uv.x - x0;
        const fy = uv.y - y0;

        const i00 = (y0 * docW + x0) * 4;
        const i10 = (y0 * docW + x0 + 1) * 4;
        const i01 = ((y0 + 1) * docW + x0) * 4;
        const i11 = ((y0 + 1) * docW + x0 + 1) * 4;

        const w00 = (1 - fx) * (1 - fy);
        const w10 = fx * (1 - fy);
        const w01 = (1 - fx) * fy;
        const w11 = fx * fy;

        const di = (y * w + x) * 4;
        sd[di] = (dd[i00] * w00 + dd[i10] * w10 + dd[i01] * w01 + dd[i11] * w11) | 0;
        sd[di + 1] = (dd[i00 + 1] * w00 + dd[i10 + 1] * w10 + dd[i01 + 1] * w01 + dd[i11 + 1] * w11) | 0;
        sd[di + 2] = (dd[i00 + 2] * w00 + dd[i10 + 2] * w10 + dd[i01 + 2] * w01 + dd[i11 + 2] * w11) | 0;
        sd[di + 3] = 255;
      }
    }
  }

  // Apply realistic lighting gradient & cast shadow mask
  const useGrad = opts.addGradient ?? true;
  const useShadow = opts.addShadow ?? (opts.category === 'shadows' || opts.category === 'low_light');
  const lowLightScale = opts.category === 'low_light' ? 0.62 : 1.0;

  if (useGrad || useShadow || lowLightScale < 1) {
    const shX = w * (0.58 + (rng() - 0.5) * 0.14);
    const shY = h * (0.55 + (rng() - 0.5) * 0.14);
    const shRx = w * 0.28;
    const shRy = h * 0.34;

    for (let y = 0; y < h; y++) {
      const ny = y / h;
      for (let x = 0; x < w; x++) {
        const nx = x / w;
        let gain = lowLightScale;
        if (useGrad) {
          gain *= 0.74 + 0.32 * (1 - 0.65 * nx - 0.35 * ny);
        }
        if (useShadow) {
          const dist = Math.hypot((x - shX) / shRx, (y - shY) / shRy);
          const shadow = 0.56 + 0.44 * (1 / (1 + Math.exp(-4.5 * (dist - 0.85))));
          gain *= shadow;
        }
        const di = (y * w + x) * 4;
        sd[di] = Math.min(255, Math.max(0, (sd[di] * gain) | 0));
        sd[di + 1] = Math.min(255, Math.max(0, (sd[di + 1] * gain) | 0));
        sd[di + 2] = Math.min(255, Math.max(0, (sd[di + 2] * gain) | 0));
      }
    }
  }

  sCtx.putImageData(sceneImg, 0, 0);

  // Optional Gaussian blur (for testing BlurDetector rejection)
  if ((opts.blurSigma ?? 0) > 0) {
    const blurCanvas = document.createElement('canvas');
    blurCanvas.width = w;
    blurCanvas.height = h;
    const bCtx = blurCanvas.getContext('2d')!;
    bCtx.filter = `blur(${opts.blurSigma}px)`;
    bCtx.drawImage(sceneCanvas, 0, 0);
    return {
      imageData: bCtx.getImageData(0, 0, w, h),
      groundTruthCorners,
      destinationCorners,
      groundTruthHomography,
      label: `${opts.category} (seed ${opts.seed})`,
    };
  }

  return {
    imageData: sCtx.getImageData(0, 0, w, h),
    groundTruthCorners,
    destinationCorners,
    groundTruthHomography,
    label: `${opts.category} (seed ${opts.seed})`,
  };
}
