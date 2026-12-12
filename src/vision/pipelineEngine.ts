import type {
  PageFormat,
  PipelineParams,
  Point2D,
  StageDiagnostics,
} from './types';

function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : v | 0;
}

function toGrayscaleBuffer(img: ImageData): Uint8Array {
  const n = img.width * img.height;
  const gray = new Uint8Array(n);
  const d = img.data;
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    gray[i] = (0.299 * d[j] + 0.587 * d[j + 1] + 0.114 * d[j + 2]) | 0;
  }
  return gray;
}

function grayBufferToImageData(gray: Uint8Array, w: number, h: number): ImageData {
  const out = new ImageData(w, h);
  const d = out.data;
  for (let i = 0, j = 0; i < gray.length; i++, j += 4) {
    const v = gray[i];
    d[j] = v;
    d[j + 1] = v;
    d[j + 2] = v;
    d[j + 3] = 255;
  }
  return out;
}

// Stage 1.1: Variance of discrete 3x3 Laplacian
export function computeLaplacianAndVariance(
  gray: Uint8Array,
  w: number,
  h: number
): { variance: number; visual: ImageData } {
  const lap = new Float32Array(w * h);
  let sum = 0;
  let sqSum = 0;
  let count = 0;

  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const idx = row + x;
      const val =
        gray[idx - w] +
        gray[idx + w] +
        gray[idx - 1] +
        gray[idx + 1] -
        4 * gray[idx];
      lap[idx] = val;
      sum += val;
      sqSum += val * val;
      count++;
    }
  }

  const mean = count > 0 ? sum / count : 0;
  const variance = count > 0 ? Math.max(0, sqSum / count - mean * mean) : 0;

  const visual = new ImageData(w, h);
  const vd = visual.data;
  for (let i = 0, j = 0; i < lap.length; i++, j += 4) {
    const mag = clampByte(Math.abs(lap[i]) * 2.2);
    vd[j] = mag;
    vd[j + 1] = mag;
    vd[j + 2] = mag;
    vd[j + 3] = 255;
  }
  return { variance, visual };
}

// 5x5 Gaussian Blur (sigma ~ 1.4)
function gaussianBlur5x5(gray: Uint8Array, w: number, h: number): Uint8Array {
  const kernel = [2, 4, 5, 4, 2, 4, 9, 12, 9, 4, 5, 12, 15, 12, 5, 4, 9, 12, 9, 4, 2, 4, 5, 4, 2];
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let acc = 0;
      let kIdx = 0;
      for (let ky = -2; ky <= 2; ky++) {
        const sy = Math.min(h - 1, Math.max(0, y + ky));
        const row = sy * w;
        for (let kx = -2; kx <= 2; kx++) {
          const sx = Math.min(w - 1, Math.max(0, x + kx));
          acc += gray[row + sx] * kernel[kIdx++];
        }
      }
      out[y * w + x] = (acc / 159) | 0;
    }
  }
  return out;
}

// Sobel + Non-Maximum Suppression + Hysteresis Canny
function cannyEdges(
  gray: Uint8Array,
  w: number,
  h: number,
  lowThresh: number,
  highThresh: number
): Uint8Array {
  const mag = new Float32Array(w * h);
  const dir = new Uint8Array(w * h);

  for (let y = 1; y < h - 1; y++) {
    const r0 = (y - 1) * w;
    const r1 = y * w;
    const r2 = (y + 1) * w;
    for (let x = 1; x < w - 1; x++) {
      const gx =
        -gray[r0 + x - 1] +
        gray[r0 + x + 1] -
        2 * gray[r1 + x - 1] +
        2 * gray[r1 + x + 1] -
        gray[r2 + x - 1] +
        gray[r2 + x + 1];
      const gy =
        -gray[r0 + x - 1] -
        2 * gray[r0 + x] -
        gray[r0 + x + 1] +
        gray[r2 + x - 1] +
        2 * gray[r2 + x] +
        gray[r2 + x + 1];

      const idx = r1 + x;
      mag[idx] = Math.hypot(gx, gy);

      let angle = (Math.atan2(gy, gx) * 180) / Math.PI;
      if (angle < 0) angle += 180;
      if (angle < 22.5 || angle >= 157.5) dir[idx] = 0;
      else if (angle < 67.5) dir[idx] = 1;
      else if (angle < 112.5) dir[idx] = 2;
      else dir[idx] = 3;
    }
  }

  const edges = new Uint8Array(w * h);
  const stack: number[] = [];

  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      const m = mag[idx];
      if (m < lowThresh) continue;

      let m1 = 0;
      let m2 = 0;
      const d = dir[idx];
      if (d === 0) {
        m1 = mag[idx - 1];
        m2 = mag[idx + 1];
      } else if (d === 1) {
        m1 = mag[idx - w + 1];
        m2 = mag[idx + w - 1];
      } else if (d === 2) {
        m1 = mag[idx - w];
        m2 = mag[idx + w];
      } else {
        m1 = mag[idx - w - 1];
        m2 = mag[idx + w + 1];
      }

      if (m >= m1 && m >= m2) {
        if (m >= highThresh) {
          edges[idx] = 255;
          stack.push(idx);
        } else {
          edges[idx] = 128; // weak edge
        }
      }
    }
  }

  // Hysteresis connectivity
  while (stack.length > 0) {
    const idx = stack.pop()!;
    const y = (idx / w) | 0;
    const x = idx % w;
    for (let dy = -1; dy <= 1; dy++) {
      const ny = y + dy;
      if (ny <= 0 || ny >= h - 1) continue;
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        const nIdx = ny * w + (x + dx);
        if (edges[nIdx] === 128) {
          edges[nIdx] = 255;
          stack.push(nIdx);
        }
      }
    }
  }

  for (let i = 0; i < edges.length; i++) {
    if (edges[i] !== 255) edges[i] = 0;
  }
  return edges;
}

function morphDilateSeparable(buf: Uint8Array, w: number, h: number, radius: number): Uint8Array {
  const horiz = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let maxVal = 0;
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(w - 1, x + radius);
      for (let k = x0; k <= x1; k++) {
        const v = buf[row + k];
        if (v > maxVal) maxVal = v;
      }
      horiz[row + x] = maxVal;
    }
  }
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(h - 1, y + radius);
    for (let x = 0; x < w; x++) {
      let maxVal = 0;
      for (let k = y0; k <= y1; k++) {
        const v = horiz[k * w + x];
        if (v > maxVal) maxVal = v;
      }
      out[y * w + x] = maxVal;
    }
  }
  return out;
}

function morphErodeSeparable(buf: Uint8Array, w: number, h: number, radius: number): Uint8Array {
  const horiz = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let minVal = 255;
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(w - 1, x + radius);
      for (let k = x0; k <= x1; k++) {
        const v = buf[row + k];
        if (v < minVal) minVal = v;
      }
      horiz[row + x] = minVal;
    }
  }
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(h - 1, y + radius);
    for (let x = 0; x < w; x++) {
      let minVal = 255;
      for (let k = y0; k <= y1; k++) {
        const v = horiz[k * w + x];
        if (v < minVal) minVal = v;
      }
      out[y * w + x] = minVal;
    }
  }
  return out;
}

function morphClose(buf: Uint8Array, w: number, h: number, radius: number, iterations: number): Uint8Array {
  let cur = buf;
  for (let i = 0; i < iterations; i++) {
    cur = morphDilateSeparable(cur, w, h, radius);
  }
  for (let i = 0; i < iterations; i++) {
    cur = morphErodeSeparable(cur, w, h, radius);
  }
  return cur;
}

// Moore-Neighbor outer contour tracing on binary mask
function extractExternalContours(binary: Uint8Array, w: number, h: number): Point2D[][] {
  const visited = new Uint8Array(w * h);
  const contours: Point2D[][] = [];
  // 8-neighbors clockwise starting from West
  const dx = [-1, -1, 0, 1, 1, 1, 0, -1];
  const dy = [0, -1, -1, -1, 0, 1, 1, 1];

  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      if (binary[idx] === 255 && binary[idx - 1] === 0 && visited[idx] === 0) {
        const contour: Point2D[] = [];
        let cx = x;
        let cy = y;
        let backDir = 0;
        let steps = 0;
        const maxSteps = w * h;

        do {
          contour.push({ x: cx, y: cy });
          visited[cy * w + cx] = 1;

          let found = false;
          for (let i = 0; i < 8; i++) {
            const dir = (backDir + i) % 8;
            const nx = cx + dx[dir];
            const ny = cy + dy[dir];
            if (nx >= 0 && nx < w && ny >= 0 && ny < h && binary[ny * w + nx] === 255) {
              cx = nx;
              cy = ny;
              backDir = (dir + 5) % 8;
              found = true;
              break;
            }
          }
          if (!found) break;
          steps++;
        } while ((cx !== x || cy !== y) && steps < maxSteps);

        if (contour.length >= 16) {
          contours.push(contour);
        }
      }
    }
  }
  return contours;
}

function polygonPerimeter(pts: Point2D[]): number {
  let len = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    len += Math.hypot(b.x - a.x, b.y - a.y);
  }
  return len;
}

function signedArea(pts: Point2D[]): number {
  let area = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    area += a.x * b.y - b.x * a.y;
  }
  return 0.5 * area;
}

function perpendicularDistance(p: Point2D, a: Point2D, b: Point2D): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-9) return Math.hypot(p.x - a.x, p.y - a.y);
  return Math.abs(dy * p.x - dx * p.y + b.x * a.y - b.y * a.x) / Math.sqrt(lenSq);
}

function rdpOpen(pts: Point2D[], start: number, end: number, eps: number): Point2D[] {
  let maxDist = 0;
  let index = -1;
  for (let i = start + 1; i < end; i++) {
    const d = perpendicularDistance(pts[i], pts[start], pts[end]);
    if (d > maxDist) {
      maxDist = d;
      index = i;
    }
  }
  if (maxDist > eps && index !== -1) {
    const left = rdpOpen(pts, start, index, eps);
    const right = rdpOpen(pts, index, end, eps);
    return [...left.slice(0, -1), ...right];
  }
  return [pts[start], pts[end]];
}

// Closed-contour Ramer-Douglas-Peucker approximation (approxPolyDP equivalent)
function approxPolyDPClosed(contour: Point2D[], epsilon: number): Point2D[] {
  if (contour.length < 4) return contour;
  // Split at the two antipodal points from index 0
  let farIdx = 0;
  let maxD = -1;
  for (let i = 1; i < contour.length; i++) {
    const d = Math.hypot(contour[i].x - contour[0].x, contour[i].y - contour[0].y);
    if (d > maxD) {
      maxD = d;
      farIdx = i;
    }
  }
  const part1 = rdpOpen(contour, 0, farIdx, epsilon);
  const part2Pts = [...contour.slice(farIdx), contour[0]];
  const part2 = rdpOpen(part2Pts, 0, part2Pts.length - 1, epsilon);
  const merged = [...part1.slice(0, -1), ...part2.slice(0, -1)];
  return merged;
}

function isConvexQuad(quad: Point2D[]): boolean {
  if (quad.length !== 4) return false;
  let pos = 0;
  let neg = 0;
  for (let i = 0; i < 4; i++) {
    const a = quad[i];
    const b = quad[(i + 1) % 4];
    const c = quad[(i + 2) % 4];
    const z = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    if (Math.abs(z) <= 1e-3) return false;
    if (z > 0) pos++;
    else neg++;
  }
  return pos === 4 || neg === 4;
}

// Stage 1.3: Order corners strictly clockwise [TL, TR, BR, BL]
export function orderCornersClockwise(pts: Point2D[]): Point2D[] {
  if (pts.length !== 4) {
    throw new Error('Expected exactly 4 corner points');
  }
  for (let i = 0; i < 4; i++) {
    for (let j = i + 1; j < 4; j++) {
      if (Math.hypot(pts[i].x - pts[j].x, pts[i].y - pts[j].y) < 1e-1) {
        throw new Error('Duplicate corner points detected');
      }
    }
  }
  const cx = (pts[0].x + pts[1].x + pts[2].x + pts[3].x) / 4;
  const cy = (pts[0].y + pts[1].y + pts[2].y + pts[3].y) / 4;

  const cyclic = [...pts].sort(
    (a, b) => Math.atan2(a.y - cy, a.x - cx) - Math.atan2(b.y - cy, b.x - cx)
  );
  if (!isConvexQuad(cyclic)) {
    throw new Error('Corners do not form a convex quadrilateral');
  }
  if (signedArea(cyclic) <= 0) {
    cyclic.reverse();
  }
  let tlIdx = 0;
  let minSum = Infinity;
  for (let i = 0; i < 4; i++) {
    const s = cyclic[i].x + cyclic[i].y;
    if (s < minSum) {
      minSum = s;
      tlIdx = i;
    }
  }
  return [
    cyclic[tlIdx],
    cyclic[(tlIdx + 1) % 4],
    cyclic[(tlIdx + 2) % 4],
    cyclic[(tlIdx + 3) % 4],
  ];
}

// Stage 1.5: PageSizeEstimator
export function estimatePageFormat(
  corners: Point2D[],
  forced: 'AUTO' | PageFormat
): {
  format: PageFormat;
  canonical300: { width: number; height: number };
  previewSize: { width: number; height: number };
} {
  const topW = Math.hypot(corners[1].x - corners[0].x, corners[1].y - corners[0].y);
  const botW = Math.hypot(corners[2].x - corners[3].x, corners[2].y - corners[3].y);
  const rightH = Math.hypot(corners[2].x - corners[1].x, corners[2].y - corners[1].y);
  const leftH = Math.hypot(corners[3].x - corners[0].x, corners[3].y - corners[0].y);
  const aspect = Math.max(1, 0.5 * (topW + botW)) / Math.max(1, 0.5 * (leftH + rightH));

  let format: PageFormat = 'UNKNOWN';
  if (forced !== 'AUTO') {
    format = forced;
  } else {
    const candidates: Array<{ fmt: PageFormat; ratio: number }> = [
      { fmt: 'A4_PORTRAIT', ratio: 2480 / 3508 },
      { fmt: 'A4_LANDSCAPE', ratio: 3508 / 2480 },
      { fmt: 'LETTER_PORTRAIT', ratio: 2550 / 3300 },
      { fmt: 'LETTER_LANDSCAPE', ratio: 3300 / 2550 },
    ];
    let bestErr = Infinity;
    for (const c of candidates) {
      const err = Math.abs(aspect - c.ratio) / c.ratio;
      if (err < bestErr) {
        bestErr = err;
        format = c.fmt;
      }
    }
    if (bestErr > 0.14) {
      format = 'UNKNOWN';
    }
  }

  let canonical300 = { width: 2480, height: 3508 };
  if (format === 'A4_PORTRAIT') canonical300 = { width: 2480, height: 3508 };
  else if (format === 'A4_LANDSCAPE') canonical300 = { width: 3508, height: 2480 };
  else if (format === 'LETTER_PORTRAIT') canonical300 = { width: 2550, height: 3300 };
  else if (format === 'LETTER_LANDSCAPE') canonical300 = { width: 3300, height: 2550 };
  else {
    canonical300 =
      aspect <= 1
        ? { width: 1600, height: Math.round(1600 / aspect) }
        : { width: Math.round(1600 * aspect), height: 1600 };
  }

  const maxPreviewEdge = 640;
  const scale = maxPreviewEdge / Math.max(canonical300.width, canonical300.height);
  const previewSize = {
    width: Math.max(120, Math.round(canonical300.width * scale)),
    height: Math.max(120, Math.round(canonical300.height * scale)),
  };

  return { format, canonical300, previewSize };
}

// Stage 1.4: 8-DOF Homography Solver (Gaussian-Jordan elimination) + validation
export function solveHomography(
  src: Point2D[],
  dst: Point2D[]
): { H: number[]; det: number } {
  // Check collinearity
  for (let i = 0; i < 4; i++) {
    for (let j = i + 1; j < 4; j++) {
      for (let k = j + 1; k < 4; k++) {
        const area2 = Math.abs(
          (src[j].x - src[i].x) * (src[k].y - src[i].y) -
            (src[j].y - src[i].y) * (src[k].x - src[i].x)
        );
        if (area2 < 1e-2) {
          throw new Error('Collinear source corners cannot define a homography');
        }
      }
    }
  }

  const A: number[][] = [];
  const b: number[] = [];
  for (let i = 0; i < 4; i++) {
    const x = src[i].x;
    const y = src[i].y;
    const u = dst[i].x;
    const v = dst[i].y;
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }

  // Augment [A | b]
  const M = A.map((row, idx) => [...row, b[idx]]);
  for (let col = 0; col < 8; col++) {
    let pivot = col;
    for (let r = col + 1; r < 8; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-10) {
      throw new Error('Singular homography system');
    }
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const div = M[col][col];
    for (let c = col; c < 9; c++) M[col][c] /= div;
    for (let r = 0; r < 8; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let c = col; c < 9; c++) M[r][c] -= factor * M[col][c];
    }
  }

  const h = M.map((row) => row[8]);
  const H = [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];

  const det =
    H[0] * (H[4] * H[8] - H[5] * H[7]) -
    H[1] * (H[3] * H[8] - H[5] * H[6]) +
    H[2] * (H[3] * H[7] - H[4] * H[6]);

  if (!Number.isFinite(det) || Math.abs(det) < 1e-8) {
    throw new Error('Computed homography matrix is singular');
  }

  return { H, det };
}

function invert3x3(m: number[]): number[] {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) throw new Error('Matrix is non-invertible');
  const invDet = 1 / det;
  return [A * invDet, D * invDet, G * invDet, B * invDet, E * invDet, H * invDet, C * invDet, F * invDet, I * invDet];
}

export function applyHomographyPoint(H: number[], p: Point2D): Point2D {
  const w = H[6] * p.x + H[7] * p.y + H[8];
  return {
    x: (H[0] * p.x + H[1] * p.y + H[2]) / w,
    y: (H[3] * p.x + H[4] * p.y + H[5]) / w,
  };
}

function warpPerspectiveBilinear(
  src: ImageData,
  H: number[],
  dstW: number,
  dstH: number
): ImageData {
  const Hinv = invert3x3(H);
  const out = new ImageData(dstW, dstH);
  const sd = src.data;
  const dd = out.data;
  const sw = src.width;
  const sh = src.height;

  for (let y = 0; y < dstH; y++) {
    for (let x = 0; x < dstW; x++) {
      const denom = Hinv[6] * x + Hinv[7] * y + Hinv[8];
      const sx = (Hinv[0] * x + Hinv[1] * y + Hinv[2]) / denom;
      const sy = (Hinv[3] * x + Hinv[4] * y + Hinv[5]) / denom;

      const cx = Math.min(sw - 1, Math.max(0, sx));
      const cy = Math.min(sh - 1, Math.max(0, sy));
      const x0 = Math.floor(cx);
      const y0 = Math.floor(cy);
      const x1 = Math.min(sw - 1, x0 + 1);
      const y1 = Math.min(sh - 1, y0 + 1);
      const fx = cx - x0;
      const fy = cy - y0;

      const i00 = (y0 * sw + x0) * 4;
      const i10 = (y0 * sw + x1) * 4;
      const i01 = (y1 * sw + x0) * 4;
      const i11 = (y1 * sw + x1) * 4;

      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const di = (y * dstW + x) * 4;
      dd[di] = (sd[i00] * w00 + sd[i10] * w10 + sd[i01] * w01 + sd[i11] * w11) | 0;
      dd[di + 1] = (sd[i00 + 1] * w00 + sd[i10 + 1] * w10 + sd[i01 + 1] * w01 + sd[i11 + 1] * w11) | 0;
      dd[di + 2] = (sd[i00 + 2] * w00 + sd[i10 + 2] * w10 + sd[i01 + 2] * w01 + sd[i11 + 2] * w11) | 0;
      dd[di + 3] = 255;
    }
  }
  return out;
}

// Stage 1.6: Morphological background estimation + division illumination correction
function correctIllumination(warped: ImageData, radius: number): { grayNorm: Uint8Array; visual: ImageData } {
  const w = warped.width;
  const h = warped.height;
  const gray = toGrayscaleBuffer(warped);

  // Morphological closing (dilate then erode) erases thin dark ink while tracking smooth lighting
  const dilated = morphDilateSeparable(gray, w, h, radius);
  const bg = morphErodeSeparable(dilated, w, h, radius);

  // Smooth residual blockiness via integral box blur
  const smoothRadius = Math.max(5, Math.floor(radius * 0.6));
  const integral = new Float64Array((w + 1) * (h + 1));
  for (let y = 0; y < h; y++) {
    let rowSum = 0;
    for (let x = 0; x < w; x++) {
      rowSum += bg[y * w + x];
      integral[(y + 1) * (w + 1) + (x + 1)] = integral[y * (w + 1) + (x + 1)] + rowSum;
    }
  }

  const ratio = new Float32Array(w * h);
  let minVal = Infinity;
  let maxVal = -Infinity;

  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - smoothRadius);
    const y1 = Math.min(h - 1, y + smoothRadius);
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - smoothRadius);
      const x1 = Math.min(w - 1, x + smoothRadius);
      const area = (y1 - y0 + 1) * (x1 - x0 + 1);
      const sum =
        integral[(y1 + 1) * (w + 1) + (x1 + 1)] -
        integral[y0 * (w + 1) + (x1 + 1)] -
        integral[(y1 + 1) * (w + 1) + x0] +
        integral[y0 * (w + 1) + x0];
      const bgVal = Math.max(18, sum / area);
      const val = (gray[y * w + x] / bgVal) * 255.0;
      ratio[y * w + x] = val;
      if (val < minVal) minVal = val;
      if (val > maxVal) maxVal = val;
    }
  }

  const span = Math.max(1e-3, maxVal - minVal);
  const norm = new Uint8Array(w * h);
  for (let i = 0; i < ratio.length; i++) {
    norm[i] = clampByte(((ratio[i] - minVal) / span) * 255.0);
  }

  return { grayNorm: norm, visual: grayBufferToImageData(norm, w, h) };
}

// Stage 1.7: O(W*H) Integral-Image Sauvola & Niblack Adaptive Binarization
function adaptiveBinarize(
  gray: Uint8Array,
  w: number,
  h: number,
  windowSize: number,
  k: number,
  R: number,
  method: 'SAUVOLA' | 'NIBLACK'
): ImageData {
  const stride = w + 1;
  const intSum = new Float64Array(stride * (h + 1));
  const intSq = new Float64Array(stride * (h + 1));

  for (let y = 0; y < h; y++) {
    let rowSum = 0;
    let rowSq = 0;
    for (let x = 0; x < w; x++) {
      const v = gray[y * w + x];
      rowSum += v;
      rowSq += v * v;
      const idx = (y + 1) * stride + (x + 1);
      const prevIdx = y * stride + (x + 1);
      intSum[idx] = intSum[prevIdx] + rowSum;
      intSq[idx] = intSq[prevIdx] + rowSq;
    }
  }

  const rad = Math.max(1, (windowSize | 0) >> 1);
  const out = new Uint8Array(w * h);

  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - rad);
    const y1 = Math.min(h - 1, y + rad);
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - rad);
      const x1 = Math.min(w - 1, x + rad);
      const area = (y1 - y0 + 1) * (x1 - x0 + 1);

      const s =
        intSum[(y1 + 1) * stride + (x1 + 1)] -
        intSum[y0 * stride + (x1 + 1)] -
        intSum[(y1 + 1) * stride + x0] +
        intSum[y0 * stride + x0];

      const sq =
        intSq[(y1 + 1) * stride + (x1 + 1)] -
        intSq[y0 * stride + (x1 + 1)] -
        intSq[(y1 + 1) * stride + x0] +
        intSq[y0 * stride + x0];

      const mean = s / area;
      const variance = Math.max(0, sq / area - mean * mean);
      const std = Math.sqrt(variance);

      const threshold =
        method === 'SAUVOLA'
          ? mean * (1.0 + k * (std / R - 1.0))
          : mean + k * std;

      const idx = y * w + x;
      out[idx] = gray[idx] > threshold ? 255 : 0;
    }
  }

  return grayBufferToImageData(out, w, h);
}

export function runDocumentPipeline(
  input: ImageData,
  params: PipelineParams
): StageDiagnostics {
  const tStart = performance.now();
  const w = input.width;
  const h = input.height;
  const gray = toGrayscaleBuffer(input);

  // Stage 1.1: Blur Detection
  const t0 = performance.now();
  const { variance: blurScore, visual: laplacianImage } = computeLaplacianAndVariance(gray, w, h);
  const frameQuality = blurScore >= params.blurThreshold ? 'ACCEPTED' : 'TOO_BLURRY';
  const tBlur = performance.now() - t0;

  // Stage 1.2: Page Boundary Detection
  const t1 = performance.now();
  const blurred = gaussianBlur5x5(gray, w, h);
  const edges = cannyEdges(blurred, w, h, params.cannyLow, params.cannyHigh);
  const closed = morphClose(edges, w, h, 2, 2);
  const cannyMorphImage = grayBufferToImageData(closed, w, h);

  if (params.enforceBlurCheck && frameQuality === 'TOO_BLURRY') {
    const tTotal = performance.now() - tStart;
    return {
      success: false,
      error: `Frame rejected by BlurDetector: sharpness ${blurScore.toFixed(1)} < ${params.blurThreshold}`,
      blurScore,
      frameQuality,
      detectedCorners: null,
      detectedFormat: 'UNKNOWN',
      canonicalSize300Dpi: { width: 0, height: 0 },
      previewWarpSize: { width: 0, height: 0 },
      homographyMatrix: null,
      homographyDeterminant: null,
      processingTimeMs: tTotal,
      stageTimingsMs: {
        blur: tBlur,
        pageDetect: performance.now() - t1,
        homographyWarp: 0,
        illumination: 0,
        binarization: 0,
      },
      inputImage: input,
      laplacianImage,
      cannyMorphImage,
      warpedImage: null,
      illuminationImage: null,
      sauvolaImage: null,
      niblackImage: null,
    };
  }

  const contours = extractExternalContours(closed, w, h);
  const minArea = w * h * params.minAreaRatio;
  let bestArea = 0;
  let bestQuad: Point2D[] | null = null;

  for (const c of contours) {
    const perim = polygonPerimeter(c);
    if (perim < 40) continue;
    const approx = approxPolyDPClosed(c, 0.02 * perim);
    if (approx.length !== 4) continue;
    const area = Math.abs(signedArea(approx));
    if (area < minArea) continue;

    try {
      const ordered = orderCornersClockwise(approx);
      const topW = Math.hypot(ordered[1].x - ordered[0].x, ordered[1].y - ordered[0].y);
      const botW = Math.hypot(ordered[2].x - ordered[3].x, ordered[2].y - ordered[3].y);
      const rightH = Math.hypot(ordered[2].x - ordered[1].x, ordered[2].y - ordered[1].y);
      const leftH = Math.hypot(ordered[3].x - ordered[0].x, ordered[3].y - ordered[0].y);
      const aspect = Math.max(1, 0.5 * (topW + botW)) / Math.max(1, 0.5 * (leftH + rightH));
      if (aspect < 0.35 || aspect > 2.6) continue;

      if (area > bestArea) {
        bestArea = area;
        bestQuad = ordered;
      }
    } catch {
      // Skip invalid candidate polygons
    }
  }
  const tPageDetect = performance.now() - t1;

  if (!bestQuad) {
    const tTotal = performance.now() - tStart;
    return {
      success: false,
      error: 'PageDetector: no valid 4-corner convex quadrilateral exceeded minimum area threshold',
      blurScore,
      frameQuality,
      detectedCorners: null,
      detectedFormat: 'UNKNOWN',
      canonicalSize300Dpi: { width: 0, height: 0 },
      previewWarpSize: { width: 0, height: 0 },
      homographyMatrix: null,
      homographyDeterminant: null,
      processingTimeMs: tTotal,
      stageTimingsMs: {
        blur: tBlur,
        pageDetect: tPageDetect,
        homographyWarp: 0,
        illumination: 0,
        binarization: 0,
      },
      inputImage: input,
      laplacianImage,
      cannyMorphImage,
      warpedImage: null,
      illuminationImage: null,
      sauvolaImage: null,
      niblackImage: null,
    };
  }

  // Stage 1.4 & 1.5: PageSizeEstimator + Homography Solve & Warp
  const t2 = performance.now();
  const sizeEstimate = estimatePageFormat(bestQuad, params.forcedFormat);
  const dstCorners: Point2D[] = [
    { x: 0, y: 0 },
    { x: sizeEstimate.previewSize.width - 1, y: 0 },
    { x: sizeEstimate.previewSize.width - 1, y: sizeEstimate.previewSize.height - 1 },
    { x: 0, y: sizeEstimate.previewSize.height - 1 },
  ];

  const { H, det } = solveHomography(bestQuad, dstCorners);
  const warpedImage = warpPerspectiveBilinear(
    input,
    H,
    sizeEstimate.previewSize.width,
    sizeEstimate.previewSize.height
  );
  const tWarp = performance.now() - t2;

  // Stage 1.6: Illumination Correction
  const t3 = performance.now();
  const { grayNorm, visual: illuminationImage } = correctIllumination(
    warpedImage,
    params.morphRadius
  );
  const tIllum = performance.now() - t3;

  // Stage 1.7: Sauvola & Niblack Adaptive Binarization
  const t4 = performance.now();
  const sauvolaImage = adaptiveBinarize(
    grayNorm,
    warpedImage.width,
    warpedImage.height,
    params.windowSize,
    params.sauvolaK,
    params.dynamicRangeR,
    'SAUVOLA'
  );
  const niblackImage = adaptiveBinarize(
    grayNorm,
    warpedImage.width,
    warpedImage.height,
    params.windowSize,
    params.niblackK,
    params.dynamicRangeR,
    'NIBLACK'
  );
  const tBin = performance.now() - t4;

  const tTotal = performance.now() - tStart;

  return {
    success: true,
    blurScore,
    frameQuality,
    detectedCorners: bestQuad,
    detectedFormat: sizeEstimate.format,
    canonicalSize300Dpi: sizeEstimate.canonical300,
    previewWarpSize: sizeEstimate.previewSize,
    homographyMatrix: H,
    homographyDeterminant: det,
    processingTimeMs: tTotal,
    stageTimingsMs: {
      blur: tBlur,
      pageDetect: tPageDetect,
      homographyWarp: tWarp,
      illumination: tIllum,
      binarization: tBin,
    },
    inputImage: input,
    laplacianImage,
    cannyMorphImage,
    warpedImage,
    illuminationImage,
    sauvolaImage,
    niblackImage,
  };
}
