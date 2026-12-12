import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  RefreshCw,
  Upload,
} from 'lucide-react';
import {
  applyHomographyPoint,
  runDocumentPipeline,
  solveHomography,
} from '../vision/pipelineEngine';
import { generateSyntheticScene } from '../vision/syntheticGenerator';
import type {
  DatasetCategory,
  PageFormat,
  PipelineParams,
  PipelineStageView,
  Point2D,
  StageDiagnostics,
} from '../vision/types';

interface ScenarioPreset {
  id: string;
  label: string;
  category: DatasetCategory;
  blurSigma: number;
  addShadow: boolean;
  addGradient: boolean;
  rotationDeg: number;
  perspectiveJitter: number;
}

const PRESETS: ScenarioPreset[] = [
  {
    id: 'a4_shadow',
    label: 'A4 Page + Cast Shadow',
    category: 'shadows',
    blurSigma: 0,
    addShadow: true,
    addGradient: true,
    rotationDeg: 14,
    perspectiveJitter: 0.05,
  },
  {
    id: 'receipt',
    label: 'Thermal Receipt',
    category: 'receipts',
    blurSigma: 0,
    addShadow: false,
    addGradient: true,
    rotationDeg: 10,
    perspectiveJitter: 0.04,
  },
  {
    id: 'wrinkled',
    label: 'Wrinkled Sheet',
    category: 'wrinkled_pages',
    blurSigma: 0,
    addShadow: true,
    addGradient: true,
    rotationDeg: 12,
    perspectiveJitter: 0.06,
  },
  {
    id: 'angled',
    label: 'Steep Angled Capture',
    category: 'angled_captures',
    blurSigma: 0,
    addShadow: false,
    addGradient: true,
    rotationDeg: 22,
    perspectiveJitter: 0.09,
  },
  {
    id: 'low_light',
    label: 'Low-Light Gradient',
    category: 'low_light',
    blurSigma: 0,
    addShadow: true,
    addGradient: true,
    rotationDeg: 8,
    perspectiveJitter: 0.04,
  },
  {
    id: 'blurry',
    label: 'Out-of-Focus Frame',
    category: 'printed_text',
    blurSigma: 3.4,
    addShadow: false,
    addGradient: true,
    rotationDeg: 6,
    perspectiveJitter: 0.03,
  },
];

const STAGE_TABS: Array<{ id: PipelineStageView; label: string }> = [
  { id: 'input_corners', label: '01. Corners' },
  { id: 'laplacian', label: '02. Laplacian' },
  { id: 'canny_morph', label: '03. Canny + Morph' },
  { id: 'warped', label: '04. Perspective Warp' },
  { id: 'illumination', label: '05. Illumination' },
  { id: 'binarized_sauvola', label: '06. Sauvola vs Niblack' },
];

const DEFAULT_PARAMS: PipelineParams = {
  blurThreshold: 100,
  enforceBlurCheck: true,
  cannyLow: 50,
  cannyHigh: 150,
  minAreaRatio: 0.1,
  forcedFormat: 'AUTO',
  morphRadius: 14,
  windowSize: 25,
  sauvolaK: 0.2,
  niblackK: -0.2,
  dynamicRangeR: 128,
  thresholdMethod: 'SAUVOLA',
};

function drawImageDataToCanvas(
  canvas: HTMLCanvasElement | null,
  img: ImageData | null,
  overlayCorners?: Point2D[] | null,
  groundTruthCorners?: Point2D[] | null
) {
  if (!canvas || !img) return;
  canvas.width = img.width;
  canvas.height = img.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.putImageData(img, 0, 0);

  if (groundTruthCorners && groundTruthCorners.length === 4) {
    ctx.save();
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.85)';
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(groundTruthCorners[0].x, groundTruthCorners[0].y);
    for (let i = 1; i < 4; i++) {
      ctx.lineTo(groundTruthCorners[i].x, groundTruthCorners[i].y);
    }
    ctx.closePath();
    ctx.stroke();
    ctx.restore();
  }

  if (overlayCorners && overlayCorners.length === 4) {
    const labels = ['TL', 'TR', 'BR', 'BL'];
    ctx.save();
    ctx.strokeStyle = '#16a34a';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(overlayCorners[0].x, overlayCorners[0].y);
    for (let i = 1; i < 4; i++) {
      ctx.lineTo(overlayCorners[i].x, overlayCorners[i].y);
    }
    ctx.closePath();
    ctx.stroke();

    for (let i = 0; i < 4; i++) {
      const p = overlayCorners[i];
      ctx.fillStyle = '#0f172a';
      ctx.beginPath();
      ctx.arc(p.x, p.y, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = '#0f172a';
      ctx.fillRect(p.x + 9, p.y - 11, 24, 18);
      ctx.fillStyle = '#ffffff';
      ctx.font = 'bold 11px "JetBrains Mono", monospace';
      ctx.fillText(labels[i], p.x + 13, p.y + 2);
    }
    ctx.restore();
  }
}

export const PipelineLab: React.FC = () => {
  const [presetId, setPresetId] = useState<string>('a4_shadow');
  const [seed, setSeed] = useState<number>(42);
  const [uploadedScene, setUploadedScene] = useState<{
    imageData: ImageData;
    label: string;
  } | null>(null);
  const [params, setParams] = useState<PipelineParams>(DEFAULT_PARAMS);
  const [activeStage, setActiveStage] = useState<PipelineStageView>('input_corners');

  const mainCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const sauvolaCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const niblackCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const activePreset = useMemo(
    () => PRESETS.find((p) => p.id === presetId) ?? PRESETS[0],
    [presetId]
  );

  const scene = useMemo(() => {
    if (uploadedScene) {
      return {
        imageData: uploadedScene.imageData,
        groundTruthCorners: null as Point2D[] | null,
        destinationCorners: null as Point2D[] | null,
        label: uploadedScene.label,
      };
    }
    const generated = generateSyntheticScene({
      category: activePreset.category,
      seed,
      blurSigma: activePreset.blurSigma,
      addShadow: activePreset.addShadow,
      addGradient: activePreset.addGradient,
      rotationDeg: activePreset.rotationDeg,
      perspectiveJitter: activePreset.perspectiveJitter,
    });
    return {
      imageData: generated.imageData,
      groundTruthCorners: generated.groundTruthCorners,
      destinationCorners: generated.destinationCorners,
      label: generated.label,
    };
  }, [uploadedScene, activePreset, seed]);

  const diagnostics: StageDiagnostics = useMemo(
    () => runDocumentPipeline(scene.imageData, params),
    [scene.imageData, params]
  );

  const groundTruthMetrics = useMemo(() => {
    if (
      !diagnostics.detectedCorners ||
      !scene.groundTruthCorners ||
      !scene.destinationCorners
    ) {
      return null;
    }
    let cornerErr = 0;
    for (let i = 0; i < 4; i++) {
      cornerErr += Math.hypot(
        diagnostics.detectedCorners[i].x - scene.groundTruthCorners[i].x,
        diagnostics.detectedCorners[i].y - scene.groundTruthCorners[i].y
      );
    }
    cornerErr /= 4;

    let reprojErr = 0;
    try {
      const { H } = solveHomography(
        diagnostics.detectedCorners,
        scene.destinationCorners
      );
      for (let i = 0; i < 4; i++) {
        const proj = applyHomographyPoint(H, scene.groundTruthCorners[i]);
        reprojErr += Math.hypot(
          proj.x - scene.destinationCorners[i].x,
          proj.y - scene.destinationCorners[i].y
        );
      }
      reprojErr /= 4;
    } catch {
      reprojErr = NaN;
    }

    return { cornerErr, reprojErr };
  }, [diagnostics.detectedCorners, scene]);

  useEffect(() => {
    if (activeStage === 'binarized_sauvola') {
      drawImageDataToCanvas(sauvolaCanvasRef.current, diagnostics.sauvolaImage);
      drawImageDataToCanvas(niblackCanvasRef.current, diagnostics.niblackImage);
      return;
    }

    let imgToRender: ImageData | null = diagnostics.inputImage;
    let overlay: Point2D[] | null = null;
    let gt: Point2D[] | null = null;

    if (activeStage === 'input_corners') {
      imgToRender = diagnostics.inputImage;
      overlay = diagnostics.detectedCorners;
      gt = scene.groundTruthCorners;
    } else if (activeStage === 'laplacian') {
      imgToRender = diagnostics.laplacianImage;
    } else if (activeStage === 'canny_morph') {
      imgToRender = diagnostics.cannyMorphImage;
    } else if (activeStage === 'warped') {
      imgToRender = diagnostics.warpedImage;
    } else if (activeStage === 'illumination') {
      imgToRender = diagnostics.illuminationImage;
    }

    drawImageDataToCanvas(mainCanvasRef.current, imgToRender, overlay, gt);
  }, [activeStage, diagnostics, scene.groundTruthCorners]);

  const handleUploadImage = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        const maxDim = 820;
        const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
        const w = Math.max(64, Math.round(img.width * scale));
        const h = Math.max(64, Math.round(img.height * scale));
        const c = document.createElement('canvas');
        c.width = w;
        c.height = h;
        const ctx = c.getContext('2d');
        if (!ctx) return;
        ctx.drawImage(img, 0, 0, w, h);
        setUploadedScene({
          imageData: ctx.getImageData(0, 0, w, h),
          label: file.name,
        });
      };
      img.src = String(reader.result);
    };
    reader.readAsDataURL(file);
  };

  const handleExportCurrentScan = () => {
    const targetImg =
      params.thresholdMethod === 'SAUVOLA'
        ? diagnostics.sauvolaImage
        : diagnostics.niblackImage;
    if (!targetImg) return;
    const c = document.createElement('canvas');
    c.width = targetImg.width;
    c.height = targetImg.height;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    ctx.putImageData(targetImg, 0, 0);
    const url = c.toDataURL('image/png');
    const a = document.createElement('a');
    a.href = url;
    a.download = `scan_${params.thresholdMethod.toLowerCase()}.png`;
    a.click();
  };

  const hasRenderableStageImage =
    activeStage === 'input_corners' ||
    activeStage === 'laplacian' ||
    activeStage === 'canny_morph' ||
    (activeStage === 'warped' && diagnostics.warpedImage !== null) ||
    (activeStage === 'illumination' && diagnostics.illuminationImage !== null);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[310px_1fr] gap-6 items-start">
      {/* Left Configuration Sidebar */}
      <aside className="bg-white border border-slate-200 rounded-xl p-5 space-y-6">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Input Capture</h2>
          <p className="text-xs text-slate-500 mt-1">
            Select a synthetic scenario or upload a document photo.
          </p>

          <div className="mt-3 space-y-2">
            <select
              aria-label="Test scenario preset"
              value={uploadedScene ? '__custom__' : presetId}
              onChange={(e) => {
                setUploadedScene(null);
                setPresetId(e.target.value);
              }}
              className="w-full px-3 py-2 text-xs font-medium bg-slate-50 border border-slate-200 rounded-lg text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900"
            >
              {PRESETS.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
              {uploadedScene && (
                <option value="__custom__">Uploaded: {uploadedScene.label}</option>
              )}
            </select>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  setUploadedScene(null);
                  setSeed((s) => s + 13);
                }}
                className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                New Seed
              </button>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
              >
                <Upload className="w-3.5 h-3.5" />
                Upload Photo
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                onChange={handleUploadImage}
                className="hidden"
              />
            </div>
          </div>
        </div>

        <div className="border-t border-slate-100 pt-5 space-y-4">
          <h3 className="text-sm font-semibold text-slate-900">
            Stage 1.1 – 1.5 Geometry
          </h3>

          <div>
            <div className="flex items-center justify-between text-xs mb-1.5">
              <span className="text-slate-600">Blur Variance Threshold</span>
              <span className="font-mono tabular-nums font-medium text-slate-900">
                {params.blurThreshold}
              </span>
            </div>
            <input
              type="range"
              min={20}
              max={300}
              step={5}
              value={params.blurThreshold}
              onChange={(e) =>
                setParams((p) => ({ ...p, blurThreshold: Number(e.target.value) }))
              }
              className="w-full accent-slate-900"
            />
            <label className="mt-2 flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={params.enforceBlurCheck}
                onChange={(e) =>
                  setParams((p) => ({ ...p, enforceBlurCheck: e.target.checked }))
                }
                className="rounded border-slate-300 text-slate-900 focus:ring-slate-900"
              />
              Reject frames below threshold
            </label>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <div className="flex items-center justify-between text-xs mb-1">
                <span className="text-slate-600">Canny Low</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {params.cannyLow}
                </span>
              </div>
              <input
                type="range"
                min={15}
                max={120}
                step={5}
                value={params.cannyLow}
                onChange={(e) =>
                  setParams((p) => ({ ...p, cannyLow: Number(e.target.value) }))
                }
                className="w-full accent-slate-900"
              />
            </div>
            <div>
              <div className="flex items-center justify-between text-xs mb-1">
                <span className="text-slate-600">Canny High</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {params.cannyHigh}
                </span>
              </div>
              <input
                type="range"
                min={80}
                max={240}
                step={5}
                value={params.cannyHigh}
                onChange={(e) =>
                  setParams((p) => ({ ...p, cannyHigh: Number(e.target.value) }))
                }
                className="w-full accent-slate-900"
              />
            </div>
          </div>

          <div>
            <div className="flex items-center justify-between text-xs mb-1">
              <span className="text-slate-600">Minimum Page Area</span>
              <span className="font-mono tabular-nums text-slate-900">
                {Math.round(params.minAreaRatio * 100)}%
              </span>
            </div>
            <input
              type="range"
              min={0.05}
              max={0.5}
              step={0.05}
              value={params.minAreaRatio}
              onChange={(e) =>
                setParams((p) => ({ ...p, minAreaRatio: Number(e.target.value) }))
              }
              className="w-full accent-slate-900"
            />
          </div>

          <div>
            <label className="block text-xs text-slate-600 mb-1">
              Normalized Page Size
            </label>
            <select
              value={params.forcedFormat}
              onChange={(e) =>
                setParams((p) => ({
                  ...p,
                  forcedFormat: e.target.value as 'AUTO' | PageFormat,
                }))
              }
              className="w-full px-3 py-1.5 text-xs bg-slate-50 border border-slate-200 rounded-lg text-slate-900"
            >
              <option value="AUTO">Auto Estimate (PageSizeEstimator)</option>
              <option value="A4_PORTRAIT">A4 Portrait (2480×3508)</option>
              <option value="A4_LANDSCAPE">A4 Landscape (3508×2480)</option>
              <option value="LETTER_PORTRAIT">Letter Portrait (2550×3300)</option>
              <option value="LETTER_LANDSCAPE">Letter Landscape (3300×2550)</option>
            </select>
          </div>
        </div>

        <div className="border-t border-slate-100 pt-5 space-y-4">
          <h3 className="text-sm font-semibold text-slate-900">
            Stage 1.6 – 1.7 Enhancement
          </h3>

          <div>
            <div className="flex items-center justify-between text-xs mb-1">
              <span className="text-slate-600">Morph Background Radius</span>
              <span className="font-mono tabular-nums text-slate-900">
                {params.morphRadius} px
              </span>
            </div>
            <input
              type="range"
              min={6}
              max={28}
              step={2}
              value={params.morphRadius}
              onChange={(e) =>
                setParams((p) => ({ ...p, morphRadius: Number(e.target.value) }))
              }
              className="w-full accent-slate-900"
            />
          </div>

          <div>
            <div className="flex items-center justify-between text-xs mb-1">
              <span className="text-slate-600">Adaptive Window Size</span>
              <span className="font-mono tabular-nums text-slate-900">
                {params.windowSize}×{params.windowSize}
              </span>
            </div>
            <input
              type="range"
              min={11}
              max={45}
              step={2}
              value={params.windowSize}
              onChange={(e) =>
                setParams((p) => ({ ...p, windowSize: Number(e.target.value) }))
              }
              className="w-full accent-slate-900"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <div className="flex items-center justify-between text-xs mb-1">
                <span className="text-slate-600">Sauvola k</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {params.sauvolaK.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.05}
                max={0.5}
                step={0.01}
                value={params.sauvolaK}
                onChange={(e) =>
                  setParams((p) => ({ ...p, sauvolaK: Number(e.target.value) }))
                }
                className="w-full accent-slate-900"
              />
            </div>
            <div>
              <div className="flex items-center justify-between text-xs mb-1">
                <span className="text-slate-600">Niblack k</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {params.niblackK.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={-0.45}
                max={-0.05}
                step={0.01}
                value={params.niblackK}
                onChange={(e) =>
                  setParams((p) => ({ ...p, niblackK: Number(e.target.value) }))
                }
                className="w-full accent-slate-900"
              />
            </div>
          </div>

          <div className="flex items-center gap-2 pt-1">
            <button
              type="button"
              onClick={() => setParams(DEFAULT_PARAMS)}
              className="flex-1 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
            >
              Reset Defaults
            </button>
            <button
              type="button"
              disabled={!diagnostics.success}
              onClick={handleExportCurrentScan}
              className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium text-white bg-slate-900 rounded-lg hover:bg-slate-800 disabled:opacity-40 transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              Export Scan
            </button>
          </div>
        </div>
      </aside>

      {/* Main Vision Viewport & Telemetry */}
      <div className="space-y-6 min-w-0">
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          {/* Stage Navigation Bar */}
          <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-100">
            <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg">
              {STAGE_TABS.map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveStage(tab.id)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                    activeStage === tab.id
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2 text-xs font-medium">
              {diagnostics.success ? (
                <span className="inline-flex items-center gap-1.5 text-emerald-700">
                  <CheckCircle2 className="w-4 h-4" />
                  Pipeline Accepted
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 text-red-700">
                  <AlertTriangle className="w-4 h-4" />
                  {diagnostics.frameQuality === 'TOO_BLURRY'
                    ? 'Rejected: Too Blurry'
                    : 'Detection Failed'}
                </span>
              )}
            </div>
          </div>

          {/* Viewport Canvas Area */}
          <div className="mt-5">
            {activeStage === 'binarized_sauvola' ? (
              diagnostics.sauvolaImage && diagnostics.niblackImage ? (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                  <div>
                    <div className="flex items-center justify-between text-xs mb-2">
                      <span className="font-semibold text-slate-900">
                        Sauvola (k={params.sauvolaK.toFixed(2)}, R={params.dynamicRangeR})
                      </span>
                      <span className="text-slate-500">Suppresses blank paper noise</span>
                    </div>
                    <div className="bg-slate-950 rounded-lg p-3 flex items-center justify-center overflow-hidden">
                      <canvas
                        ref={sauvolaCanvasRef}
                        className="max-w-full max-h-[480px] object-contain rounded"
                      />
                    </div>
                  </div>
                  <div>
                    <div className="flex items-center justify-between text-xs mb-2">
                      <span className="font-semibold text-slate-900">
                        Niblack (k={params.niblackK.toFixed(2)})
                      </span>
                      <span className="text-slate-500">Sensitive in low-variance regions</span>
                    </div>
                    <div className="bg-slate-950 rounded-lg p-3 flex items-center justify-center overflow-hidden">
                      <canvas
                        ref={niblackCanvasRef}
                        className="max-w-full max-h-[480px] object-contain rounded"
                      />
                    </div>
                  </div>
                </div>
              ) : (
                <div className="py-20 text-center text-sm text-slate-500 bg-slate-50 rounded-lg border border-dashed border-slate-200">
                  {diagnostics.error ??
                    'Binarization stage skipped because upstream geometry stage did not succeed.'}
                </div>
              )
            ) : hasRenderableStageImage ? (
              <div className="bg-slate-950 rounded-lg p-4 flex flex-col items-center justify-center">
                <canvas
                  ref={mainCanvasRef}
                  className="max-w-full max-h-[520px] object-contain rounded"
                />
                {activeStage === 'input_corners' && (
                  <div className="mt-3 flex flex-wrap items-center gap-4 text-xs text-slate-300">
                    <span>Solid green quad: Detected clockwise corners</span>
                    {scene.groundTruthCorners && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span>Dashed amber quad: Synthetic ground truth</span>
                      </>
                    )}
                  </div>
                )}
              </div>
            ) : (
              <div className="py-20 text-center text-sm text-slate-500 bg-slate-50 rounded-lg border border-dashed border-slate-200">
                {diagnostics.error ?? 'Stage unavailable for this frame.'}
              </div>
            )}
          </div>
        </div>

        {/* Measured Output Readout Strip */}
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-6 pb-5 border-b border-slate-100">
            <div>
              <div className="text-xs text-slate-500">Sharpness (Var Laplacian)</div>
              <div className="mt-1 flex items-baseline gap-2">
                <span className="text-xl font-semibold font-mono tabular-nums text-slate-900">
                  {diagnostics.blurScore.toFixed(1)}
                </span>
                <span
                  className={`text-xs font-medium ${
                    diagnostics.frameQuality === 'ACCEPTED'
                      ? 'text-emerald-700'
                      : 'text-red-700'
                  }`}
                >
                  {diagnostics.frameQuality}
                </span>
              </div>
            </div>

            <div>
              <div className="text-xs text-slate-500">Estimated Page Format</div>
              <div className="mt-1 text-base font-semibold font-mono tabular-nums text-slate-900">
                {diagnostics.detectedFormat}
              </div>
              <div className="text-xs text-slate-500 font-mono tabular-nums">
                {diagnostics.canonicalSize300Dpi.width > 0
                  ? `${diagnostics.canonicalSize300Dpi.width}×${diagnostics.canonicalSize300Dpi.height} @300 DPI`
                  : '—'}
              </div>
            </div>

            <div>
              <div className="text-xs text-slate-500">Geometric Accuracy</div>
              <div className="mt-1 text-xl font-semibold font-mono tabular-nums text-slate-900">
                {groundTruthMetrics
                  ? `${groundTruthMetrics.cornerErr.toFixed(2)} px`
                  : 'N/A'}
              </div>
              <div className="text-xs text-slate-500 font-mono tabular-nums">
                {groundTruthMetrics
                  ? `Reproj: ${groundTruthMetrics.reprojErr.toFixed(2)} px`
                  : 'Upload has no ground truth'}
              </div>
            </div>

            <div>
              <div className="text-xs text-slate-500">Total Processing Time</div>
              <div className="mt-1 text-xl font-semibold font-mono tabular-nums text-slate-900">
                {diagnostics.processingTimeMs.toFixed(1)} ms
              </div>
              <div className="text-xs text-slate-500 font-mono tabular-nums">
                {diagnostics.homographyDeterminant !== null
                  ? `det(H) = ${diagnostics.homographyDeterminant.toExponential(2)}`
                  : 'No homography solved'}
              </div>
            </div>
          </div>

          {/* Stage Timing Breakdown & Homography Matrix */}
          <div className="pt-5 grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div>
              <h3 className="text-xs font-semibold text-slate-900 mb-3">
                Per-Stage Execution Timing
              </h3>
              <div className="space-y-2 text-xs">
                {[
                  ['Stage 1.1 BlurDetector', diagnostics.stageTimingsMs.blur],
                  ['Stage 1.2–1.3 PageDetector', diagnostics.stageTimingsMs.pageDetect],
                  ['Stage 1.4–1.5 Homography + Warp', diagnostics.stageTimingsMs.homographyWarp],
                  ['Stage 1.6 IlluminationCorrector', diagnostics.stageTimingsMs.illumination],
                  ['Stage 1.7 AdaptiveBinarizer (×2)', diagnostics.stageTimingsMs.binarization],
                ].map(([name, ms]) => (
                  <div
                    key={String(name)}
                    className="flex items-center justify-between py-1 border-b border-slate-100 last:border-0"
                  >
                    <span className="text-slate-600">{name}</span>
                    <span className="font-mono tabular-nums text-slate-900">
                      {Number(ms).toFixed(2)} ms
                    </span>
                  </div>
                ))}
              </div>
            </div>

            <div>
              <h3 className="text-xs font-semibold text-slate-900 mb-3">
                Solved 3×3 Homography Matrix H
              </h3>
              {diagnostics.homographyMatrix ? (
                <div className="bg-slate-50 border border-slate-200 rounded-lg p-3 font-mono text-xs tabular-nums text-slate-800 grid grid-cols-3 gap-2">
                  {diagnostics.homographyMatrix.map((val, idx) => (
                    <div key={idx} className="text-right pr-2">
                      {val.toFixed(5)}
                    </div>
                  ))}
                </div>
              ) : (
                <div className="bg-slate-50 border border-slate-200 rounded-lg p-4 text-xs text-slate-500">
                  Homography matrix unavailable for rejected or undetected frames.
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
