import React, { useState } from 'react';
import { Check, Copy } from 'lucide-react';

const MERMAID_SOURCE = `flowchart TD
    A["Input cv::Mat (BGR / Gray)"] --> B["Stage 1.1: BlurDetector\\nVar(Laplacian(gray)) >= threshold"]
    B -->|TOO_BLURRY| Z["ScanResult { success: false }"]
    B -->|ACCEPTED| C["Stage 1.2: PageDetector\\nGaussian -> Canny -> Morph Close -> approxPolyDP"]
    C -->|No 4-corner convex quad| Z
    C -->|Quad Found| D["Stage 1.3: orderCornersClockwise\\n[TL, TR, BR, BL]"]
    D --> E["Stage 1.5: PageSizeEstimator\\nA4 / Letter @300 DPI or Aspect Fallback"]
    E --> F["Stage 1.4: HomographySolver::solve\\ngetPerspectiveTransform + det/invert checks"]
    F --> G["Stage 1.4: HomographySolver::warp\\nwarpPerspective (INTER_LINEAR)"]
    G --> H["Stage 1.6: IlluminationCorrector\\nMorphological Background + Division"]
    H --> I["Stage 1.7: AdaptiveBinarizer\\nIntegral-Image Sauvola / Niblack"]
    I --> J["ScanResult { warpedImage, binaryImage, corners, blurScore }"]`;

interface MathModule {
  stage: string;
  title: string;
  cppClass: string;
  formula: string;
  explanation: string;
}

const MATH_MODULES: MathModule[] = [
  {
    stage: 'Stage 1.1',
    title: 'Laplacian Variance Sharpness',
    cppClass: 'BlurDetector',
    formula: 'S = Var(∇²I) = E[(L(x,y) − μ_L)²],  ∇²I = ∂²I/∂x² + ∂²I/∂y²',
    explanation:
      'Optical and motion blur act as a low-pass filter, attenuating high-frequency edge derivatives. Computing the variance of the 64-bit floating-point Laplacian response yields a monotonic, orientation-invariant focus score.',
  },
  {
    stage: 'Stage 1.2 & 1.3',
    title: 'Contour Approximation & Clockwise Ordering',
    cppClass: 'PageDetector / orderCornersClockwise',
    formula: 'ε = α · Perimeter(C),  Area = ½ Σ (x_i y_{i+1} − x_{i+1} y_i) > 0',
    explanation:
      'Ramer-Douglas-Peucker simplification reduces noisy Canny edge staircases to a convex 4-vertex polygon. Vertices are sorted angularly around their centroid and rotated so index 0 is Top-Left, guaranteeing clockwise [TL, TR, BR, BL] correspondence.',
  },
  {
    stage: 'Stage 1.4 & 1.5',
    title: 'Planar Homography & Perspective Warping',
    cppClass: 'HomographySolver / PageSizeEstimator',
    formula: 's · [x′, y′, 1]ᵀ = H · [x, y, 1]ᵀ,  H ∈ ℝ³ˣ³ (|det(H)| > ε)',
    explanation:
      'Four non-collinear corner correspondences supply 8 linear constraints to solve the 8-DOF projective homography H via Direct Linear Transform. Inverse warping samples (x, y) = H⁻¹p′ with bilinear interpolation onto canonical 300 DPI dimensions (e.g., 2480×3508 for A4).',
  },
  {
    stage: 'Stage 1.6',
    title: 'Morphological Division Shading Correction',
    cppClass: 'IlluminationCorrector',
    formula: 'I(x,y) = R(x,y) · L(x,y)  ⇒  R_hat = normalize(I / max(L_hat, ε))',
    explanation:
      'Grayscale morphological closing (dilate then erode) on the CIE Lab L-channel removes thin dark ink strokes while tracking smooth paper illumination gradients and cast shadows. Dividing by the smoothed envelope cancels multiplicative shading.',
  },
  {
    stage: 'Stage 1.7',
    title: 'Integral-Image Sauvola & Niblack Thresholding',
    cppClass: 'AdaptiveBinarizer',
    formula: 'T_S = m · [1 + k · (s / R − 1)],   T_N = m + k · s',
    explanation:
      'Using summed-area tables of intensity and squared intensity gives exact O(W·H) local mean m(x,y) and standard deviation s(x,y) independent of window diameter. Sauvola attenuates uniform low-variance paper noise where Niblack produces speckles.',
  },
];

const FLOW_NODES = [
  { id: '1.1', label: '1.1 BlurDetector', sub: 'Var(Laplacian)' },
  { id: '1.2', label: '1.2 PageDetector', sub: 'Canny + approxPolyDP' },
  { id: '1.3', label: '1.3 Corner Order', sub: '[TL, TR, BR, BL]' },
  { id: '1.5', label: '1.5 PageSizeEstimator', sub: 'A4 / Letter @300 DPI' },
  { id: '1.4', label: '1.4 HomographySolver', sub: 'Solve H & Warp' },
  { id: '1.6', label: '1.6 Illumination', sub: 'Input / Background' },
  { id: '1.7', label: '1.7 AdaptiveBinarizer', sub: 'Sauvola / Niblack' },
];

export const ArchitectureView: React.FC = () => {
  const [copiedMermaid, setCopiedMermaid] = useState(false);

  const handleCopyMermaid = () => {
    navigator.clipboard.writeText(MERMAID_SOURCE);
    setCopiedMermaid(true);
    setTimeout(() => setCopiedMermaid(false), 1800);
  };

  return (
    <div className="space-y-6">
      {/* Interactive SVG Pipeline Diagram */}
      <div className="bg-white border border-slate-200 rounded-xl p-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-5 border-b border-slate-100">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">
              Stage 1 Offline Vision Architecture
            </h2>
            <p className="text-sm text-slate-600 mt-1">
              Dependency-injected C++17 stages designed for zero global state and mobile NDK / Objective-C++ embedding.
            </p>
          </div>
          <button
            type="button"
            onClick={handleCopyMermaid}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-slate-50 border border-slate-200 rounded-lg hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0"
          >
            {copiedMermaid ? (
              <Check className="w-3.5 h-3.5 text-emerald-700" />
            ) : (
              <Copy className="w-3.5 h-3.5" />
            )}
            {copiedMermaid ? 'Mermaid Copied' : 'Copy Mermaid Source'}
          </button>
        </div>

        <div className="mt-6 overflow-x-auto pb-2">
          <svg
            viewBox="0 0 1120 220"
            className="w-full min-w-[820px] h-auto"
            role="img"
            aria-label="Document Scanner Pipeline Architecture Diagram"
          >
            <defs>
              <marker
                id="arrow"
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569" />
              </marker>
            </defs>

            {FLOW_NODES.map((node, idx) => {
              const x = 16 + idx * 158;
              const y = 36;
              return (
                <g key={node.id}>
                  <rect
                    x={x}
                    y={y}
                    width={136}
                    height={76}
                    rx={8}
                    fill="#f8fafc"
                    stroke="#cbd5e1"
                    strokeWidth={1.25}
                  />
                  <text
                    x={x + 68}
                    y={y + 32}
                    textAnchor="middle"
                    fill="#0f172a"
                    fontSize="11.5"
                    fontWeight="600"
                    fontFamily="Plus Jakarta Sans, sans-serif"
                  >
                    {node.label}
                  </text>
                  <text
                    x={x + 68}
                    y={y + 52}
                    textAnchor="middle"
                    fill="#64748b"
                    fontSize="10"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {node.sub}
                  </text>
                  {idx < FLOW_NODES.length - 1 && (
                    <line
                      x1={x + 136}
                      y1={y + 38}
                      x2={x + 156}
                      y2={y + 38}
                      stroke="#475569"
                      strokeWidth={1.5}
                      markerEnd="url(#arrow)"
                    />
                  )}
                </g>
              );
            })}

            {/* Failure rejection branch */}
            <path
              d="M 84 112 L 84 166 L 242 166"
              fill="none"
              stroke="#dc2626"
              strokeWidth={1.25}
              strokeDasharray="4 3"
            />
            <path
              d="M 242 112 L 242 166"
              fill="none"
              stroke="#dc2626"
              strokeWidth={1.25}
              strokeDasharray="4 3"
              markerEnd="url(#arrow)"
            />
            <rect
              x={152}
              y={144}
              width={210}
              height={42}
              rx={8}
              fill="#fef2f2"
              stroke="#fecaca"
              strokeWidth={1.25}
            />
            <text
              x={257}
              y={169}
              textAnchor="middle"
              fill="#991b1b"
              fontSize="11"
              fontFamily="JetBrains Mono, monospace"
            >
              ScanResult &#123; success: false &#125;
            </text>

            {/* Success output branch */}
            <path
              d="M 1032 112 L 1032 166 L 970 166"
              fill="none"
              stroke="#16a34a"
              strokeWidth={1.5}
              markerEnd="url(#arrow)"
            />
            <rect
              x={680}
              y={144}
              width={286}
              height={42}
              rx={8}
              fill="#f0fdf4"
              stroke="#bbf7d0"
              strokeWidth={1.25}
            />
            <text
              x={823}
              y={169}
              textAnchor="middle"
              fill="#166534"
              fontSize="11"
              fontFamily="JetBrains Mono, monospace"
            >
              ScanResult &#123; warpedImage, binaryImage &#125;
            </text>
          </svg>
        </div>

        <details className="mt-4 border-t border-slate-100 pt-4">
          <summary className="text-xs font-medium text-slate-700 cursor-pointer hover:text-slate-900">
            View Raw Mermaid Diagram Definition
          </summary>
          <pre className="mt-3 bg-slate-950 text-slate-100 rounded-lg p-4 text-xs font-mono overflow-x-auto leading-relaxed">
            {MERMAID_SOURCE}
          </pre>
        </details>
      </div>

      {/* Mathematical Reasoning Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        {MATH_MODULES.map((mod) => (
          <article
            key={mod.stage}
            className="bg-white border border-slate-200 rounded-xl p-5 space-y-3"
          >
            <div className="flex items-center gap-2 text-xs text-slate-500">
              <span className="font-medium text-slate-700">{mod.stage}</span>
              <span aria-hidden="true">·</span>
              <span className="font-mono">{mod.cppClass}</span>
            </div>
            <h3 className="text-base font-semibold text-slate-900">
              {mod.title}
            </h3>
            <div className="bg-slate-50 border border-slate-200 rounded-lg px-3.5 py-2.5 font-mono text-xs text-slate-800 overflow-x-auto">
              {mod.formula}
            </div>
            <p className="text-sm text-slate-600 leading-relaxed">
              {mod.explanation}
            </p>
          </article>
        ))}
      </div>
    </div>
  );
};
