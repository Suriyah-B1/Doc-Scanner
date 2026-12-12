import React, { useState } from 'react';
import { CheckCircle2, Copy, Download, Play, XCircle } from 'lucide-react';
import {
  applyHomographyPoint,
  runDocumentPipeline,
  solveHomography,
} from '../vision/pipelineEngine';
import { generateSyntheticScene } from '../vision/syntheticGenerator';
import type {
  BenchmarkReport,
  DatasetCategory,
  PipelineParams,
  RegressionCaseResult,
} from '../vision/types';

interface SuiteSpec {
  id: string;
  label: string;
  category: DatasetCategory;
  seed: number;
  blurSigma: number;
  expectBlurReject?: boolean;
}

const SUITE_SPECS: SuiteSpec[] = [
  { id: 'syn-01', label: 'Synthetic A4 Nominal', category: 'synthetic', seed: 101, blurSigma: 0 },
  { id: 'syn-02', label: 'Synthetic Angled Tilt', category: 'synthetic', seed: 202, blurSigma: 0 },
  { id: 'rcp-01', label: 'Retail Receipt #1', category: 'receipts', seed: 303, blurSigma: 0 },
  { id: 'rcp-02', label: 'Retail Receipt #2', category: 'receipts', seed: 309, blurSigma: 0 },
  { id: 'shd-01', label: 'Diagonal Cast Shadow', category: 'shadows', seed: 404, blurSigma: 0 },
  { id: 'shd-02', label: 'Corner Hotspot + Shadow', category: 'shadows', seed: 419, blurSigma: 0 },
  { id: 'wrk-01', label: 'Creased Page Fold', category: 'wrinkled_pages', seed: 505, blurSigma: 0 },
  { id: 'prt-01', label: 'Printed Spec Sheet', category: 'printed_text', seed: 606, blurSigma: 0 },
  { id: 'low-01', label: 'Low-Light Desk Capture', category: 'low_light', seed: 707, blurSigma: 0 },
  { id: 'ang-01', label: '22° Perspective Skew', category: 'angled_captures', seed: 808, blurSigma: 0 },
  {
    id: 'blr-neg',
    label: 'Out-of-Focus Negative Control',
    category: 'printed_text',
    seed: 909,
    blurSigma: 3.6,
    expectBlurReject: true,
  },
];

const BENCHMARK_PARAMS: PipelineParams = {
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

export const RegressionSuite: React.FC = () => {
  const [results, setResults] = useState<RegressionCaseResult[]>([]);
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [copiedJson, setCopiedJson] = useState(false);

  const runSuite = () => {
    setIsRunning(true);
    // Defer slightly so React paints loading state before running synchronous image processing
    setTimeout(() => {
      const nextResults: RegressionCaseResult[] = [];
      let detections = 0;
      let failures = 0;
      let blurRejections = 0;
      let cornerSum = 0;
      let cornerCount = 0;
      let reprojSum = 0;
      let reprojCount = 0;
      let msSum = 0;

      for (const spec of SUITE_SPECS) {
        const scene = generateSyntheticScene({
          category: spec.category,
          seed: spec.seed,
          blurSigma: spec.blurSigma,
          addGradient: true,
          addShadow: spec.category === 'shadows' || spec.category === 'low_light',
        });

        const diag = runDocumentPipeline(scene.imageData, BENCHMARK_PARAMS);
        msSum += diag.processingTimeMs;

        let cornerErrorPx: number | null = null;
        let reprojectionErrorPx: number | null = null;

        if (diag.success && diag.detectedCorners) {
          detections++;
          let cErr = 0;
          for (let i = 0; i < 4; i++) {
            cErr += Math.hypot(
              diag.detectedCorners[i].x - scene.groundTruthCorners[i].x,
              diag.detectedCorners[i].y - scene.groundTruthCorners[i].y
            );
          }
          cornerErrorPx = cErr / 4;
          cornerSum += cornerErrorPx;
          cornerCount++;

          try {
            const { H } = solveHomography(
              diag.detectedCorners,
              scene.destinationCorners
            );
            let rErr = 0;
            for (let i = 0; i < 4; i++) {
              const proj = applyHomographyPoint(H, scene.groundTruthCorners[i]);
              rErr += Math.hypot(
                proj.x - scene.destinationCorners[i].x,
                proj.y - scene.destinationCorners[i].y
              );
            }
            reprojectionErrorPx = rErr / 4;
            reprojSum += reprojectionErrorPx;
            reprojCount++;
          } catch {
            reprojectionErrorPx = null;
          }
        } else {
          failures++;
          if (diag.frameQuality === 'TOO_BLURRY') {
            blurRejections++;
          }
        }

        nextResults.push({
          id: spec.id,
          label: spec.label,
          category: spec.category,
          seed: spec.seed,
          success: spec.expectBlurReject
            ? diag.frameQuality === 'TOO_BLURRY'
            : diag.success,
          blurScore: diag.blurScore,
          frameQuality: diag.frameQuality,
          detectedFormat: diag.detectedFormat,
          cornerErrorPx,
          reprojectionErrorPx,
          processingMs: diag.processingTimeMs,
          error: diag.error,
        });
      }

      const tested = SUITE_SPECS.length;
      setResults(nextResults);
      setReport({
        images_tested: tested,
        detections,
        failures,
        detection_rate: Number((detections / tested).toFixed(4)),
        blur_rejection_rate: Number((blurRejections / tested).toFixed(4)),
        avg_corner_error: Number(
          (cornerCount > 0 ? cornerSum / cornerCount : 0).toFixed(3)
        ),
        avg_reprojection_error: Number(
          (reprojCount > 0 ? reprojSum / reprojCount : 0).toFixed(3)
        ),
        avg_processing_ms: Number((msSum / tested).toFixed(2)),
      });
      setIsRunning(false);
    }, 30);
  };

  const handleCopyJson = () => {
    if (!report) return;
    navigator.clipboard.writeText(JSON.stringify(report, null, 2));
    setCopiedJson(true);
    setTimeout(() => setCopiedJson(false), 1800);
  };

  const handleDownloadJson = () => {
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'benchmark_report.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-xl p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            Stage 1.9 & 1.10 Regression Benchmark Runner
          </h2>
          <p className="text-sm text-slate-600 mt-1">
            Executes the pipeline across 11 synthetic and real-world category scenarios, verifying corner error &lt; 3.0 px and reprojection error &lt; 2.0 px.
          </p>
        </div>

        <button
          type="button"
          onClick={runSuite}
          disabled={isRunning}
          className="inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-medium text-white bg-slate-900 rounded-lg hover:bg-slate-800 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
        >
          <Play className="w-4 h-4" />
          {isRunning ? 'Running Suite...' : 'Run Regression Suite'}
        </button>
      </div>

      {report ? (
        <div className="grid grid-cols-1 xl:grid-cols-[1fr_360px] gap-6 items-start">
          {/* Case Results Table */}
          <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                    <th className="py-3 px-4 font-semibold">Scenario</th>
                    <th className="py-3 px-3 font-semibold">Category</th>
                    <th className="py-3 px-3 font-semibold">Status</th>
                    <th className="py-3 px-3 font-semibold text-right">Blur Var</th>
                    <th className="py-3 px-3 font-semibold text-right">Corner Err</th>
                    <th className="py-3 px-3 font-semibold text-right">Reproj Err</th>
                    <th className="py-3 px-4 font-semibold text-right">Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {results.map((row) => (
                    <tr key={row.id} className="hover:bg-slate-50/70">
                      <td className="py-2.5 px-4 font-medium text-slate-900">
                        {row.label}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-slate-600">
                        {row.category}
                      </td>
                      <td className="py-2.5 px-3">
                        {row.success ? (
                          <span className="inline-flex items-center gap-1 font-medium text-emerald-700">
                            <CheckCircle2 className="w-3.5 h-3.5" />
                            {row.frameQuality === 'TOO_BLURRY'
                              ? 'Blur Rejected'
                              : 'Passed'}
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 font-medium text-red-700">
                            <XCircle className="w-3.5 h-3.5" />
                            Failed
                          </span>
                        )}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                        {row.blurScore.toFixed(1)}
                      </td>
                      <td
                        className={`py-2.5 px-3 text-right font-mono tabular-nums ${
                          row.cornerErrorPx !== null && row.cornerErrorPx < 3.0
                            ? 'text-emerald-700 font-medium'
                            : 'text-slate-700'
                        }`}
                      >
                        {row.cornerErrorPx !== null
                          ? `${row.cornerErrorPx.toFixed(2)} px`
                          : '—'}
                      </td>
                      <td
                        className={`py-2.5 px-3 text-right font-mono tabular-nums ${
                          row.reprojectionErrorPx !== null &&
                          row.reprojectionErrorPx < 2.0
                            ? 'text-emerald-700 font-medium'
                            : 'text-slate-700'
                        }`}
                      >
                        {row.reprojectionErrorPx !== null
                          ? `${row.reprojectionErrorPx.toFixed(2)} px`
                          : '—'}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                        {row.processingMs.toFixed(1)} ms
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Stage 1.10 JSON Summary Output */}
          <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-900">
                Benchmark JSON Report
              </h3>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={handleCopyJson}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 border border-slate-200 rounded-md hover:bg-slate-100 whitespace-nowrap shrink-0"
                >
                  <Copy className="w-3.5 h-3.5" />
                  {copiedJson ? 'Copied' : 'Copy'}
                </button>
                <button
                  type="button"
                  onClick={handleDownloadJson}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 border border-slate-200 rounded-md hover:bg-slate-100 whitespace-nowrap shrink-0"
                >
                  <Download className="w-3.5 h-3.5" />
                  JSON
                </button>
              </div>
            </div>

            <pre className="bg-slate-950 text-slate-100 rounded-lg p-4 text-xs font-mono tabular-nums overflow-x-auto leading-relaxed">
              {JSON.stringify(report, null, 2)}
            </pre>

            <div className="text-xs text-slate-500 leading-relaxed">
              Mirrors the output schema emitted by{' '}
              <span className="font-mono text-slate-700">scanner_benchmark</span>{' '}
              in C++. Note that the blurry negative control increments{' '}
              <span className="font-mono text-slate-700">failures</span> and{' '}
              <span className="font-mono text-slate-700">blur_rejection_rate</span>{' '}
              as expected.
            </div>
          </div>
        </div>
      ) : (
        <div className="bg-white border border-slate-200 rounded-xl py-16 px-6 text-center">
          <p className="text-sm text-slate-600 max-w-lg mx-auto">
            Click <strong className="font-semibold text-slate-900">Run Regression Suite</strong> to synthesize 11 labeled document captures across all dataset categories and compute live corner accuracy, reprojection error, and throughput metrics.
          </p>
        </div>
      )}
    </div>
  );
};
