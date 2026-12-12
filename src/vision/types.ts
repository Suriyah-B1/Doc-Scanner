export type FrameQuality = 'ACCEPTED' | 'TOO_BLURRY';

export type PageFormat =
  | 'A4_PORTRAIT'
  | 'A4_LANDSCAPE'
  | 'LETTER_PORTRAIT'
  | 'LETTER_LANDSCAPE'
  | 'UNKNOWN';

export type ThresholdMethod = 'SAUVOLA' | 'NIBLACK';

export type PipelineStageView =
  | 'input_corners'
  | 'laplacian'
  | 'canny_morph'
  | 'warped'
  | 'illumination'
  | 'binarized_sauvola'
  | 'binarized_niblack';

export interface Point2D {
  x: number;
  y: number;
}

export interface PipelineParams {
  blurThreshold: number;
  enforceBlurCheck: boolean;
  cannyLow: number;
  cannyHigh: number;
  minAreaRatio: number;
  forcedFormat: 'AUTO' | PageFormat;
  morphRadius: number;
  windowSize: number;
  sauvolaK: number;
  niblackK: number;
  dynamicRangeR: number;
  thresholdMethod: ThresholdMethod;
}

export interface StageDiagnostics {
  success: boolean;
  error?: string;
  blurScore: number;
  frameQuality: FrameQuality;
  detectedCorners: Point2D[] | null;
  detectedFormat: PageFormat;
  canonicalSize300Dpi: { width: number; height: number };
  previewWarpSize: { width: number; height: number };
  homographyMatrix: number[] | null; // row-major 3x3
  homographyDeterminant: number | null;
  processingTimeMs: number;
  stageTimingsMs: {
    blur: number;
    pageDetect: number;
    homographyWarp: number;
    illumination: number;
    binarization: number;
  };
  inputImage: ImageData;
  laplacianImage: ImageData;
  cannyMorphImage: ImageData;
  warpedImage: ImageData | null;
  illuminationImage: ImageData | null;
  sauvolaImage: ImageData | null;
  niblackImage: ImageData | null;
}

export type DatasetCategory =
  | 'synthetic'
  | 'receipts'
  | 'shadows'
  | 'wrinkled_pages'
  | 'printed_text'
  | 'low_light'
  | 'angled_captures';

export interface RegressionCaseResult {
  id: string;
  label: string;
  category: DatasetCategory;
  seed: number;
  success: boolean;
  blurScore: number;
  frameQuality: FrameQuality;
  detectedFormat: PageFormat;
  cornerErrorPx: number | null;
  reprojectionErrorPx: number | null;
  processingMs: number;
  error?: string;
}

export interface BenchmarkReport {
  images_tested: number;
  detections: number;
  failures: number;
  detection_rate: number;
  blur_rejection_rate: number;
  avg_corner_error: number;
  avg_reprojection_error: number;
  avg_processing_ms: number;
}
