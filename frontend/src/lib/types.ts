export type DatasetSummary = {
  total_image_count?: number;
  images_by_species?: Record<string, number>;
  images_by_domain?: Record<string, number>;
  images_by_split?: Record<string, number>;
  image_resolution_distribution?: Record<string, number>;
  file_size_distribution?: Record<string, number>;
  [key: string]: unknown;
};

export type DatasetImage = {
  id: string;
  image_path: string | null;
  resolved_path: string | null;
  image_filename: string | null;
  species: string[];
  domain: string;
  image_width: number | null;
  image_height: number | null;
  file_size: number | null;
  annotation_path: string | null;
  resolved_annotation_path?: string | null;
  annotation_format: string | null;
  dataset_split: string;
  source_dataset: string | null;
  capture_timestamp: string | null;
  camera_id: string | null;
};

export type GenerationImage = {
  generated_image_id: string;
  generated_image_path: string;
  source_image_id: string | null;
  source_image_path: string | null;
  species: string[];
  domain: string;
  model_checkpoint: string | null;
  generation_timestamp: string | null;
  validation_status: string | null;
  generation_settings: string | null;
};

export type ModelRecord = {
  id: string;
  name: string;
  task: "cyclegan" | "detection" | string;
  path: string;
  relative_path: string;
  size_bytes: number;
  modified_at: number;
};

export type JobRecord = {
  id: string;
  kind: string;
  status: "queued" | "running" | "completed" | "failed" | "interrupted" | string;
  created_at: string;
  updated_at: string;
  started_at?: string | null;
  completed_at?: string | null;
  result?: Record<string, unknown> | null;
  error?: string | null;
  log_path?: string | null;
};

export type ExperimentResult = {
  experiment?: string;
  synthetic_ratio_target?: number;
  synthetic_ratio_realized?: number;
  synthetic_count?: number;
  real_training_count?: number;
  night_time?: {
    aggregate_metrics?: Record<string, unknown>;
    species_wise_metrics?: Array<Record<string, unknown>>;
  };
  detection_metrics?: Record<string, unknown>;
  [key: string]: unknown;
};

export type Prediction = {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  confidence: number;
  class_id: number;
  class_name?: string | null;
};

export type SystemInfo = {
  python?: string;
  profile?: string;
  torch_available?: boolean;
  torch_version?: string;
  cuda_available?: boolean;
  gpu_names?: string[];
  torch_error?: string;
};
