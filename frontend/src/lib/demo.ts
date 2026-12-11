import type {
  DatasetImage,
  DatasetSummary,
  ExperimentResult,
  GenerationImage,
  JobRecord,
  ModelRecord,
  SystemInfo,
} from "./types";

export const demoSummary: DatasetSummary = {
  total_image_count: 18426,
  images_by_species: {
    Elephant: 4120,
    Zebra: 3580,
    Giraffe: 2480,
    Lion: 1320,
    "Wildebeest": 2900,
    Other: 4026,
  },
  images_by_domain: { day: 11240, night: 7186 },
  images_by_split: { train: 12900, validation: 2760, test: 2766 },
};

export const demoImages: DatasetImage[] = [
  {
    id: "demo-1",
    image_path: null,
    resolved_path: null,
    image_filename: "camera_0148_2307.jpg",
    species: ["Elephant"],
    domain: "night",
    image_width: 1280,
    image_height: 720,
    file_size: 248_120,
    annotation_path: null,
    annotation_format: "image_level",
    dataset_split: "test",
    source_dataset: "Illustrative sample",
    capture_timestamp: "2025-11-18 22:41",
    camera_id: "CAM-0148",
  },
  {
    id: "demo-2",
    image_path: null,
    resolved_path: null,
    image_filename: "camera_0032_0841.jpg",
    species: ["Zebra"],
    domain: "day",
    image_width: 1920,
    image_height: 1080,
    file_size: 510_240,
    annotation_path: null,
    annotation_format: "image_level",
    dataset_split: "train",
    source_dataset: "Illustrative sample",
    capture_timestamp: "2025-11-19 08:14",
    camera_id: "CAM-0032",
  },
  {
    id: "demo-3",
    image_path: null,
    resolved_path: null,
    image_filename: "camera_0081_0012.jpg",
    species: ["Lion"],
    domain: "night",
    image_width: 1280,
    image_height: 720,
    file_size: 192_480,
    annotation_path: null,
    annotation_format: "image_level",
    dataset_split: "validation",
    source_dataset: "Illustrative sample",
    capture_timestamp: "2025-11-20 01:12",
    camera_id: "CAM-0081",
  },
];

export const demoModels: ModelRecord[] = [
  {
    id: "demo-cycle",
    name: "CycleGAN · illustrative",
    task: "cyclegan",
    path: "",
    relative_path: "demo/cyclegan",
    size_bytes: 0,
    modified_at: 0,
  },
  {
    id: "demo-yolo",
    name: "YOLO · illustrative",
    task: "detection",
    path: "",
    relative_path: "demo/detection",
    size_bytes: 0,
    modified_at: 0,
  },
];

export const demoJobs: JobRecord[] = [
  {
    id: "demo-job-01",
    kind: "training_baseline",
    status: "completed",
    created_at: "2025-11-20T14:10:00Z",
    updated_at: "2025-11-20T16:42:00Z",
    completed_at: "2025-11-20T16:42:00Z",
    result: { label: "Illustrative demonstration record" },
  },
];

export const demoExperiments: ExperimentResult[] = [
  {
    experiment: "Real only",
    synthetic_ratio_target: 0,
    synthetic_ratio_realized: 0,
    synthetic_count: 0,
    real_training_count: 2400,
    night_time: {
      aggregate_metrics: {
        precision: 0.71,
        recall: 0.63,
        f1: 0.67,
        map50: 0.68,
        map50_95: 0.42,
      },
      species_wise_metrics: [],
    },
  },
  {
    experiment: "Real + 25% synthetic",
    synthetic_ratio_target: 0.25,
    synthetic_ratio_realized: 0.24,
    synthetic_count: 576,
    real_training_count: 2400,
    night_time: {
      aggregate_metrics: {
        precision: 0.74,
        recall: 0.67,
        f1: 0.7,
        map50: 0.72,
        map50_95: 0.45,
      },
      species_wise_metrics: [],
    },
  },
  {
    experiment: "Real + 50% synthetic",
    synthetic_ratio_target: 0.5,
    synthetic_ratio_realized: 0.49,
    synthetic_count: 1176,
    real_training_count: 2400,
    night_time: {
      aggregate_metrics: {
        precision: 0.72,
        recall: 0.69,
        f1: 0.7,
        map50: 0.71,
        map50_95: 0.44,
      },
      species_wise_metrics: [],
    },
  },
];

export const demoExperimentComparison = {
  comparisons_vs_real_only: {
    "real_plus_25_percent": {
      image_count: 118,
      metrics: {
        f1: { sample_count: 118, mean_difference: 0.03, confidence_interval: { lower: 0.005, upper: 0.055 }, effect: "improved" },
      },
    },
  },
  results: demoExperiments,
};

export const demoGeneratedImages: GenerationImage[] = [];

export const demoSystem: SystemInfo = {
  python: "3.11+",
  profile: "demo",
  torch_available: true,
  torch_version: "Illustrative",
  cuda_available: false,
  gpu_names: [],
};
