export type JobStatus =
  | "queued"
  | "validating"
  | "extracting_audio"
  | "transcribing"
  | "translating"
  | "waiting_for_review"
  | "generating_audio"
  | "aligning_audio"
  | "lip_syncing"
  | "rendering"
  | "validating_output"
  | "completed"
  | "failed"
  | "cancelled"
  | "waiting_for_resources";

export interface Segment {
  id: string;
  start: number;
  end: number;
  text: string;
  translated_text?: string | null;
  audio_path?: string | null;
  has_audio?: boolean;
  generated_duration?: number | null;
}

export interface Transcript {
  language?: string | null;
  target_language?: string | null;
  segments: Segment[];
}

export interface StageProgress {
  stage: string;
  status: string;
  progress: number;
  message?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
  duration_ms?: number | null;
}

export interface JobOptions {
  source_language: string;
  target_language: string;
  voice_mode: string;
  voice_consent: boolean;
  lipsync_model: string;
  subtitle_mode: string;
  asr_model?: string | null;
  translation_model?: string | null;
  tts_model?: string | null;
  output_resolution: string;
  quality: string;
}

export interface Job {
  job_id: string;
  status: JobStatus;
  progress: number;
  current_stage?: string | null;
  stages: StageProgress[];
  options?: JobOptions | null;
  media?: Record<string, unknown> | null;
  transcript?: Transcript | null;
  error?: string | null;
  warnings: string[];
  models_used: Record<string, string>;
  metrics: Record<string, unknown>;
  result_available: boolean;
  dubbed_audio_available?: boolean;
  is_owner?: boolean;
  created_at?: string | null;
  updated_at?: string | null;
  completed_at?: string | null;
}

export interface User {
  id: string;
  name: string;
  email: string;
}

export interface JobSummary {
  job_id: string;
  status: JobStatus;
  progress: number;
  current_stage?: string | null;
  original_filename?: string | null;
  source_language?: string | null;
  target_language?: string | null;
  lipsync_model?: string | null;
  tts_model?: string | null;
  error?: string | null;
  result_available: boolean;
  dubbed_audio_available?: boolean;
  created_at?: string | null;
  updated_at?: string | null;
  completed_at?: string | null;
}

export interface JobListResponse {
  jobs: JobSummary[];
  total: number;
  running_count: number;
  history_count: number;
}

export interface Capabilities {
  app_name: string;
  device: string;
  use_fp16: boolean;
  memory: { total_gb: number; available_gb: number; percent: number };
  disk: { total_gb: number; free_gb: number; percent: number };
  ffmpeg: { available: boolean; path?: string | null };
  ffprobe: { available: boolean; path?: string | null };
  nvidia: { available: boolean; gpus?: Array<Record<string, unknown>>; error?: string };
  torch: Record<string, unknown>;
  models: Record<string, string>;
  limits: {
    max_upload_mb: number;
    max_duration_seconds: number;
    allowed_extensions: string[];
  };
  languages: {
    primary_pair: { source: string; target: string };
    supported_source: string[];
    supported_target: string[];
    notes: string;
  };
  lipsync?: Record<string, unknown>;
}

export interface ModelRegistry {
  models: Array<Record<string, unknown>>;
  updated?: string;
}
