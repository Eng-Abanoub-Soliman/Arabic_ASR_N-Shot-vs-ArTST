/**
 * Shared TypeScript DTO contracts mirroring `api/schemas.py`.
 */

export type DecodingMode = "greedy" | "beam";

export interface HealthResponse {
  status: string;
  mock: boolean;
  device: string;
  whisper_variants: string[];
  artst_variants: string[];
}

export interface ConfigResponse {
  whisper_variants: string[];
  artst_variants: string[];
  default_whisper: string;
  default_artst: string;
  default_repetition_guard: boolean;
  max_audio_sec: number;
  max_upload_mb: number;
}

export interface ModelOutputDTO {
  raw: string;
  normalized: string;
  alternatives: string[];
  latency_sec: number | null;
  rtf: number | null;
}

export interface LatencyRowDTO {
  model: string;
  variant: string;
  decoding: string;
  latency_sec: number | null;
  rtf: number | null;
}

export interface TranscribeResponse {
  whisper: ModelOutputDTO;
  artst: ModelOutputDTO;
  status_msg: string;
  latency_rows: LatencyRowDTO[];
}

export interface BenchmarksPayload {
  columns: string[];
  rows: Array<Record<string, string | number | boolean | null>>;
}

export interface TranscribeRequest {
  audioFile: File;
  decodingMode: DecodingMode;
  numBeams: number;
  whisperVariant: string;
  artstVariant: string;
  repetitionGuard: boolean;
}
