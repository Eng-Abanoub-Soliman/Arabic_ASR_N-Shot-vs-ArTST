import type {
  ConfigResponse,
  HealthResponse,
  TranscribeRequest,
  TranscribeResponse,
} from "@/types/asr";

const HEALTH_TIMEOUT_MS = 10_000;
const TRANSCRIBE_TIMEOUT_MS = 120_000;

export function normalizeBaseUrl(rawUrl: string): string {
  return rawUrl.trim().replace(/\/+$/, "");
}

function buildHeaders(baseUrl: string): HeadersInit {
  if (baseUrl.includes("ngrok")) {
    return { "ngrok-skip-browser-warning": "true" };
  }
  return {};
}

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const json = (await res.json()) as { detail?: unknown };
    if (typeof json.detail === "string" && json.detail.trim()) {
      return json.detail;
    }
  } catch {
    return `HTTP ${res.status} (${res.statusText || "Error"})`;
  }
  return `HTTP ${res.status} (${res.statusText || "Error"})`;
}

function combineSignals(
  timeoutMs: number,
  externalSignal?: AbortSignal
): { signal: AbortSignal; cleanup: () => void } {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }
  const cleanup = () => {
    window.clearTimeout(timer);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", onExternalAbort);
    }
  };
  return { signal: controller.signal, cleanup };
}

export async function fetchHealth(
  baseUrl: string,
  externalSignal?: AbortSignal
): Promise<HealthResponse> {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  const { signal, cleanup } = combineSignals(HEALTH_TIMEOUT_MS, externalSignal);
  try {
    const res = await fetch(`${cleanUrl}/health`, {
      method: "GET",
      headers: buildHeaders(cleanUrl),
      signal,
      cache: "no-store",
    });
    if (!res.ok) {
      throw new Error(await parseErrorDetail(res));
    }
    return (await res.json()) as HealthResponse;
  } finally {
    cleanup();
  }
}

export async function fetchConfig(
  baseUrl: string,
  externalSignal?: AbortSignal
): Promise<ConfigResponse> {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  const { signal, cleanup } = combineSignals(HEALTH_TIMEOUT_MS, externalSignal);
  try {
    const res = await fetch(`${cleanUrl}/api/v1/config`, {
      method: "GET",
      headers: buildHeaders(cleanUrl),
      signal,
      cache: "no-store",
    });
    if (!res.ok) {
      throw new Error(await parseErrorDetail(res));
    }
    return (await res.json()) as ConfigResponse;
  } finally {
    cleanup();
  }
}

export async function transcribeAudio(
  baseUrl: string,
  params: TranscribeRequest,
  externalSignal?: AbortSignal
): Promise<TranscribeResponse> {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  const form = new FormData();
  form.append("audio", params.audioFile);
  form.append("decoding_mode", params.decodingMode);
  form.append("num_beams", String(params.numBeams));
  form.append("whisper_variant", params.whisperVariant);
  form.append("artst_variant", params.artstVariant);
  form.append("repetition_guard", String(params.repetitionGuard));

  const { signal, cleanup } = combineSignals(TRANSCRIBE_TIMEOUT_MS, externalSignal);
  try {
    const res = await fetch(`${cleanUrl}/api/v1/transcribe`, {
      method: "POST",
      headers: buildHeaders(cleanUrl),
      body: form,
      signal,
    });
    if (!res.ok) {
      throw new Error(await parseErrorDetail(res));
    }
    return (await res.json()) as TranscribeResponse;
  } finally {
    cleanup();
  }
}
