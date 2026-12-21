"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { AudioInputPanel } from "@/components/AudioInputPanel";
import { BenchmarkAccordion } from "@/components/BenchmarkAccordion";
import { ConnectionBar, type ConnectionState } from "@/components/ConnectionBar";
import { ControlsPanel } from "@/components/ControlsPanel";
import { LatencyTable } from "@/components/LatencyTable";
import { StatusBanner } from "@/components/StatusBanner";
import { TranscriptCard } from "@/components/TranscriptCard";
import {
  fetchConfig,
  fetchHealth,
  normalizeBaseUrl,
  transcribeAudio,
} from "@/lib/apiClient";
import type { DecodingMode, LatencyRowDTO, ModelOutputDTO } from "@/types/asr";

const STORAGE_KEY = "arabic_asr_backend_url";
const DEFAULT_WHISPER_CHOICES = ["0h (zero-shot)"];
const DEFAULT_ARTST_CHOICES = ["0-shot"];

const EMPTY_OUTPUT: ModelOutputDTO = {
  raw: "",
  normalized: "",
  alternatives: [],
  latency_sec: null,
  rtf: null,
};

export default function HomePage() {
  const [apiUrl, setApiUrl] = useState("");
  const [connectionState, setConnectionState] = useState<ConnectionState>("idle");
  const [connectionDetail, setConnectionDetail] = useState(
    "Start notebooks/05_launch_api_backend.ipynb in Colab and paste its trycloudflare.com URL above."
  );
  const [isMockBackend, setIsMockBackend] = useState(false);
  const [deviceLabel, setDeviceLabel] = useState("gpu");

  const [whisperChoices, setWhisperChoices] = useState<string[]>(DEFAULT_WHISPER_CHOICES);
  const [artstChoices, setArtstChoices] = useState<string[]>(DEFAULT_ARTST_CHOICES);
  const [whisperVariant, setWhisperVariant] = useState<string>(DEFAULT_WHISPER_CHOICES[0]);
  const [artstVariant, setArtstVariant] = useState<string>(DEFAULT_ARTST_CHOICES[0]);
  const [decodingMode, setDecodingMode] = useState<DecodingMode>("greedy");
  const [numBeams, setNumBeams] = useState<number>(5);
  const [repetitionGuard, setRepetitionGuard] = useState<boolean>(true);

  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [statusMsg, setStatusMsg] = useState("Ready. Record or upload an Arabic audio clip.");
  const [statusIsError, setStatusIsError] = useState(false);

  const [whisperOutput, setWhisperOutput] = useState<ModelOutputDTO>(EMPTY_OUTPUT);
  const [artstOutput, setArtstOutput] = useState<ModelOutputDTO>(EMPTY_OUTPUT);
  const [latencyRows, setLatencyRows] = useState<LatencyRowDTO[]>([]);

  const [isSubmitting, setIsSubmitting] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const submitTimerRef = useRef<number | null>(null);

  const connectToBackend = useCallback(async (rawUrl: string) => {
    const clean = normalizeBaseUrl(rawUrl);
    if (!clean) {
      setConnectionState("idle");
      setConnectionDetail("Enter a backend URL to connect.");
      return;
    }

    setApiUrl(clean);
    setConnectionState("connecting");
    setConnectionDetail(`Checking ${clean}/health ...`);

    try {
      const [health, cfg] = await Promise.all([
        fetchHealth(clean),
        fetchConfig(clean),
      ]);

      setConnectionState("connected");
      setIsMockBackend(health.mock);
      setDeviceLabel(health.device.toUpperCase());
      setConnectionDetail(
        `Synced ${cfg.whisper_variants.length} Whisper variant(s) and ${cfg.artst_variants.length} ArTST variant(s).`
      );

      setWhisperChoices(cfg.whisper_variants);
      setArtstChoices(cfg.artst_variants);
      setWhisperVariant(cfg.default_whisper);
      setArtstVariant(cfg.default_artst);
      setRepetitionGuard(cfg.default_repetition_guard);

      try {
        window.localStorage.setItem(STORAGE_KEY, clean);
      } catch {
        // Ignore storage quota/privacy restrictions.
      }
    } catch (err) {
      setConnectionState("error");
      const msg =
        err instanceof Error ? err.message : "Could not reach backend /health endpoint.";
      setConnectionDetail(
        `Failed to connect to ${clean}: ${msg}. Verify the Colab cell is still running.`
      );
    }
  }, []);

  // Resolve backend URL on mount: ?api= query param > localStorage > NEXT_PUBLIC_API_BASE_URL.
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const fromQuery = params.get("api");
    let saved = "";
    try {
      saved = window.localStorage.getItem(STORAGE_KEY) || "";
    } catch {
      saved = "";
    }
    const fromEnv = process.env.NEXT_PUBLIC_API_BASE_URL || "";
    const initial = normalizeBaseUrl(fromQuery || saved || fromEnv);
    if (initial) {
      void connectToBackend(initial);
    }
  }, [connectToBackend]);

  useEffect(() => {
    return () => {
      if (submitTimerRef.current !== null) {
        window.clearInterval(submitTimerRef.current);
      }
    };
  }, []);

  const handleAudioChange = (file: File | null, msg?: string) => {
    setAudioFile(file);
    if (msg) {
      setStatusMsg(msg);
      setStatusIsError(false);
    }
  };

  const handleTranscribe = async () => {
    if (!audioFile) {
      setStatusMsg("No audio provided. Record via microphone or upload an audio file.");
      setStatusIsError(true);
      return;
    }
    if (connectionState !== "connected" || !apiUrl) {
      setStatusMsg("Backend is not connected. Paste your Colab tunnel URL above and click Connect.");
      setStatusIsError(true);
      return;
    }

    setIsSubmitting(true);
    setStatusIsError(false);
    setStatusMsg("Running Whisper and ArTST side-by-side...");
    setElapsedSec(0);
    const startedAt = performance.now();
    submitTimerRef.current = window.setInterval(() => {
      setElapsedSec((performance.now() - startedAt) / 1000);
    }, 100);

    try {
      const response = await transcribeAudio(apiUrl, {
        audioFile,
        decodingMode,
        numBeams,
        whisperVariant,
        artstVariant,
        repetitionGuard,
      });

      setWhisperOutput(response.whisper);
      setArtstOutput(response.artst);
      setLatencyRows(response.latency_rows);
      setStatusMsg(response.status_msg);
      setStatusIsError(false);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Transcription request failed.";
      setStatusMsg(`Error: ${message}`);
      setStatusIsError(true);
    } finally {
      if (submitTimerRef.current !== null) {
        window.clearInterval(submitTimerRef.current);
        submitTimerRef.current = null;
      }
      setIsSubmitting(false);
    }
  };

  const canTranscribe = Boolean(audioFile) && connectionState === "connected";

  return (
    <main className="mx-auto flex w-full max-w-6xl flex-col gap-4 px-4 py-6 sm:px-6">
      <header className="space-y-1">
        <h1 className="text-2xl font-bold tracking-tight text-zinc-900 sm:text-3xl">
          Arabic ASR Live Demo — N-Shot Whisper vs. ArTST
        </h1>
        <p className="text-sm text-zinc-600">
          Record Arabic speech or upload an audio clip to compare{" "}
          <strong className="font-semibold text-zinc-900">
            Track A (<code className="rounded bg-zinc-200/70 px-1 py-0.5 font-mono text-xs">openai/whisper-small</code>)
          </strong>{" "}
          and{" "}
          <strong className="font-semibold text-zinc-900">
            Track B (<code className="rounded bg-zinc-200/70 px-1 py-0.5 font-mono text-xs">MBZUAI/artst_asr</code>)
          </strong>{" "}
          side by side with shared normalization and latency metrics.
        </p>
      </header>

      <ConnectionBar
        apiUrl={apiUrl}
        connectionState={connectionState}
        connectionDetail={connectionDetail}
        isMock={isMockBackend}
        deviceLabel={deviceLabel}
        onConnect={(url) => void connectToBackend(url)}
      />

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <AudioInputPanel
            audioFile={audioFile}
            onAudioChange={handleAudioChange}
            disabled={isSubmitting}
          />
        </div>
        <div className="lg:col-span-1">
          <ControlsPanel
            whisperChoices={whisperChoices}
            artstChoices={artstChoices}
            whisperVariant={whisperVariant}
            artstVariant={artstVariant}
            decodingMode={decodingMode}
            numBeams={numBeams}
            repetitionGuard={repetitionGuard}
            isSubmitting={isSubmitting}
            elapsedSec={elapsedSec}
            canTranscribe={canTranscribe}
            onWhisperVariantChange={setWhisperVariant}
            onArtstVariantChange={setArtstVariant}
            onDecodingModeChange={setDecodingMode}
            onNumBeamsChange={setNumBeams}
            onRepetitionGuardChange={setRepetitionGuard}
            onTranscribe={() => void handleTranscribe()}
          />
        </div>
      </div>

      <StatusBanner message={statusMsg} isError={statusIsError} />

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <TranscriptCard
          title="Track A — Whisper-small"
          subtitle={`Selected variant: ${whisperVariant}`}
          rawText={whisperOutput.raw}
          normalizedText={whisperOutput.normalized}
          alternatives={whisperOutput.alternatives}
          accentClassName="bg-orange-500"
        />
        <TranscriptCard
          title="Track B — ArTST (SpeechT5)"
          subtitle={`Selected variant: ${artstVariant}`}
          rawText={artstOutput.raw}
          normalizedText={artstOutput.normalized}
          alternatives={artstOutput.alternatives}
          accentClassName="bg-sky-600"
        />
      </div>

      <LatencyTable rows={latencyRows} />

      <BenchmarkAccordion />

      <footer className="pb-4 pt-1 text-center text-xs text-zinc-500">
        Speech Recognition System — Phase 2 · Faculty of Engineering, Alexandria University
      </footer>
    </main>
  );
}
