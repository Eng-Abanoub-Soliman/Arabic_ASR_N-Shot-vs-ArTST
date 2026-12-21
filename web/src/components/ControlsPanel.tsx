"use client";

import { Loader2, Play } from "lucide-react";
import type { DecodingMode } from "@/types/asr";

interface ControlsPanelProps {
  whisperChoices: string[];
  artstChoices: string[];
  whisperVariant: string;
  artstVariant: string;
  decodingMode: DecodingMode;
  numBeams: number;
  repetitionGuard: boolean;
  isSubmitting: boolean;
  elapsedSec: number;
  canTranscribe: boolean;
  onWhisperVariantChange: (value: string) => void;
  onArtstVariantChange: (value: string) => void;
  onDecodingModeChange: (value: DecodingMode) => void;
  onNumBeamsChange: (value: number) => void;
  onRepetitionGuardChange: (checked: boolean) => void;
  onTranscribe: () => void;
}

export function ControlsPanel({
  whisperChoices,
  artstChoices,
  whisperVariant,
  artstVariant,
  decodingMode,
  numBeams,
  repetitionGuard,
  isSubmitting,
  elapsedSec,
  canTranscribe,
  onWhisperVariantChange,
  onArtstVariantChange,
  onDecodingModeChange,
  onNumBeamsChange,
  onRepetitionGuardChange,
  onTranscribe,
}: ControlsPanelProps) {
  return (
    <section
      aria-label="Model and decoding controls"
      className="flex h-full flex-col gap-3.5 rounded-lg border border-zinc-200 bg-white p-4 shadow-xs"
    >
      <div>
        <label
          htmlFor="whisper-variant-select"
          className="mb-1 block text-xs font-medium text-zinc-700"
        >
          Track A — Whisper Variant
        </label>
        <select
          id="whisper-variant-select"
          value={whisperVariant}
          onChange={(e) => onWhisperVariantChange(e.target.value)}
          className="w-full rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 focus:border-orange-500 focus:ring-2 focus:ring-orange-500/20 focus:outline-none"
        >
          {whisperChoices.map((choice) => (
            <option key={choice} value={choice}>
              {choice}
            </option>
          ))}
        </select>
      </div>

      <div>
        <label
          htmlFor="artst-variant-select"
          className="mb-1 block text-xs font-medium text-zinc-700"
        >
          Track B — ArTST Variant
        </label>
        <select
          id="artst-variant-select"
          value={artstVariant}
          onChange={(e) => onArtstVariantChange(e.target.value)}
          className="w-full rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 focus:border-orange-500 focus:ring-2 focus:ring-orange-500/20 focus:outline-none"
        >
          {artstChoices.map((choice) => (
            <option key={choice} value={choice}>
              {choice}
            </option>
          ))}
        </select>
      </div>

      <fieldset className="rounded-md border border-zinc-200 bg-zinc-50/70 px-3 py-2">
        <legend className="px-1 text-xs font-medium text-zinc-700">
          Decoding Mode
        </legend>
        <div className="flex items-center gap-5 pt-0.5">
          <label className="inline-flex cursor-pointer items-center gap-2 text-sm text-zinc-800">
            <input
              type="radio"
              name="decoding-mode"
              value="greedy"
              checked={decodingMode === "greedy"}
              onChange={() => onDecodingModeChange("greedy")}
              className="h-4 w-4"
            />
            <span>greedy</span>
          </label>
          <label className="inline-flex cursor-pointer items-center gap-2 text-sm text-zinc-800">
            <input
              type="radio"
              name="decoding-mode"
              value="beam"
              checked={decodingMode === "beam"}
              onChange={() => onDecodingModeChange("beam")}
              className="h-4 w-4"
            />
            <span>beam</span>
          </label>
        </div>
      </fieldset>

      <div>
        <div className="mb-1 flex items-center justify-between text-xs">
          <label htmlFor="beam-width-slider" className="font-medium text-zinc-700">
            Beam Width (used when Decoding Mode = beam)
          </label>
          <span className="rounded bg-zinc-100 px-1.5 py-0.5 font-mono text-xs font-semibold text-zinc-800">
            {numBeams}
          </span>
        </div>
        <input
          id="beam-width-slider"
          type="range"
          min={2}
          max={10}
          step={1}
          value={numBeams}
          disabled={decodingMode !== "beam"}
          onChange={(e) => onNumBeamsChange(Number(e.target.value))}
          className="w-full cursor-pointer disabled:cursor-not-allowed disabled:opacity-45"
        />
        <div className="flex justify-between text-[10px] text-zinc-400">
          <span>2</span>
          <span>10</span>
        </div>
      </div>

      <label
        htmlFor="rep-guard-checkbox"
        className="flex cursor-pointer items-start gap-2.5 rounded-md border border-zinc-200 bg-zinc-50/70 px-3 py-2 text-xs text-zinc-800"
      >
        <input
          id="rep-guard-checkbox"
          type="checkbox"
          checked={repetitionGuard}
          onChange={(e) => onRepetitionGuardChange(e.target.checked)}
          className="mt-0.5 h-4 w-4 shrink-0"
        />
        <span>Whisper Repetition Guard (truncates 3x n-gram loops)</span>
      </label>

      <button
        type="button"
        onClick={onTranscribe}
        disabled={!canTranscribe || isSubmitting}
        className="mt-auto inline-flex w-full items-center justify-center gap-2 rounded-md bg-orange-600 px-4 py-2.5 text-sm font-semibold text-white shadow-xs transition-colors hover:bg-orange-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-orange-600 disabled:cursor-not-allowed disabled:bg-orange-300"
      >
        {isSubmitting ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            Transcribing... ({elapsedSec.toFixed(1)}s)
          </>
        ) : (
          <>
            <Play className="h-4 w-4 fill-current" aria-hidden="true" />
            Transcribe Both Models
          </>
        )}
      </button>
    </section>
  );
}
