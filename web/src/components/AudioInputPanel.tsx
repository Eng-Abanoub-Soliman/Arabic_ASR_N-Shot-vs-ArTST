"use client";

import { useEffect, useRef, useState } from "react";
import { Mic, Square, Upload, Trash2, FileAudio } from "lucide-react";
import { blobToWav16kFile } from "@/lib/audioEncoder";

interface AudioInputPanelProps {
  audioFile: File | null;
  onAudioChange: (file: File | null, message?: string) => void;
  disabled?: boolean;
}

const ACCEPTED_AUDIO = ".wav,.mp3,.flac,.ogg,.m4a,.webm,.aiff";

function formatSeconds(sec: number): string {
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

export function AudioInputPanel({
  audioFile,
  onAudioChange,
  disabled = false,
}: AudioInputPanelProps) {
  const [sourceMode, setSourceMode] = useState<"microphone" | "upload">("microphone");
  const [isRecording, setIsRecording] = useState(false);
  const [isEncoding, setIsEncoding] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [dragActive, setDragActive] = useState(false);
  const [micError, setMicError] = useState<string | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<number | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Manage object URL lifecycle so switching clips never leaks browser memory.
  useEffect(() => {
    if (!audioFile) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(audioFile);
    setPreviewUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [audioFile]);

  // Cleanup microphone stream and timer if the component unmounts mid-recording.
  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, []);

  const stopTracks = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
  };

  const startRecording = async () => {
    setMicError(null);
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setMicError(
        "Microphone access is unavailable in this browser or context. Use HTTPS or switch to File Upload."
      );
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      chunksRef.current = [];

      const preferredTypes = [
        "audio/webm;codecs=opus",
        "audio/webm",
        "audio/mp4",
        "audio/ogg;codecs=opus",
      ];
      const mimeType =
        typeof MediaRecorder !== "undefined"
          ? preferredTypes.find((t) => MediaRecorder.isTypeSupported(t)) ?? ""
          : "";

      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          chunksRef.current.push(ev.data);
        }
      };

      recorder.onstop = async () => {
        if (timerRef.current !== null) {
          window.clearInterval(timerRef.current);
          timerRef.current = null;
        }
        stopTracks();
        setIsRecording(false);

        const rawBlob = new Blob(chunksRef.current, {
          type: recorder.mimeType || "audio/webm",
        });
        chunksRef.current = [];
        if (rawBlob.size === 0) {
          setMicError("Recording was empty. Please try again.");
          return;
        }
        setIsEncoding(true);
        try {
          const wavFile = await blobToWav16kFile(rawBlob, "microphone_recording.wav");
          onAudioChange(wavFile, `Microphone clip ready (${(wavFile.size / 1024).toFixed(1)} KB).`);
        } finally {
          setIsEncoding(false);
        }
      };

      setElapsedSec(0);
      setIsRecording(true);
      recorder.start();
      timerRef.current = window.setInterval(() => {
        setElapsedSec((prev) => prev + 1);
      }, 1000);
    } catch (err) {
      stopTracks();
      setIsRecording(false);
      setMicError(
        err instanceof Error
          ? `Could not access microphone: ${err.message}`
          : "Could not access microphone."
      );
    }
  };

  const stopRecording = () => {
    const recorder = mediaRecorderRef.current;
    if (recorder && recorder.state !== "inactive") {
      recorder.stop();
    }
  };

  const handleSelectedFile = (file: File | undefined) => {
    if (!file) return;
    setMicError(null);
    onAudioChange(file, `Loaded file: ${file.name} (${(file.size / 1024).toFixed(1)} KB).`);
  };

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragActive(false);
    if (disabled) return;
    const dropped = event.dataTransfer.files?.[0];
    handleSelectedFile(dropped);
  };

  return (
    <section className="flex h-full flex-col rounded-lg border border-zinc-200 bg-white p-4 shadow-xs">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <span className="text-sm font-medium text-zinc-800">
          Arabic Speech Input (16 kHz auto-resampled, capped at 30 s)
        </span>
        <div
          className="inline-flex rounded-md border border-zinc-200 bg-zinc-50 p-0.5"
          role="group"
          aria-label="Audio input source"
        >
          <button
            type="button"
            onClick={() => setSourceMode("microphone")}
            className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-xs font-medium transition-colors ${
              sourceMode === "microphone"
                ? "bg-white text-zinc-900 shadow-xs"
                : "text-zinc-600 hover:text-zinc-900"
            }`}
          >
            <Mic className="h-3.5 w-3.5" aria-hidden="true" />
            Microphone
          </button>
          <button
            type="button"
            onClick={() => setSourceMode("upload")}
            className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-xs font-medium transition-colors ${
              sourceMode === "upload"
                ? "bg-white text-zinc-900 shadow-xs"
                : "text-zinc-600 hover:text-zinc-900"
            }`}
          >
            <Upload className="h-3.5 w-3.5" aria-hidden="true" />
            Upload
          </button>
        </div>
      </div>

      {sourceMode === "microphone" ? (
        <div className="flex min-h-[168px] flex-1 flex-col items-center justify-center rounded-md border border-dashed border-zinc-300 bg-zinc-50/70 p-6 text-center">
          <div className="mb-3 flex items-center gap-3">
            {!isRecording ? (
              <button
                type="button"
                onClick={startRecording}
                disabled={disabled || isEncoding}
                className="inline-flex items-center gap-2 rounded-md bg-orange-600 px-4 py-2 text-sm font-medium text-white shadow-xs transition-colors hover:bg-orange-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Mic className="h-4 w-4" aria-hidden="true" />
                {isEncoding ? "Converting to 16 kHz WAV..." : "Record from Microphone"}
              </button>
            ) : (
              <button
                type="button"
                onClick={stopRecording}
                className="inline-flex items-center gap-2 rounded-md bg-red-600 px-4 py-2 text-sm font-medium text-white shadow-xs transition-colors hover:bg-red-700"
              >
                <Square className="h-4 w-4 fill-current" aria-hidden="true" />
                Stop Recording ({formatSeconds(elapsedSec)})
              </button>
            )}
          </div>
          <p className="text-xs text-zinc-500">
            {isRecording
              ? "Recording live audio... Click Stop when finished."
              : "Audio is converted locally in your browser to 16 kHz mono WAV before sending."}
          </p>
          {micError && (
            <p role="alert" className="mt-2.5 text-xs font-medium text-red-600">
              {micError}
            </p>
          )}
        </div>
      ) : (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            if (!disabled) setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={handleDrop}
          className={`flex min-h-[168px] flex-1 flex-col items-center justify-center rounded-md border border-dashed p-6 text-center transition-colors ${
            dragActive
              ? "border-orange-500 bg-orange-50/60"
              : "border-zinc-300 bg-zinc-50/70"
          }`}
        >
          <Upload className="mb-2 h-7 w-7 text-zinc-400" aria-hidden="true" />
          <p className="text-sm font-medium text-zinc-700">
            Drop an Arabic audio file here
          </p>
          <p className="mt-1 text-xs text-zinc-500">
            Supports WAV, MP3, FLAC, OGG, M4A, or WebM (auto-resampled to 16 kHz)
          </p>
          <input
            ref={fileInputRef}
            type="file"
            accept={ACCEPTED_AUDIO}
            disabled={disabled}
            onChange={(e) => {
              handleSelectedFile(e.target.files?.[0]);
              e.target.value = "";
            }}
            className="sr-only"
            id="audio-upload-input"
          />
          <button
            type="button"
            disabled={disabled}
            onClick={() => fileInputRef.current?.click()}
            className="mt-3 inline-flex items-center gap-1.5 rounded-md border border-zinc-300 bg-white px-3.5 py-1.5 text-xs font-medium text-zinc-800 hover:bg-zinc-50 disabled:opacity-50"
          >
            Browse Files
          </button>
        </div>
      )}

      {audioFile && previewUrl && (
        <div className="mt-3 flex flex-col gap-2 rounded-md border border-zinc-200 bg-zinc-50 p-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex min-w-0 items-center gap-2 text-xs text-zinc-700">
              <FileAudio className="h-4 w-4 shrink-0 text-orange-600" aria-hidden="true" />
              <span className="truncate font-medium">{audioFile.name}</span>
              <span className="shrink-0 text-zinc-500">
                ({(audioFile.size / 1024).toFixed(1)} KB)
              </span>
            </div>
            <button
              type="button"
              onClick={() => onAudioChange(null, "Ready. Record or upload an Arabic audio clip.")}
              disabled={disabled || isRecording}
              className="inline-flex shrink-0 items-center gap-1 rounded px-2 py-1 text-xs font-medium text-zinc-600 hover:bg-zinc-200/70 hover:text-zinc-900 disabled:opacity-50"
              aria-label="Clear audio clip"
            >
              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
              Clear
            </button>
          </div>
          <audio controls src={previewUrl} className="h-9 w-full" preload="metadata" />
        </div>
      )}
    </section>
  );
}
