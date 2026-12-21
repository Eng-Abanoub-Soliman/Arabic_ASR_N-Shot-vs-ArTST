"use client";

interface StatusBannerProps {
  message: string;
  isError?: boolean;
}

export function StatusBanner({ message, isError = false }: StatusBannerProps) {
  return (
    <section
      aria-label="Transcription status"
      className="rounded-lg border border-zinc-200 bg-white p-3.5 shadow-xs"
    >
      <label
        htmlFor="asr-status-box"
        className="mb-1.5 block text-xs font-medium text-zinc-700"
      >
        Status
      </label>
      <output
        id="asr-status-box"
        role="status"
        aria-live="polite"
        className={`block w-full rounded-md border px-3 py-2 text-sm ${
          isError
            ? "border-red-200 bg-red-50 text-red-700"
            : "border-zinc-200 bg-zinc-50 text-zinc-800"
        }`}
      >
        {message}
      </output>
    </section>
  );
}
