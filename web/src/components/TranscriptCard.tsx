"use client";

import { useState } from "react";
import { Copy, Check } from "lucide-react";

interface TranscriptCardProps {
  title: string;
  subtitle?: string;
  rawText: string;
  normalizedText: string;
  alternatives: string[];
  accentClassName: string;
}

function CopyButton({ text, label }: { text: string; label: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard API can fail on non-HTTPS origins; fail silently.
    }
  };

  return (
    <button
      type="button"
      onClick={handleCopy}
      disabled={!text}
      aria-label={`Copy ${label}`}
      className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-zinc-500 transition-colors hover:bg-zinc-100 hover:text-zinc-800 disabled:cursor-not-allowed disabled:opacity-40"
    >
      {copied ? (
        <>
          <Check className="h-3 w-3 text-emerald-600" aria-hidden="true" />
          <span className="text-emerald-700">Copied</span>
        </>
      ) : (
        <>
          <Copy className="h-3 w-3" aria-hidden="true" />
          Copy
        </>
      )}
    </button>
  );
}

export function TranscriptCard({
  title,
  subtitle,
  rawText,
  normalizedText,
  alternatives,
  accentClassName,
}: TranscriptCardProps) {
  const formattedAlternatives = alternatives
    .map((item, idx) => `${idx + 1}. ${item}`)
    .join("\n");

  return (
    <section className="flex flex-col gap-3 rounded-lg border border-zinc-200 bg-white p-4 shadow-xs">
      <div className="flex items-center justify-between gap-2 border-b border-zinc-100 pb-2.5">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold text-zinc-900">
            <span className={`inline-block h-2.5 w-2.5 rounded-full ${accentClassName}`} />
            {title}
          </h2>
          {subtitle && <p className="text-xs text-zinc-500">{subtitle}</p>}
        </div>
      </div>

      <div>
        <div className="mb-1 flex items-center justify-between">
          <span className="text-xs font-medium text-zinc-700">Raw Transcription</span>
          <CopyButton text={rawText} label={`${title} raw transcription`} />
        </div>
        <textarea
          readOnly
          dir="rtl"
          lang="ar"
          rows={3}
          value={rawText}
          placeholder="—"
          aria-label={`${title} raw transcription`}
          className="arabic-output w-full resize-y rounded-md border border-zinc-200 bg-zinc-50 px-3 py-2 text-base text-zinc-900 placeholder:text-zinc-300 focus:border-orange-500 focus:outline-none"
        />
      </div>

      <div>
        <div className="mb-1 flex items-center justify-between">
          <span className="text-xs font-medium text-zinc-700">
            Normalized Transcription (Shared Protocol)
          </span>
          <CopyButton text={normalizedText} label={`${title} normalized transcription`} />
        </div>
        <textarea
          readOnly
          dir="rtl"
          lang="ar"
          rows={2}
          value={normalizedText}
          placeholder="—"
          aria-label={`${title} normalized transcription`}
          className="arabic-output w-full resize-y rounded-md border border-zinc-200 bg-zinc-50 px-3 py-2 text-base text-zinc-900 placeholder:text-zinc-300 focus:border-orange-500 focus:outline-none"
        />
      </div>

      <div>
        <div className="mb-1 flex items-center justify-between">
          <span className="text-xs font-medium text-zinc-700">Top Beam Alternatives</span>
          <CopyButton text={formattedAlternatives} label={`${title} beam alternatives`} />
        </div>
        <textarea
          readOnly
          dir="rtl"
          lang="ar"
          rows={3}
          value={formattedAlternatives}
          placeholder="Switch Decoding Mode to beam to view top-3 alternatives."
          aria-label={`${title} top beam alternatives`}
          className="arabic-output w-full resize-y rounded-md border border-zinc-200 bg-zinc-50 px-3 py-2 text-sm text-zinc-800 placeholder:text-xs placeholder:text-zinc-400 focus:border-orange-500 focus:outline-none"
        />
      </div>
    </section>
  );
}
