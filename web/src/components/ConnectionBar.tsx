"use client";

import { useState, useEffect } from "react";
import { Link2, RefreshCw, CheckCircle2, AlertCircle, Loader2 } from "lucide-react";

export type ConnectionState = "idle" | "connecting" | "connected" | "error";

interface ConnectionBarProps {
  apiUrl: string;
  connectionState: ConnectionState;
  connectionDetail: string;
  isMock: boolean;
  deviceLabel: string;
  onConnect: (url: string) => void;
}

export function ConnectionBar({
  apiUrl,
  connectionState,
  connectionDetail,
  isMock,
  deviceLabel,
  onConnect,
}: ConnectionBarProps) {
  const [draftUrl, setDraftUrl] = useState(apiUrl);

  useEffect(() => {
    setDraftUrl(apiUrl);
  }, [apiUrl]);

  const handleSubmit = (event: React.FormEvent) => {
    event.preventDefault();
    onConnect(draftUrl);
  };

  return (
    <section
      aria-label="Backend GPU connection"
      className="rounded-lg border border-zinc-200 bg-white px-4 py-3 shadow-xs"
    >
      <form
        onSubmit={handleSubmit}
        className="flex flex-col gap-2.5 sm:flex-row sm:items-center"
      >
        <div className="flex shrink-0 items-center gap-2">
          <Link2 className="h-4 w-4 text-zinc-500" aria-hidden="true" />
          <label
            htmlFor="backend-api-url"
            className="text-xs font-semibold tracking-wide text-zinc-700 uppercase"
          >
            Backend URL
          </label>
          {connectionState === "connected" && (
            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700 ring-1 ring-emerald-200">
              <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
              {isMock ? "Connected (Mock)" : `Connected (${deviceLabel})`}
            </span>
          )}
          {connectionState === "connecting" && (
            <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-700 ring-1 ring-amber-200">
              <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
              Connecting...
            </span>
          )}
          {connectionState === "error" && (
            <span className="inline-flex items-center gap-1 rounded-full bg-red-50 px-2.5 py-0.5 text-xs font-medium text-red-700 ring-1 ring-red-200">
              <AlertCircle className="h-3 w-3" aria-hidden="true" />
              Offline
            </span>
          )}
          {connectionState === "idle" && (
            <span className="inline-flex items-center rounded-full bg-zinc-100 px-2.5 py-0.5 text-xs font-medium text-zinc-600 ring-1 ring-zinc-200">
              Not Connected
            </span>
          )}
        </div>

        <input
          id="backend-api-url"
          type="url"
          value={draftUrl}
          onChange={(e) => setDraftUrl(e.target.value)}
          placeholder="https://xxxx.trycloudflare.com  or  http://127.0.0.1:8000"
          className="min-w-0 flex-1 rounded-md border border-zinc-300 bg-zinc-50 px-3 py-1.5 text-sm text-zinc-900 placeholder:text-zinc-400 focus:border-orange-500 focus:bg-white focus:ring-2 focus:ring-orange-500/20 focus:outline-none"
        />

        <button
          type="submit"
          disabled={connectionState === "connecting" || !draftUrl.trim()}
          className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-md border border-zinc-300 bg-white px-3.5 py-1.5 text-sm font-medium text-zinc-800 transition-colors hover:bg-zinc-50 disabled:cursor-not-allowed disabled:opacity-50"
        >
          <RefreshCw
            className={`h-3.5 w-3.5 ${connectionState === "connecting" ? "animate-spin" : ""}`}
            aria-hidden="true"
          />
          Connect
        </button>
      </form>

      {connectionDetail && (
        <p
          className={`mt-1.5 text-xs ${
            connectionState === "error" ? "text-red-600" : "text-zinc-500"
          }`}
        >
          {connectionDetail}
        </p>
      )}
    </section>
  );
}
