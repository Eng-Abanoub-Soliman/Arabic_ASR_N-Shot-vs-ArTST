"use client";

import type { LatencyRowDTO } from "@/types/asr";

interface LatencyTableProps {
  rows: LatencyRowDTO[];
}

function formatMetric(value: number | null): string {
  if (value === null || Number.isNaN(value)) {
    return "—";
  }
  return value.toFixed(4);
}

export function LatencyTable({ rows }: LatencyTableProps) {
  return (
    <section className="rounded-lg border border-zinc-200 bg-white p-4 shadow-xs">
      <div
        tabIndex={0}
        role="region"
        aria-labelledby="latency-table-caption"
        className="table-wrapper rounded-md border border-zinc-200"
      >
        <table className="w-full min-w-[480px] text-left text-sm">
          <caption
            id="latency-table-caption"
            className="caption-top border-b border-zinc-200 bg-zinc-50 px-3.5 py-2 text-left text-xs font-semibold text-zinc-700"
          >
            Live Per-Clip Latency &amp; RTF
          </caption>
          <thead className="bg-zinc-100 text-xs font-semibold text-zinc-700">
            <tr>
              <th scope="col" className="border-b border-zinc-200 px-3.5 py-2">
                Model
              </th>
              <th scope="col" className="border-b border-zinc-200 px-3.5 py-2">
                Variant
              </th>
              <th scope="col" className="border-b border-zinc-200 px-3.5 py-2">
                Decoding
              </th>
              <th scope="col" className="border-b border-zinc-200 px-3.5 py-2 text-right">
                Latency (s)
              </th>
              <th scope="col" className="border-b border-zinc-200 px-3.5 py-2 text-right">
                RTF
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-200 bg-white">
            {rows.length === 0 ? (
              <tr>
                <td
                  colSpan={5}
                  className="px-3.5 py-5 text-center text-xs text-zinc-500"
                >
                  Run transcription to measure per-model latency and Real-Time Factor (RTF).
                </td>
              </tr>
            ) : (
              rows.map((row, idx) => (
                <tr key={`${row.model}-${row.variant}-${idx}`} className="hover:bg-zinc-50">
                  <th
                    scope="row"
                    className="whitespace-nowrap px-3.5 py-2 font-medium text-zinc-900"
                  >
                    {row.model}
                  </th>
                  <td className="whitespace-nowrap px-3.5 py-2 text-zinc-700">
                    {row.variant}
                  </td>
                  <td className="whitespace-nowrap px-3.5 py-2">
                    <span className="rounded bg-zinc-100 px-1.5 py-0.5 font-mono text-xs text-zinc-800">
                      {row.decoding}
                    </span>
                  </td>
                  <td className="whitespace-nowrap px-3.5 py-2 text-right font-mono text-zinc-800">
                    {formatMetric(row.latency_sec)}
                  </td>
                  <td className="whitespace-nowrap px-3.5 py-2 text-right font-mono text-zinc-800">
                    {formatMetric(row.rtf)}
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
