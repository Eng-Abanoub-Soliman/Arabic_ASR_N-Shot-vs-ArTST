"use client";

import { useEffect, useState } from "react";
import { ChevronRight } from "lucide-react";
import type { BenchmarksPayload } from "@/types/asr";

const NUMERIC_COLS = new Set(["train_hours", "wer", "cer", "wer_ci_lo", "wer_ci_hi", "n_clips", "rtf"]);

function formatCell(col: string, val: string | number | boolean | null | undefined): string {
  if (val === null || val === undefined) return "—";
  if (typeof val === "number") {
    if (col === "n_clips") return val.toLocaleString();
    if (col === "rtf") return val.toFixed(4);
    if (col === "train_hours") return val.toFixed(2);
    return val.toFixed(2);
  }
  return String(val);
}

export function BenchmarkAccordion() {
  const [data, setData] = useState<BenchmarksPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetch("/data/all_metrics.json")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<BenchmarksPayload>;
      })
      .then((payload) => {
        if (active) setData(payload);
      })
      .catch(() => {
        if (active) setError("Could not load static benchmark summary (all_metrics.json).");
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <details className="benchmark-details rounded-lg border border-zinc-200 bg-white shadow-xs">
      <summary className="px-4 py-3 text-sm font-medium text-zinc-800 hover:bg-zinc-50">
        <ChevronRight
          className="accordion-chevron h-4 w-4 shrink-0 text-zinc-500"
          aria-hidden="true"
        />
        <span>Phase 2 Benchmark Summary Table (all_metrics.csv)</span>
        {data && (
          <span className="ml-auto rounded-full bg-zinc-100 px-2 py-0.5 text-xs font-normal text-zinc-600">
            {data.rows.length} rows
          </span>
        )}
      </summary>

      <div className="border-t border-zinc-200 p-4">
        {error ? (
          <p className="text-sm text-red-600">{error}</p>
        ) : !data ? (
          <p className="text-sm text-zinc-500">Loading Phase 2 benchmark summary...</p>
        ) : data.rows.length === 0 ? (
          <p className="text-sm italic text-zinc-500">
            No benchmark summary rows found in results/comparison/all_metrics.csv.
          </p>
        ) : (
          <div
            tabIndex={0}
            role="region"
            aria-label="Phase 2 Benchmark Summary Table"
            className="table-wrapper rounded-md border border-zinc-200"
          >
            <table className="w-full min-w-[780px] text-left text-xs">
              <thead className="bg-zinc-100 font-semibold text-zinc-700">
                <tr>
                  {data.columns.map((col) => (
                    <th
                      key={col}
                      scope="col"
                      className={`whitespace-nowrap border-b border-zinc-200 px-3 py-2 ${
                        NUMERIC_COLS.has(col) ? "text-right" : "text-left"
                      }`}
                    >
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-200 bg-white">
                {data.rows.map((row, rowIdx) => (
                  <tr
                    key={`${row.model_name}-${row.test_key}-${row.decoding_mode}-${rowIdx}`}
                    className="hover:bg-zinc-50"
                  >
                    {data.columns.map((col, colIdx) => {
                      const val = formatCell(col, row[col]);
                      if (colIdx === 0) {
                        return (
                          <th
                            key={col}
                            scope="row"
                            className="sticky left-0 whitespace-nowrap bg-white px-3 py-1.5 font-mono font-medium text-zinc-900"
                          >
                            {val}
                          </th>
                        );
                      }
                      return (
                        <td
                          key={col}
                          className={`whitespace-nowrap px-3 py-1.5 ${
                            NUMERIC_COLS.has(col)
                              ? "text-right font-mono text-zinc-800"
                              : "text-zinc-700"
                          }`}
                        >
                          {val}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </details>
  );
}
