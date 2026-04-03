import { useState } from "react";
import IngestForm from "../components/Ingestion/IngestForm";
import type { IngestResponse } from "../types";

export default function IngestPage() {
  const [history, setHistory] = useState<IngestResponse[]>([]);

  return (
    <div className="p-6 max-w-2xl mx-auto">
      <h2 className="text-xl font-semibold text-white mb-1">Ingest Documents</h2>
      <p className="text-sm text-gray-500 mb-6">
        Add PDFs, web pages, markdown notes, or code files to your knowledge base.
        Each document is parsed, chunked, and converted into Retrieval Notes — then
        linked into your Visual Memory graph.
      </p>
      <IngestForm onSuccess={(r) => setHistory((h) => [r, ...h])} />

      {history.length > 0 && (
        <div className="mt-6">
          <h3 className="text-sm font-semibold text-gray-400 uppercase tracking-wider mb-3">
            Recent ingestions
          </h3>
          <div className="space-y-2">
            {history.map((r, i) => (
              <div
                key={i}
                className="flex items-center justify-between bg-gray-800/60 border border-gray-700 rounded-lg px-4 py-2.5 text-sm"
              >
                <span className="text-gray-300 font-mono text-xs">{r.document_id}</span>
                <span
                  className={`text-xs font-medium px-2 py-0.5 rounded-full ${
                    r.status === "done" || r.status === "already_indexed"
                      ? "bg-green-900 text-green-300"
                      : r.status === "queued"
                      ? "bg-yellow-900 text-yellow-300"
                      : "bg-red-900 text-red-300"
                  }`}
                >
                  {r.status}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
