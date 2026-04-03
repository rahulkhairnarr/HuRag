import { useEffect, useState } from "react";
import { deleteDocument, listDocuments } from "../api/client";
import type { DocumentResponse } from "../types";

const SOURCE_ICON: Record<string, string> = {
  pdf: "📄",
  url: "🌐",
  text: "📝",
  markdown: "📋",
  code: "💻",
};

const STATUS_COLOR: Record<string, string> = {
  done: "bg-green-900 text-green-300",
  pending: "bg-gray-700 text-gray-300",
  chunking: "bg-blue-900 text-blue-300",
  noting: "bg-purple-900 text-purple-300",
  indexing: "bg-indigo-900 text-indigo-300",
  error: "bg-red-900 text-red-300",
};

export default function DocumentsPage() {
  const [docs, setDocs] = useState<DocumentResponse[]>([]);
  const [loading, setLoading] = useState(true);

  const load = () => {
    setLoading(true);
    listDocuments()
      .then(setDocs)
      .catch(console.error)
      .finally(() => setLoading(false));
  };

  useEffect(() => { load(); }, []);

  const handleDelete = async (id: string) => {
    if (!confirm("Delete this document from the knowledge base?")) return;
    await deleteDocument(id);
    setDocs((d) => d.filter((doc) => doc.id !== id));
  };

  return (
    <div className="p-6">
      <div className="flex items-center justify-between mb-6">
        <div>
          <h2 className="text-xl font-semibold text-white">Documents</h2>
          <p className="text-sm text-gray-500 mt-0.5">{docs.length} in knowledge base</p>
        </div>
        <button
          onClick={load}
          className="text-sm text-gray-400 hover:text-white bg-gray-800 hover:bg-gray-700 px-3 py-1.5 rounded-lg transition-colors"
        >
          Refresh
        </button>
      </div>

      {loading ? (
        <div className="text-gray-500 text-sm">Loading…</div>
      ) : docs.length === 0 ? (
        <div className="text-center text-gray-600 py-16">
          <p className="text-3xl mb-3">📚</p>
          <p className="font-medium">No documents yet</p>
          <p className="text-sm mt-1">Go to Ingest to add your first document</p>
        </div>
      ) : (
        <div className="space-y-2">
          {docs.map((doc) => (
            <div
              key={doc.id}
              className="flex items-center gap-4 bg-gray-800/60 border border-gray-700 rounded-xl px-4 py-3"
            >
              <span className="text-xl flex-shrink-0">
                {SOURCE_ICON[doc.source_type] ?? "📄"}
              </span>
              <div className="flex-1 min-w-0">
                <p className="text-sm font-medium text-white truncate">{doc.title}</p>
                <p className="text-xs text-gray-500 mt-0.5 truncate">{doc.source_path}</p>
              </div>
              <div className="flex items-center gap-3 flex-shrink-0">
                <span className="text-xs text-gray-500">{doc.total_chunks} chunks</span>
                <span
                  className={`text-xs px-2 py-0.5 rounded-full font-medium ${
                    STATUS_COLOR[doc.status] ?? "bg-gray-700 text-gray-300"
                  }`}
                >
                  {doc.status}
                </span>
                <button
                  onClick={() => handleDelete(doc.id)}
                  className="text-gray-600 hover:text-red-400 text-sm transition-colors"
                  title="Delete"
                >
                  ✕
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
