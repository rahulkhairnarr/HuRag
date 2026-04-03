import { useRef, useState } from "react";
import { ingestFile, ingestText, ingestURL } from "../../api/client";
import type { IngestResponse } from "../../types";

type Tab = "file" | "url" | "text";

interface IngestFormProps {
  onSuccess?: (result: IngestResponse) => void;
}

export default function IngestForm({ onSuccess }: IngestFormProps) {
  const [tab, setTab] = useState<Tab>("file");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  // File tab state
  const [file, setFile] = useState<File | null>(null);
  const [fileTitle, setFileTitle] = useState("");

  // URL tab state
  const [url, setUrl] = useState("");
  const [urlTitle, setUrlTitle] = useState("");

  // Text tab state
  const [content, setContent] = useState("");
  const [textTitle, setTextTitle] = useState("");
  const [sourceType, setSourceType] = useState<"text" | "markdown" | "code">("text");
  const [language, setLanguage] = useState("");

  const reset = () => {
    setError(null);
    setSuccess(null);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    reset();
    setLoading(true);

    try {
      let result: IngestResponse;

      if (tab === "file") {
        if (!file) throw new Error("No file selected");
        result = await ingestFile(file, fileTitle || undefined);
      } else if (tab === "url") {
        if (!url.trim()) throw new Error("URL is required");
        result = await ingestURL(url.trim(), urlTitle || undefined);
      } else {
        if (!content.trim()) throw new Error("Content is required");
        if (!textTitle.trim()) throw new Error("Title is required");
        result = await ingestText(
          content,
          textTitle,
          sourceType,
          language || undefined
        );
      }

      setSuccess(
        result.status === "already_indexed"
          ? "Document already indexed ✓"
          : "Ingestion complete ✓"
      );
      onSuccess?.(result);

      // Reset form
      setFile(null);
      setUrl("");
      setContent("");
      setTextTitle("");
      setUrlTitle("");
      setFileTitle("");
      if (fileRef.current) fileRef.current.value = "";
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const tabs: { id: Tab; label: string }[] = [
    { id: "file", label: "Upload File" },
    { id: "url", label: "From URL" },
    { id: "text", label: "Paste Text" },
  ];

  return (
    <div className="bg-gray-900 rounded-xl p-6">
      {/* Tabs */}
      <div className="flex gap-1 mb-5 bg-gray-800 p-1 rounded-lg">
        {tabs.map((t) => (
          <button
            key={t.id}
            onClick={() => { setTab(t.id); reset(); }}
            className={`flex-1 py-1.5 text-sm rounded-md font-medium transition-colors ${
              tab === t.id
                ? "bg-indigo-600 text-white"
                : "text-gray-400 hover:text-white"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      <form onSubmit={handleSubmit} className="space-y-4">
        {/* File tab */}
        {tab === "file" && (
          <>
            <div
              onClick={() => fileRef.current?.click()}
              className="border-2 border-dashed border-gray-700 rounded-lg p-8 text-center cursor-pointer hover:border-indigo-500 transition-colors"
            >
              <input
                ref={fileRef}
                type="file"
                className="hidden"
                accept=".pdf,.txt,.md,.markdown,.py,.js,.ts,.tsx,.jsx,.go,.rs,.java,.cpp,.c,.cs"
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              />
              {file ? (
                <p className="text-sm text-indigo-300 font-medium">{file.name}</p>
              ) : (
                <div className="text-gray-500 text-sm">
                  <p className="text-2xl mb-2">📄</p>
                  <p>Click to select a file</p>
                  <p className="text-xs mt-1">PDF, Markdown, Text, Code</p>
                </div>
              )}
            </div>
            <input
              value={fileTitle}
              onChange={(e) => setFileTitle(e.target.value)}
              placeholder="Title (optional, defaults to filename)"
              className="w-full bg-gray-800 border border-gray-700 rounded-lg px-4 py-2 text-sm text-white placeholder-gray-500 focus:outline-none focus:border-indigo-500"
            />
          </>
        )}

        {/* URL tab */}
        {tab === "url" && (
          <>
            <input
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              placeholder="https://example.com/article"
              type="url"
              required
              className="w-full bg-gray-800 border border-gray-700 rounded-lg px-4 py-2 text-sm text-white placeholder-gray-500 focus:outline-none focus:border-indigo-500"
            />
            <input
              value={urlTitle}
              onChange={(e) => setUrlTitle(e.target.value)}
              placeholder="Title (optional, defaults to page title)"
              className="w-full bg-gray-800 border border-gray-700 rounded-lg px-4 py-2 text-sm text-white placeholder-gray-500 focus:outline-none focus:border-indigo-500"
            />
          </>
        )}

        {/* Text tab */}
        {tab === "text" && (
          <>
            <input
              value={textTitle}
              onChange={(e) => setTextTitle(e.target.value)}
              placeholder="Title *"
              required
              className="w-full bg-gray-800 border border-gray-700 rounded-lg px-4 py-2 text-sm text-white placeholder-gray-500 focus:outline-none focus:border-indigo-500"
            />
            <div className="flex gap-2">
              <select
                value={sourceType}
                onChange={(e) => setSourceType(e.target.value as typeof sourceType)}
                className="bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-indigo-500"
              >
                <option value="text">Plain text</option>
                <option value="markdown">Markdown</option>
                <option value="code">Code</option>
              </select>
              {sourceType === "code" && (
                <input
                  value={language}
                  onChange={(e) => setLanguage(e.target.value)}
                  placeholder="Language (e.g. python)"
                  className="flex-1 bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white placeholder-gray-500 focus:outline-none focus:border-indigo-500"
                />
              )}
            </div>
            <textarea
              value={content}
              onChange={(e) => setContent(e.target.value)}
              placeholder="Paste your content here…"
              required
              rows={8}
              className="w-full bg-gray-800 border border-gray-700 rounded-lg px-4 py-2 text-sm text-white placeholder-gray-500 focus:outline-none focus:border-indigo-500 resize-y font-mono"
            />
          </>
        )}

        {/* Feedback */}
        {error && (
          <p className="text-sm text-red-400 bg-red-900/20 border border-red-800 rounded-lg px-3 py-2">
            {error}
          </p>
        )}
        {success && (
          <p className="text-sm text-green-400 bg-green-900/20 border border-green-800 rounded-lg px-3 py-2">
            {success}
          </p>
        )}

        <button
          type="submit"
          disabled={loading}
          className="w-full py-2.5 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed text-white text-sm font-medium rounded-lg transition-colors"
        >
          {loading ? "Processing…" : "Ingest"}
        </button>
      </form>
    </div>
  );
}
