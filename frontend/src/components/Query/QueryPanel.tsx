import { useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import { streamQuery } from "../../api/client";
import { useQueryStore } from "../../store/queryStore";
import NoteCard from "./NoteCard";

export default function QueryPanel() {
  const [input, setInput] = useState("");
  const cancelRef = useRef<(() => void) | null>(null);

  const { query, answer, notes, isStreaming, startStream, appendToken, setNotes, finishStream } =
    useQueryStore();

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isStreaming) return;

    // Cancel any existing stream
    cancelRef.current?.();

    startStream(input.trim());

    const cancel = streamQuery(input.trim(), {
      onNotes: (n, gn) => setNotes(n, gn),
      onToken: (t) => appendToken(t),
      onDone: () => finishStream(),
      onError: (err) => {
        appendToken(`\n\n*Error: ${err.message}*`);
        finishStream();
      },
    });

    cancelRef.current = cancel;
    setInput("");
  };

  return (
    <div className="flex flex-col h-full gap-4">
      {/* Answer area */}
      <div className="flex-1 overflow-y-auto bg-gray-900 rounded-xl p-4 min-h-0">
        {!query && !answer ? (
          <div className="h-full flex items-center justify-center text-gray-600 text-sm text-center">
            <div>
              <div className="text-3xl mb-2">🔍</div>
              <p>Ask anything about your ingested documents</p>
              <p className="text-xs mt-1 text-gray-700">
                Hybrid vector + graph retrieval — like a human mind
              </p>
            </div>
          </div>
        ) : (
          <div className="space-y-4">
            {query && (
              <div className="font-medium text-indigo-300 text-sm border-b border-gray-800 pb-3">
                Q: {query}
              </div>
            )}
            {answer && (
              <div className="prose prose-invert prose-sm max-w-none text-gray-200">
                <ReactMarkdown>{answer}</ReactMarkdown>
                {isStreaming && (
                  <span className="inline-block w-1.5 h-4 bg-indigo-400 animate-pulse ml-0.5 align-text-bottom" />
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Retrieved notes */}
      {notes.length > 0 && (
        <div className="flex-shrink-0 max-h-56 overflow-y-auto space-y-2">
          <p className="text-xs text-gray-500 font-semibold uppercase tracking-wider px-1">
            {notes.length} Retrieved Notes
          </p>
          {notes.map((n) => (
            <NoteCard key={n.id} note={n} />
          ))}
        </div>
      )}

      {/* Input */}
      <form onSubmit={handleSubmit} className="flex-shrink-0 flex gap-2">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask a question…"
          disabled={isStreaming}
          className="flex-1 bg-gray-800 border border-gray-700 rounded-lg px-4 py-2.5 text-sm text-white placeholder-gray-500 focus:outline-none focus:border-indigo-500 disabled:opacity-50"
        />
        <button
          type="submit"
          disabled={!input.trim() || isStreaming}
          className="px-4 py-2.5 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed text-white text-sm font-medium rounded-lg transition-colors"
        >
          {isStreaming ? "…" : "Ask"}
        </button>
      </form>
    </div>
  );
}
