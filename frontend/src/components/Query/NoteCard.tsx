import { useState } from "react";
import type { QueryNoteResult } from "../../types";

interface NoteCardProps {
  note: QueryNoteResult;
}

export default function NoteCard({ note }: NoteCardProps) {
  const [expanded, setExpanded] = useState(false);

  const scoreColor =
    note.score > 0.7 ? "text-green-400" : note.score > 0.4 ? "text-yellow-400" : "text-gray-400";

  return (
    <div className="bg-gray-800/60 border border-gray-700 rounded-lg overflow-hidden">
      <button
        onClick={() => setExpanded((v) => !v)}
        className="w-full flex items-start justify-between p-3 text-left gap-2 hover:bg-gray-800 transition-colors"
      >
        <div className="flex-1 min-w-0">
          <p className="text-xs font-medium text-indigo-300 leading-tight truncate">{note.title}</p>
          <p className="text-xs text-gray-400 mt-0.5 line-clamp-2 leading-relaxed">
            {note.summary}
          </p>
        </div>
        <div className="flex-shrink-0 text-right">
          <p className={`text-xs font-mono font-semibold ${scoreColor}`}>
            {note.score.toFixed(2)}
          </p>
          <p className="text-[10px] text-gray-600 mt-0.5">{expanded ? "▲" : "▼"}</p>
        </div>
      </button>

      {expanded && (
        <div className="px-3 pb-3 border-t border-gray-700/50 pt-2 space-y-2">
          <div className="text-xs text-gray-400 bg-gray-900/50 rounded p-2 leading-relaxed max-h-40 overflow-y-auto font-mono">
            {note.source_text}
          </div>
          <div className="flex items-center justify-between text-[10px] text-gray-600">
            <span>chunk {note.chunk_index}</span>
            <span>importance {note.importance_score.toFixed(2)}</span>
            <span>{note.graph_node_ids.length} graph nodes</span>
          </div>
        </div>
      )}
    </div>
  );
}
