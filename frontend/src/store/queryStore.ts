import { create } from "zustand";
import type { QueryNoteResult } from "../types";

interface QueryState {
  query: string;
  answer: string;
  notes: QueryNoteResult[];
  graphNodesUsed: string[];
  isStreaming: boolean;
  setQuery: (q: string) => void;
  startStream: (query: string) => void;
  appendToken: (token: string) => void;
  setNotes: (notes: QueryNoteResult[], graphNodes: string[]) => void;
  finishStream: () => void;
  reset: () => void;
}

export const useQueryStore = create<QueryState>((set) => ({
  query: "",
  answer: "",
  notes: [],
  graphNodesUsed: [],
  isStreaming: false,

  setQuery: (q) => set({ query: q }),

  startStream: (query) =>
    set({ query, answer: "", notes: [], graphNodesUsed: [], isStreaming: true }),

  appendToken: (token) => set((s) => ({ answer: s.answer + token })),

  setNotes: (notes, graphNodes) =>
    set({ notes, graphNodesUsed: graphNodes }),

  finishStream: () => set({ isStreaming: false }),

  reset: () =>
    set({ query: "", answer: "", notes: [], graphNodesUsed: [], isStreaming: false }),
}));
