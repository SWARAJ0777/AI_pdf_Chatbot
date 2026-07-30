"use client";

import { create } from "zustand";
import { persist } from "zustand/middleware";

export interface Document {
  id: string;
  filename: string;
  original_filename: string;
  file_size: number;
  page_count: number;
  status: string;
  progress: number;
  title?: string;
  is_favorite: boolean;
  tags: string[];
  created_at: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  citations?: Array<{
    index: number;
    page_number: number;
    document_id: string;
    text: string;
    relevance_score: number;
  }>;
  created_at: string;
}

export interface ChatSession {
  id: string;
  title: string;
  document_ids: string[];
  model: string;
  created_at: string;
  updated_at: string;
  message_count: number;
}

interface AppState {
  // Auth
  token: string | null;
  user: any | null;
  setToken: (token: string | null) => void;
  setUser: (user: any | null) => void;
  logout: () => void;

  // Documents
  documents: Document[];
  selectedDocuments: string[];
  setDocuments: (docs: Document[]) => void;
  addDocument: (doc: Document) => void;
  updateDocument: (id: string, updates: Partial<Document>) => void;
  removeDocument: (id: string) => void;
  setSelectedDocuments: (ids: string[]) => void;
  toggleDocumentSelection: (id: string) => void;

  // Chat
  currentSession: ChatSession | null;
  messages: ChatMessage[];
  isStreaming: boolean;
  setCurrentSession: (session: ChatSession | null) => void;
  setMessages: (messages: ChatMessage[]) => void;
  addMessage: (message: ChatMessage) => void;
  updateLastMessage: (content: string) => void;
  setIsStreaming: (streaming: boolean) => void;

  // UI
  sidebarOpen: boolean;
  darkMode: boolean;
  currentPage: number;
  setSidebarOpen: (open: boolean) => void;
  toggleDarkMode: () => void;
  setCurrentPage: (page: number) => void;
}

export const useStore = create<AppState>()(
  persist(
    (set, get) => ({
      // Auth
      token: null,
      user: null,
      setToken: (token) => set({ token }),
      setUser: (user) => set({ user }),
      logout: () => set({ token: null, user: null, documents: [], messages: [], currentSession: null }),

      // Documents
      documents: [],
      selectedDocuments: [],
      setDocuments: (docs) => set({ documents: docs }),
      addDocument: (doc) => set((state) => ({ documents: [doc, ...state.documents] })),
      updateDocument: (id, updates) =>
        set((state) => ({
          documents: state.documents.map((d) => (d.id === id ? { ...d, ...updates } : d)),
        })),
      removeDocument: (id) =>
        set((state) => ({
          documents: state.documents.filter((d) => d.id !== id),
          selectedDocuments: state.selectedDocuments.filter((sid) => sid !== id),
        })),
      setSelectedDocuments: (ids) => set({ selectedDocuments: ids }),
      toggleDocumentSelection: (id) =>
        set((state) => ({
          selectedDocuments: state.selectedDocuments.includes(id)
            ? state.selectedDocuments.filter((sid) => sid !== id)
            : [...state.selectedDocuments, id],
        })),

      // Chat
      currentSession: null,
      messages: [],
      isStreaming: false,
      setCurrentSession: (session) => set({ currentSession: session, messages: [] }),
      setMessages: (messages) => set({ messages }),
      addMessage: (message) =>
        set((state) => ({ messages: [...state.messages, message] })),
      updateLastMessage: (content) =>
        set((state) => {
          const msgs = [...state.messages];
          if (msgs.length > 0 && msgs[msgs.length - 1].role === "assistant") {
            msgs[msgs.length - 1].content = content;
          }
          return { messages: msgs };
        }),
      setIsStreaming: (streaming) => set({ isStreaming: streaming }),

      // UI
      sidebarOpen: true,
      darkMode: false,
      currentPage: 1,
      setSidebarOpen: (open) => set({ sidebarOpen: open }),
      toggleDarkMode: () => set((state) => ({ darkMode: !state.darkMode })),
      setCurrentPage: (page) => set({ currentPage: page }),
    }),
    {
      name: "ai-pdf-chatbot-storage",
      partialize: (state) => ({ token: state.token, user: state.user, darkMode: state.darkMode }),
    }
  )
);
