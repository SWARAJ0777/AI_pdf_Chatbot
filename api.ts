"use client";

import axios from "axios";
import { useStore } from "./store";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/api/v1";

const api = axios.create({
  baseURL: API_BASE,
  headers: {
    "Content-Type": "application/json",
  },
});

api.interceptors.request.use((config) => {
  const token = useStore.getState().token;
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

api.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response?.status === 401) {
      useStore.getState().logout();
      window.location.href = "/auth/login";
    }
    return Promise.reject(error);
  }
);

export default api;

export const authApi = {
  login: (email: string, password: string) =>
    api.post("/auth/login", { username: email, password }),
  register: (email: string, password: string, full_name?: string) =>
    api.post("/auth/register", { email, password, full_name }),
  me: () => api.get("/auth/me"),
};

export const documentApi = {
  list: (page = 1, limit = 20) =>
    api.get(`/documents/?page=${page}&limit=${limit}`),
  upload: (file: File, onProgress?: (progress: number) => void) => {
    const formData = new FormData();
    formData.append("file", file);
    return api.post("/documents/upload", formData, {
      headers: { "Content-Type": "multipart/form-data" },
      onUploadProgress: (progressEvent) => {
        if (onProgress && progressEvent.total) {
          onProgress(Math.round((progressEvent.loaded * 100) / progressEvent.total));
        }
      },
    });
  },
  delete: (id: string) => api.delete(`/documents/${id}`),
  toggleFavorite: (id: string) => api.patch(`/documents/${id}/favorite`),
  getPageImage: (id: string, page: number) =>
    `${API_BASE}/documents/${id}/page/${page}`,
};

export const chatApi = {
  createSession: (documentIds: string[], title?: string) =>
    api.post("/chat/sessions", { document_ids: documentIds, title }),
  listSessions: () => api.get("/chat/sessions"),
  getMessages: (sessionId: string) =>
    api.get(`/chat/sessions/${sessionId}/messages`),
  sendMessage: (sessionId: string, message: string, documentIds?: string[]) =>
    api.post(`/chat/sessions/${sessionId}/messages`, {
      message,
      document_ids: documentIds,
    }),
  summarize: (sessionId: string) =>
    api.post(`/chat/summarize/${sessionId}`),
  compare: (sessionId: string) =>
    api.post(`/chat/compare/${sessionId}`),
  flashcards: (sessionId: string) =>
    api.post(`/chat/flashcards/${sessionId}`),
  quiz: (sessionId: string) =>
    api.post(`/chat/quiz/${sessionId}`),
};

export const dashboardApi = {
  stats: () => api.get("/dashboard/stats"),
  usage: (days = 30) => api.get(`/dashboard/usage?days=${days}`),
};
