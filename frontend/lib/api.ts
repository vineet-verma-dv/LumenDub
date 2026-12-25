import type { Capabilities, Job, JobListResponse, ModelRegistry, User } from "@/types/job";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "";

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: {
        ...(init?.headers || {}),
      },
      credentials: "include",
      cache: "no-store",
    });
  } catch {
    throw new Error("Failed to fetch");
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || JSON.stringify(body);
    } catch {
      /* ignore */
    }
    throw new ApiError(typeof detail === "string" ? detail : JSON.stringify(detail), res.status);
  }
  if (res.status === 204) return undefined as T;
  const ct = res.headers.get("content-type") || "";
  if (ct.includes("application/json")) return res.json();
  return res as unknown as T;
}

function postJson<T>(path: string, body: unknown) {
  return request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export function getMe() {
  return request<User>("/api/auth/me");
}

export function signUp(name: string, email: string, password: string) {
  return postJson<User>("/api/auth/signup", { name, email, password });
}

export function signIn(email: string, password: string) {
  return postJson<User>("/api/auth/signin", { email, password });
}

export function signOut() {
  return request<{ status: string }>("/api/auth/signout", { method: "POST" });
}

export function health() {
  return request<{ status: string }>("/api/health");
}

export function getCapabilities() {
  return request<Capabilities>("/api/system/capabilities");
}

export function getModels() {
  return request<ModelRegistry>("/api/models");
}

export function getJob(jobId: string) {
  return request<Job>(`/api/jobs/${jobId}`);
}

export function listJobs(bucket?: "running" | "history", limit = 100) {
  const q = new URLSearchParams();
  if (bucket) q.set("bucket", bucket);
  q.set("limit", String(limit));
  const qs = q.toString();
  return request<JobListResponse>(`/api/jobs${qs ? `?${qs}` : ""}`);
}

export async function createJob(form: FormData) {
  return request<{ job_id: string; status: string; message: string }>("/api/jobs", {
    method: "POST",
    body: form,
  });
}

export function updateTranscript(jobId: string, body: unknown) {
  return request<Job>(`/api/jobs/${jobId}/transcript`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export function continueJob(jobId: string) {
  return request<Job>(`/api/jobs/${jobId}/continue`, { method: "POST" });
}

export function resumeJob(jobId: string) {
  return request<Job>(`/api/jobs/${jobId}/resume`, { method: "POST" });
}

export function cancelJob(jobId: string) {
  return request<Job>(`/api/jobs/${jobId}/cancel`, { method: "POST" });
}

export function deleteJob(jobId: string) {
  return request<{ status: string }>(`/api/jobs/${jobId}`, { method: "DELETE" });
}

export function resultUrl(jobId: string) {
  return `${API_BASE}/api/jobs/${jobId}/result`;
}

export function originalUrl(jobId: string) {
  return `${API_BASE}/api/jobs/${jobId}/original`;
}

export function dubbedAudioUrl(jobId: string) {
  return `${API_BASE}/api/jobs/${jobId}/dubbed-audio`;
}

export function segmentAudioUrl(jobId: string, segmentId: string) {
  return `${API_BASE}/api/jobs/${jobId}/audio/${segmentId}`;
}
