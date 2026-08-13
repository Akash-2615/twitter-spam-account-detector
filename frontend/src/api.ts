export type PredictionResult = {
  model_used: string;
  account_type: "Genuine" | "Spam";
  spam_probability: number;
  genuine_probability: number;
  confidence: number;
  reliable: boolean;
  threshold: number;
  features?: Record<string, number>;
  all_results?: Array<{
    model: string;
    prediction: string;
    genuine_probability: number;
    spam_probability: number;
    confidence: number;
    test_accuracy: number;
    selected?: boolean;
  }>;
  selection_reason?: string;
  vote_summary?: { spam: number; genuine: number; total: number };
  feature_influence?: Array<{
    feature: string;
    value: number;
    contribution: number;
    "influence_%": number;
    pushes_toward: string;
    meaning: string;
  }>;
};

export type ProfileCard = {
  id?: string;
  name?: string;
  screen_name?: string;
  description?: string;
  location?: string | null;
  url?: string | null;
  profile_image_url?: string;
  created_at?: string;
  verified?: boolean;
  protected?: boolean;
  metrics: {
    statuses_count: number;
    followers_count: number;
    friends_count: number;
    favourites_count: number;
    listed_count: number;
  };
  engineered_highlights?: Record<string, number | undefined>;
  field_notes?: string[];
};

export type MonitorAccount = {
  screen_name: string;
  added_at?: string;
  updated_at?: string;
  status: string;
  error?: string | null;
  account_type?: "Genuine" | "Spam";
  spam_probability?: number;
  genuine_probability?: number;
  confidence?: number;
  reliable?: boolean;
  model_used?: string;
  profile?: ProfileCard;
  feature_influence?: PredictionResult["feature_influence"];
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || data.message || `Request failed (${res.status})`);
  }
  return data as T;
}

export const api = {
  health: () => request<{ ok: boolean; models_ready: boolean; twitter_configured: boolean }>("/api/health"),
  overview: () => request<any>("/api/overview"),
  features: () => request<any>("/api/features/summary"),
  models: () => request<any>("/api/models/comparison"),
  importance: () => request<any>("/api/importance"),
  samples: () => request<{ rows: any[] }>("/api/samples"),
  predictManual: (body: Record<string, unknown>) =>
    request<{ result: PredictionResult }>("/api/predict/manual", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  twitterLookup: (username: string) =>
    request<{
      profile: ProfileCard;
      features: Record<string, number>;
      result: PredictionResult;
      raw_profile: Record<string, unknown>;
    }>("/api/twitter/lookup", {
      method: "POST",
      body: JSON.stringify({ username }),
    }),
  monitor: () => request<any>("/api/monitor"),
  monitorAdd: (username: string) =>
    request<{ account: MonitorAccount; monitor: any }>("/api/monitor/add", {
      method: "POST",
      body: JSON.stringify({ username }),
    }),
  monitorRemove: (username: string) =>
    request<{ monitor: any }>(`/api/monitor/${encodeURIComponent(username)}`, {
      method: "DELETE",
    }),
  monitorRefresh: () =>
    request<{ monitor: any }>("/api/monitor/refresh", { method: "POST" }),
};

export function pct(n?: number | null, digits = 1) {
  if (n == null || Number.isNaN(n)) return "—";
  return `${(n * 100).toFixed(digits)}%`;
}

export function num(n?: number | null) {
  if (n == null || Number.isNaN(n)) return "—";
  return Number(n).toLocaleString();
}
