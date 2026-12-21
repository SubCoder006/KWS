export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export interface Health {
  status: "ok" | "no_model";
  model_loaded: boolean;
  detail?: string;
  arch?: string;
  labels?: string[];
  trained?: boolean;
  test_acc?: number | null;
  parity_ok?: boolean | null;
}

export interface Prediction {
  label: string;
  confidence: number;
  is_confident: boolean;
  probs: { label: string; prob: number }[];
  inference_ms: number;
  trained: boolean;
}

export async function getHealth(): Promise<Health> {
  const res = await fetch(`${API_URL}/health`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Backend returned ${res.status}`);
  return res.json();
}

export async function reloadModel(): Promise<Health> {
  const res = await fetch(`${API_URL}/reload`, { method: "POST" });
  if (!res.ok) throw new Error(`Backend returned ${res.status}`);
  return res.json();
}

export async function predict(wav: Blob): Promise<Prediction> {
  const form = new FormData();
  form.append("file", wav, "clip.wav");
  let res: Response;
  try {
    res = await fetch(`${API_URL}/predict`, { method: "POST", body: form });
  } catch {
    throw new Error(`Cannot reach the backend at ${API_URL}. Is it running?`);
  }
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(body?.detail ?? `Backend returned ${res.status}`);
  }
  return res.json();
}

/** "_silence_" -> "Silence", "_unknown_" -> "Unknown word", "yes" -> "yes" */
export function prettyLabel(label: string): string {
  if (label === "_silence_") return "Silence";
  if (label === "_unknown_") return "Unknown word";
  return label;
}

// ---------- your own voice samples ----------

export const SAMPLE_WORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go", "_silence_"];

async function readError(res: Response): Promise<string> {
  const body = await res.json().catch(() => null);
  return typeof body?.detail === "string" ? body.detail : `Backend returned ${res.status}`;
}

export async function getSamples(): Promise<{ counts: Record<string, number>; folder: string }> {
  const res = await fetch(`${API_URL}/samples`, { cache: "no-store" });
  if (!res.ok) throw new Error(await readError(res));
  return res.json();
}

/** Upload one recording for `label`; returns how many clips that label now has. */
export async function uploadSample(label: string, wav: Blob): Promise<number> {
  const form = new FormData();
  form.append("label", label);
  form.append("file", wav, "clip.wav");
  let res: Response;
  try {
    res = await fetch(`${API_URL}/samples`, { method: "POST", body: form });
  } catch {
    throw new Error(`Cannot reach the backend at ${API_URL}. Is it running?`);
  }
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()).count;
}

/** Delete the newest clip of a label; returns the remaining count. */
export async function deleteLastSample(label: string): Promise<number> {
  const res = await fetch(`${API_URL}/samples/${encodeURIComponent(label)}?last=true`, { method: "DELETE" });
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()).count;
}
