export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type KG = {
  name: string;
  title?: string;
  ready: boolean;
  has_index: boolean;
  examples: string[];
};

export type Health = {
  virtuoso: boolean;
  llm_key: boolean;
  provider: string;
  model: string;
};

export type Step = {
  level: string;
  label: string;
  detail: string;
  ok: boolean;
  secs: number | null;
};

export type Result = {
  answer: string[];
  level: string;
  confidence: number;
  reading: string | null;
  sparql: string | null;
  secs: number;
  quota_hit: boolean;
  trace: string[];
  enabled?: Record<"D0" | "D1" | "D2" | "D3", boolean>;
  candidates?: Candidate[];
};

/** One executed D0 candidate: its English reading, a sample of its answer, its rule score. */
export type Candidate = {
  reading: string;
  answer: string[];
  n: number;
  score: number;
  chosen: boolean;
};

export type AskEvent =
  | { type: "status"; text: string; level: string }
  | { type: "step"; step: Step }
  | { type: "done"; result: Result }
  | { type: "error"; message: string };

const KG_TITLES: Record<string, string> = { kqapro: "KQA Pro", sciqa: "SciQA (ORKG)" };

export function kgTitle(kg: KG | undefined, fallback: string): string {
  return kg?.title ?? KG_TITLES[kg?.name ?? fallback] ?? kg?.name ?? fallback;
}

export async function fetchKGs(): Promise<KG[]> {
  const res = await fetch(`${API_URL}/api/kgs`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchHealth(): Promise<Health> {
  const res = await fetch(`${API_URL}/api/health`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

/** POST a question and yield parsed Server-Sent Events as they arrive. */
export async function* streamAsk(
  body: { kg: string; question: string; use_llm: boolean },
  signal?: AbortSignal,
): AsyncGenerator<AskEvent> {
  const res = await fetch(`${API_URL}/api/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) {
    const text = await res.text().catch(() => "");
    throw new Error(text || `HTTP ${res.status}`);
  }

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    let sep: number;
    while ((sep = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, sep);
      buffer = buffer.slice(sep + 2);
      let event = "message";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (!data) continue; // keep-alive comment
      const payload = JSON.parse(data);
      if (event === "step") yield { type: "step", step: payload };
      else if (event === "done") yield { type: "done", result: payload };
      else yield { type: event, ...payload } as AskEvent;
    }
  }
}
