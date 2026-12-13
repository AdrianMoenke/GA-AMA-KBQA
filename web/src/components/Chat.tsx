"use client";

import { useEffect, useRef, useState } from "react";
import { fetchHealth, fetchKGs, streamAsk, type Health, type KG, type Result, type Step } from "@/lib/api";

type Turn = {
  question: string;
  kg: string;
  steps: Step[];
  status: string;
  level: string;
  state: "running" | "done" | "error";
  startedAt: number;
  result?: Result;
  error?: string;
};

const LEVELS = ["D0", "D1", "D2", "D3"] as const;
const LEVEL_INFO: Record<string, string> = {
  D0: "Rules",
  D1: "Reranker",
  D2: "LLM",
  D3: "Agent",
};
const LIVE_TAIL = 4;

export default function Chat() {
  const [kgs, setKgs] = useState<KG[]>([]);
  const [kg, setKg] = useState("kqapro");
  const [useLlm, setUseLlm] = useState(true);
  const [health, setHealth] = useState<Health | null>(null);
  const [backendDown, setBackendDown] = useState(false);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  const running = turns.some((t) => t.state === "running");
  const current = kgs.find((k) => k.name === kg);

  useEffect(() => {
    fetchKGs()
      .then((list) => {
        setKgs(list);
        const first = list.find((k) => k.ready);
        if (first && !list.find((k) => k.name === "kqapro" && k.ready)) setKg(first.name);
      })
      .catch(() => setBackendDown(true));
    fetchHealth().then(setHealth).catch(() => setBackendDown(true));
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns]);

  function updateLast(fn: (t: Turn) => Partial<Turn>) {
    setTurns((prev) => {
      const next = [...prev];
      const last = next[next.length - 1];
      if (last) next[next.length - 1] = { ...last, ...fn(last) };
      return next;
    });
  }

  async function ask(question: string) {
    const q = question.trim();
    if (!q || running) return;
    setInput("");
    setTurns((prev) => [
      ...prev,
      { question: q, kg, steps: [], status: "Sending question", level: "", state: "running", startedAt: Date.now() },
    ]);

    const controller = new AbortController();
    abortRef.current = controller;
    try {
      for await (const ev of streamAsk({ kg, question: q, use_llm: useLlm }, controller.signal)) {
        if (ev.type === "status") updateLast((t) => ({ status: ev.text, level: ev.level || t.level }));
        else if (ev.type === "step") updateLast((t) => ({ steps: [...t.steps, ev.step] }));
        else if (ev.type === "done") updateLast(() => ({ state: "done", result: ev.result }));
        else if (ev.type === "error") updateLast(() => ({ state: "error", error: ev.message }));
      }
    } catch (e) {
      const msg = controller.signal.aborted ? "Cancelled." : `Cannot reach the backend (${String(e)}).`;
      updateLast(() => ({ state: "error", error: msg }));
    } finally {
      abortRef.current = null;
    }
  }

  return (
    <div className="flex h-dvh w-full">
      {/* Sidebar */}
      <aside className="hidden w-72 shrink-0 flex-col gap-6 border-r border-zinc-200 bg-zinc-50 p-5 md:flex dark:border-zinc-800 dark:bg-zinc-900">
        <div>
          <div className="text-lg font-semibold tracking-tight">GA-AMA-KBQA</div>
          <div className="text-xs text-zinc-500">Graph-agnostic cascade D0 → D3</div>
        </div>

        <div className="flex flex-col gap-1">
          <div className="mb-1 text-xs font-medium uppercase tracking-wide text-zinc-500">Knowledge Graph</div>
          {kgs.map((k) => (
            <button
              key={k.name}
              onClick={() => setKg(k.name)}
              disabled={running || !k.ready}
              title={k.ready ? "" : `No profile: uv run ama-kbqa profile --kg ${k.name}`}
              className={`flex items-center justify-between rounded-lg px-3 py-2 text-left text-sm transition disabled:opacity-40 ${
                k.name === kg
                  ? "bg-white font-medium shadow-sm ring-1 ring-zinc-200 dark:bg-zinc-800 dark:ring-zinc-700"
                  : "hover:bg-zinc-100 dark:hover:bg-zinc-800"
              }`}
            >
              {k.name}
              {!k.ready && <span className="text-[10px] font-normal text-zinc-400">no profile</span>}
            </button>
          ))}
        </div>

        <div className="flex flex-col gap-1">
          <div className="mb-1 text-xs font-medium uppercase tracking-wide text-zinc-500">Mode</div>
          <label className="flex cursor-pointer items-center gap-2 text-sm">
            <input type="radio" checked={useLlm} onChange={() => setUseLlm(true)} disabled={running} />
            Cascade D0–D3 (with LLM)
          </label>
          <label className="flex cursor-pointer items-center gap-2 text-sm">
            <input type="radio" checked={!useLlm} onChange={() => setUseLlm(false)} disabled={running} />
            Rules only D0 (no LLM quota)
          </label>
        </div>

        <div className="mt-auto flex flex-col gap-1.5 text-xs">
          <div className="mb-1 font-medium uppercase tracking-wide text-zinc-500">Status</div>
          {backendDown ? (
            <Dot ok={false} label="Backend (localhost:8000)" />
          ) : health ? (
            <>
              <Dot ok={health.virtuoso} label="Virtuoso" />
              <Dot ok={health.llm_key} label={`LLM: ${health.provider} · ${health.model}`} />
            </>
          ) : (
            <span className="text-zinc-400">checking…</span>
          )}
        </div>
      </aside>

      {/* Main */}
      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center justify-between border-b border-zinc-200 px-6 py-3 dark:border-zinc-800">
          <div className="text-sm font-medium">
            {kg} <span className="font-normal text-zinc-400">· {useLlm ? "D0–D3" : "D0 only"}</span>
          </div>
          {turns.length > 0 && !running && (
            <button
              onClick={() => setTurns([])}
              className="rounded-md px-3 py-1.5 text-sm text-zinc-600 hover:bg-zinc-100 dark:text-zinc-300 dark:hover:bg-zinc-800"
            >
              ↻ Clear
            </button>
          )}
        </header>

        <div className="flex-1 overflow-y-auto">
          <div className="mx-auto flex max-w-3xl flex-col gap-8 px-6 py-8">
            {backendDown && (
              <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800 dark:border-red-900 dark:bg-red-950 dark:text-red-200">
                Backend not reachable. Start it in the project folder with <code>uv run ama-kbqa-api</code>.
              </div>
            )}

            {turns.length === 0 && (
              <div className="mt-16 flex flex-col items-center gap-6 text-center">
                <h1 className="text-3xl font-semibold tracking-tight">What would you like to know?</h1>
                <p className="text-sm text-zinc-500">Try for example:</p>
                <div className="flex flex-col items-center gap-2">
                  {current?.examples.map((ex) => (
                    <button
                      key={ex}
                      onClick={() => ask(ex)}
                      className="rounded-full border border-zinc-200 px-4 py-2 text-sm hover:bg-zinc-50 dark:border-zinc-700 dark:hover:bg-zinc-800"
                    >
                      {ex}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {turns.map((t, i) => (
              <TurnView key={i} t={t} />
            ))}
            <div ref={bottomRef} />
          </div>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            ask(input);
          }}
          className="border-t border-zinc-200 p-4 dark:border-zinc-800"
        >
          <div className="mx-auto flex max-w-3xl gap-2">
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={running || !current?.ready}
              placeholder="Ask a question…"
              className="flex-1 rounded-xl border border-zinc-300 bg-transparent px-4 py-3 text-sm outline-none focus:border-zinc-500 disabled:opacity-60 dark:border-zinc-700"
            />
            {running ? (
              <button
                type="button"
                onClick={() => abortRef.current?.abort()}
                className="rounded-xl border border-zinc-300 px-4 text-sm dark:border-zinc-700"
              >
                Stop
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim() || !current?.ready}
                className="rounded-xl bg-zinc-900 px-5 text-sm font-medium text-white disabled:opacity-40 dark:bg-zinc-100 dark:text-zinc-900"
              >
                Ask
              </button>
            )}
          </div>
        </form>
      </main>
    </div>
  );
}

function TurnView({ t }: { t: Turn }) {
  const [open, setOpen] = useState(false);
  const running = t.state === "running";
  const elapsed = useElapsed(running ? t.startedAt : null);
  const hidden = Math.max(0, t.steps.length - LIVE_TAIL);
  const shown = running ? t.steps.slice(-LIVE_TAIL) : t.steps;
  const r = t.result;

  return (
    <div className="flex flex-col gap-3">
      <div className="self-end rounded-2xl bg-zinc-900 px-4 py-2.5 text-sm text-white dark:bg-zinc-100 dark:text-zinc-900">
        {t.question}
      </div>

      {running && (
        <div className="rounded-xl border border-zinc-200 bg-zinc-50/70 px-4 py-3 text-sm dark:border-zinc-800 dark:bg-zinc-900/60">
          <div className="mb-2.5 flex items-center gap-3">
            <LevelBar active={t.level} />
            <span className="ml-auto text-xs tabular-nums text-zinc-500">{elapsed}s</span>
          </div>
          <ol className="flex flex-col gap-1">
            {hidden > 0 && <li className="pl-6 text-xs text-zinc-400">+ {hidden} earlier steps</li>}
            {shown.map((s, i) => (
              <StepLine key={t.steps.length - shown.length + i} s={s} faded={i < shown.length - 2} />
            ))}
            <li key={t.status} className="flex animate-[fadein_200ms_ease-out] items-center gap-2">
              <span className="flex w-4 justify-center">
                <span className="h-3 w-3 animate-spin rounded-full border-2 border-zinc-300 border-t-zinc-800 dark:border-zinc-600 dark:border-t-zinc-100" />
              </span>
              <span className="font-medium text-zinc-900 dark:text-zinc-100">{t.status}…</span>
            </li>
          </ol>
        </div>
      )}

      {t.state === "error" && (
        <div className="whitespace-pre-wrap text-sm text-red-700 dark:text-red-400">{t.error}</div>
      )}

      {r && (
        <div className="flex flex-col gap-2">
          {r.quota_hit && (
            <div className="rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-800 dark:bg-amber-950 dark:text-amber-200">
              The daily LLM quota is used up, so the LLM levels were skipped. Use “Rules only D0”.
            </div>
          )}
          <div className="text-[17px] font-medium leading-relaxed">
            {r.answer.length ? r.answer.slice(0, 20).join(", ") + (r.answer.length > 20 ? " …" : "") : "No answer found."}
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-500">
            <span className="rounded-full bg-zinc-900 px-2 py-0.5 font-medium text-white dark:bg-zinc-100 dark:text-zinc-900">
              {r.level}
            </span>
            <span>confidence {r.confidence.toFixed(2)}</span>
            <span>· {r.secs}s</span>
          </div>
          {r.reading && <div className="text-sm text-zinc-600 dark:text-zinc-400">Reading: {r.reading}</div>}

          <div className="mt-1 text-xs text-zinc-500">
            <button onClick={() => setOpen(!open)} className="hover:text-zinc-800 dark:hover:text-zinc-200">
              {open ? "▾" : "▸"} {t.steps.length} steps{r.sparql ? " · SPARQL" : ""}
            </button>
            {open && (
              <div className="mt-2 flex flex-col gap-3">
                <ol className="flex flex-col gap-1 border-l border-zinc-200 pl-3 dark:border-zinc-700">
                  {t.steps.map((s, i) => (
                    <StepLine key={i} s={s} />
                  ))}
                </ol>
                {r.sparql && (
                  <pre className="overflow-x-auto rounded-lg bg-zinc-100 p-3 font-mono text-[11px] leading-relaxed text-zinc-700 dark:bg-zinc-900 dark:text-zinc-300">
                    {r.sparql}
                  </pre>
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

function LevelBar({ active }: { active: string }) {
  const idx = LEVELS.indexOf(active as (typeof LEVELS)[number]);
  return (
    <div className="flex items-center gap-1 text-[11px]">
      {LEVELS.map((l, i) => (
        <span key={l} className="flex items-center gap-1">
          <span
            className={`rounded-full px-2 py-0.5 font-medium transition ${
              i === idx
                ? "bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-900"
                : i < idx
                  ? "bg-zinc-200 text-zinc-600 dark:bg-zinc-700 dark:text-zinc-300"
                  : "text-zinc-400"
            }`}
          >
            {l} {LEVEL_INFO[l]}
          </span>
          {i < LEVELS.length - 1 && <span className="text-zinc-300 dark:text-zinc-600">›</span>}
        </span>
      ))}
    </div>
  );
}

function StepLine({ s, faded = false }: { s: Step; faded?: boolean }) {
  return (
    <li className={`flex items-baseline gap-2 text-sm transition-opacity ${faded ? "opacity-50" : ""}`}>
      <span className={`flex w-4 justify-center ${s.ok ? "text-emerald-600" : "text-zinc-400"}`}>{s.ok ? "✓" : "–"}</span>
      <span className="shrink-0 text-[11px] font-medium text-zinc-400">{s.level}</span>
      <span className="shrink-0 text-zinc-700 dark:text-zinc-300">{s.label}</span>
      {s.detail && <span className="min-w-0 truncate text-zinc-500">{s.detail}</span>}
      {s.secs != null && s.secs >= 0.1 && (
        <span className="ml-auto shrink-0 pl-2 text-xs tabular-nums text-zinc-400">{s.secs.toFixed(1)}s</span>
      )}
    </li>
  );
}

function Dot({ ok, label }: { ok: boolean; label: string }) {
  return (
    <div className="flex items-center gap-2">
      <span className={`h-2 w-2 shrink-0 rounded-full ${ok ? "bg-emerald-500" : "bg-red-500"}`} />
      <span className="truncate text-zinc-600 dark:text-zinc-400">{label}</span>
    </div>
  );
}

function useElapsed(since: number | null): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (since == null) return;
    const id = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(id);
  }, [since]);
  return since == null ? 0 : Math.max(0, Math.floor((now - since) / 1000));
}
