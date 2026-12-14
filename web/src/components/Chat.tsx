"use client";

import { useEffect, useRef, useState } from "react";
import { fetchHealth, fetchKGs, kgTitle, streamAsk, type Candidate, type Health, type KG, type Result, type Step } from "@/lib/api";
import { CascadeProgress, CascadeView } from "@/components/Cascade";

type Turn = {
  question: string;
  kg: string;
  kgTitle: string;
  llm: boolean;
  steps: Step[];
  status: string;
  level: string;
  state: "running" | "done" | "error";
  startedAt: number;
  result?: Result;
  error?: string;
};

const LIVE_TAIL = 3;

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

  // Shareable links: /?q=<question> asks it once the KG list is loaded.
  const autoAsked = useRef(false);
  useEffect(() => {
    if (autoAsked.current || !current?.ready) return;
    const q = new URLSearchParams(window.location.search).get("q");
    if (q) {
      autoAsked.current = true;
      ask(q);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [current?.ready]);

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
      { question: q, kg, kgTitle: kgTitle(current, kg), llm: useLlm, steps: [], status: "Sending question", level: "", state: "running", startedAt: Date.now() },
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
      const msg = controller.signal.aborted ? "Stopped." : `Cannot reach the backend (${String(e)}).`;
      updateLast(() => ({ state: "error", error: msg }));
    } finally {
      abortRef.current = null;
    }
  }

  const allOk = health ? health.virtuoso && health.llm_key : false;
  const statusTitle = backendDown
    ? "Backend offline"
    : health
      ? `Virtuoso ${health.virtuoso ? "ok" : "offline"} · LLM ${health.llm_key ? health.model : "no key"}`
      : "checking…";

  return (
    <div className="flex h-dvh w-full flex-col">
      {/* Top bar */}
      <header className="shrink-0 border-t-2 border-kit-green border-b border-b-line bg-surface">
        <div className="mx-auto flex max-w-3xl items-center gap-4 px-5 py-3">
          <div className="flex items-center gap-2">
            <BrandMark />
            <span className="text-[15px] font-semibold tracking-tight">GA-AMA-KBQA</span>
          </div>

          <span className="h-5 w-px bg-line" />

          <div className="flex items-center gap-2">
            <span className="text-xs text-muted">Graph</span>
            <Segmented
              options={kgs.map((k) => ({ value: k.name, label: kgTitle(k, k.name), disabled: !k.ready }))}
              value={kg}
              onChange={setKg}
              disabled={running}
            />
          </div>

          <div className="ml-auto flex items-center gap-4">
            <button
              type="button"
              role="switch"
              aria-checked={useLlm}
              disabled={running}
              onClick={() => setUseLlm(!useLlm)}
              title={useLlm ? "Full cascade D0–D3" : "Rules only (no LLM)"}
              className="flex items-center gap-2 text-sm text-muted disabled:opacity-50"
            >
              <span className={`relative h-[18px] w-8 rounded-full transition ${useLlm ? "bg-kit-green" : "bg-line"}`}>
                <span
                  className={`absolute top-[3px] h-3 w-3 rounded-full bg-white transition-all ${useLlm ? "left-[17px]" : "left-[3px]"}`}
                />
              </span>
              LLM
            </button>
            <span
              title={statusTitle}
              className={`h-2 w-2 rounded-full ${backendDown ? "bg-red-500" : !health ? "bg-line" : allOk ? "bg-kit-green" : "bg-amber-500"}`}
            />
          </div>
        </div>
      </header>

      {/* Conversation */}
      <div className="flex-1 overflow-y-auto">
        <div className="mx-auto flex max-w-3xl flex-col gap-5 px-5 py-10">
          {backendDown && (
            <p className="rounded-lg bg-red-50 px-4 py-3 text-sm text-red-800 dark:bg-red-950 dark:text-red-200">
              Backend not reachable. Start it with <code>uv run ama-kbqa-api</code>.
            </p>
          )}

          {turns.length === 0 && (
            <EmptyState title={kgTitle(current, kg)} examples={current?.examples ?? []} onPick={ask} />
          )}

          {turns.map((t, i) => (
            <TurnCard key={i} t={t} />
          ))}

          {turns.length > 0 && !running && (
            <button onClick={() => setTurns([])} className="self-center text-xs text-muted hover:text-kit-green">
              Clear conversation
            </button>
          )}
          <div ref={bottomRef} />
        </div>
      </div>

      {/* Composer */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          ask(input);
        }}
        className="shrink-0 px-5 pb-6"
      >
        <div className="mx-auto flex max-w-3xl items-center gap-2 rounded-2xl border border-line bg-surface p-1.5 pl-4 shadow-sm transition focus-within:border-kit-green">
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            disabled={running || !current?.ready}
            placeholder="Ask a question…"
            className="flex-1 bg-transparent py-2 text-sm outline-none placeholder:text-muted disabled:opacity-60"
          />
          {running ? (
            <button
              type="button"
              onClick={() => abortRef.current?.abort()}
              className="rounded-xl px-4 py-2 text-sm text-muted hover:text-foreground"
            >
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!input.trim() || !current?.ready}
              className="rounded-xl bg-kit-green px-5 py-2 text-sm font-medium text-white transition hover:bg-kit-green-strong disabled:opacity-30"
            >
              Ask
            </button>
          )}
        </div>
      </form>
    </div>
  );
}

function EmptyState({ title, examples, onPick }: { title: string; examples: string[]; onPick: (q: string) => void }) {
  return (
    <div className="mt-8 flex flex-col gap-10">
      <div>
        <h1 className="text-3xl font-semibold tracking-tight">
          Ask <span className="text-kit-green">{title}</span>.
        </h1>
        <p className="mt-2 text-sm text-muted">Rules first, then an LLM, then an agent — watch each step live.</p>
      </div>

      {examples.length > 0 && (
        <div>
          <div className="mb-2 text-xs font-medium text-muted">Try</div>
          <ul className="divide-y divide-line border-y border-line">
            {examples.map((ex) => (
              <li key={ex}>
                <button
                  onClick={() => onPick(ex)}
                  className="group flex w-full items-center justify-between gap-4 py-3 text-left text-sm transition hover:text-kit-green"
                >
                  {ex}
                  <span className="text-line transition group-hover:text-kit-green">→</span>
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

function TurnCard({ t }: { t: Turn }) {
  const [open, setOpen] = useState(false);
  const running = t.state === "running";
  const elapsed = useElapsed(running ? t.startedAt : null);
  const r = t.result;
  const recent = t.steps.slice(-LIVE_TAIL);

  return (
    <article className="rounded-2xl border border-line bg-surface p-5">
      <div className="mb-1 text-[11px] font-medium uppercase tracking-wider text-muted">{t.kgTitle}</div>
      <h2 className="text-[15px] font-medium leading-snug">{t.question}</h2>

      {running && (
        <div className="mt-4 flex flex-col gap-3">
          <div className="flex items-end gap-4">
            <div className="flex-1">
              <CascadeProgress active={t.level} />
            </div>
            <span className="font-mono text-xs tabular-nums text-muted">{elapsed}s</span>
          </div>
          <div className="flex items-center gap-2.5 text-sm">
            <span className="h-3.5 w-3.5 shrink-0 animate-spin rounded-full border-2 border-kit-green-soft border-t-kit-green" />
            <span key={t.status} className="animate-[fadein_200ms_ease-out]">
              {t.status}…
            </span>
          </div>
          {recent.length > 0 && (
            <ul className="flex flex-col gap-1 pl-6 text-xs text-muted">
              {recent.map((s, i) => (
                <li key={t.steps.length - recent.length + i} className="truncate">
                  <span className={s.ok ? "text-kit-green" : ""}>{s.ok ? "✓" : "–"}</span> {s.label}
                  {s.detail && <span className="opacity-70"> · {s.detail}</span>}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}

      {t.state === "error" && (
        <p className="mt-3 whitespace-pre-wrap text-sm text-red-700 dark:text-red-400">{t.error}</p>
      )}

      {r && (
        <div className="mt-3 flex flex-col gap-2">
          {r.quota_hit && (
            <p className="text-xs text-amber-700 dark:text-amber-300">
              Daily LLM quota used up — LLM levels were skipped. Turn the LLM switch off.
            </p>
          )}
          <p className={`text-xl font-semibold leading-snug ${r.answer.length ? "text-kit-green-strong" : "text-muted"}`}>
            {r.answer.length
              ? r.answer.slice(0, 20).join(", ") + (r.answer.length > 20 ? " …" : "")
              : "No answer found"}
          </p>
          <p className="text-xs text-muted">
            <span className="font-medium text-kit-blue">{r.level}</span> · confidence {r.confidence.toFixed(2)} · {r.secs}s
            {" · "}
            <button onClick={() => setOpen(!open)} className="underline-offset-2 hover:text-kit-green hover:underline">
              {open ? "hide steps & SPARQL" : "steps & SPARQL"}
            </button>
          </p>

          <Section title="Cascade">
            <CascadeView r={r} steps={t.steps} llm={t.llm} />
          </Section>

          {r.candidates && r.candidates.length > 0 && (
            <Section title={`D0 candidates (${r.candidates.length})`}>
              <Candidates items={r.candidates} level={r.level} />
            </Section>
          )}

          {open && (
            <div className="mt-2 flex flex-col gap-3 border-t border-line pt-3 text-xs">
              {r.reading && (
                <p className="text-muted">
                  <span className="text-foreground">Reading</span> — {r.reading}
                </p>
              )}
              <ol className="flex flex-col gap-1 text-muted">
                {t.steps.map((s, i) => (
                  <li key={i} className="flex gap-2">
                    <span className={`w-3 ${s.ok ? "text-kit-green" : ""}`}>{s.ok ? "✓" : "–"}</span>
                    <span className="w-6 shrink-0 font-mono text-kit-blue">{s.level}</span>
                    <span className="shrink-0 text-foreground">{s.label}</span>
                    {s.detail && <span className="min-w-0 truncate">{s.detail}</span>}
                    {s.secs != null && s.secs >= 0.1 && (
                      <span className="ml-auto shrink-0 font-mono tabular-nums">{s.secs.toFixed(1)}s</span>
                    )}
                  </li>
                ))}
              </ol>
              {r.sparql && (
                <pre className="overflow-x-auto rounded-lg bg-background p-3 font-mono text-[11px] leading-relaxed">
                  {r.sparql}
                </pre>
              )}
            </div>
          )}
        </div>
      )}
    </article>
  );
}

function Candidates({ items, level }: { items: Candidate[]; level: string }) {
  const [all, setAll] = useState(false);
  const shown = all ? items : items.slice(0, 3);
  const picked =
    level === "D2-select" ? "LLM pick" : "used";
  const note =
    level === "D2-generate"
      ? "None fit — the LLM wrote its own query instead."
      : level === "D3"
        ? "None fit — the agent explored the graph instead."
        : level === "D2-select"
          ? "The LLM picked one of these rule-built queries."
          : null;
  return (
    <div className="flex flex-col gap-1.5">
      {note && <p className="text-xs text-muted">{note}</p>}
      <ol className="flex flex-col gap-1">
        {shown.map((c, i) => (
          <li
            key={i}
            className={`flex items-start gap-3 rounded-lg border px-3 py-2 text-xs ${
              c.chosen ? "border-kit-green bg-kit-green-soft" : "border-line"
            }`}
          >
            <span className="w-4 shrink-0 font-mono text-muted">{String.fromCharCode(65 + i)}</span>
            <div className="min-w-0 flex-1">
              <p className="text-foreground">{c.reading}</p>
              <p className="truncate text-muted">
                → {c.answer.join(", ") || "—"}
                {c.n > c.answer.length && ` … (${c.n})`}
              </p>
            </div>
            <span className="shrink-0 font-mono tabular-nums text-muted">{c.score.toFixed(2)}</span>
            {c.chosen && <span className="shrink-0 font-medium text-kit-green-strong">{picked}</span>}
          </li>
        ))}
      </ol>
      {items.length > 3 && (
        <button
          onClick={() => setAll(!all)}
          className="self-start text-xs text-muted underline-offset-2 hover:text-kit-green hover:underline"
        >
          {all ? "show fewer" : `show all ${items.length}`}
        </button>
      )}
    </div>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="mt-2 flex flex-col gap-2">
      <h3 className="text-[11px] font-medium uppercase tracking-wider text-muted">{title}</h3>
      {children}
    </section>
  );
}

function Segmented({
  options,
  value,
  onChange,
  disabled,
}: {
  options: { value: string; label: string; disabled?: boolean }[];
  value: string;
  onChange: (v: string) => void;
  disabled?: boolean;
}) {
  return (
    <div className="flex gap-1 text-sm">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          disabled={disabled || o.disabled}
          title={o.disabled ? `No profile yet: uv run ama-kbqa profile --kg ${o.value}` : ""}
          onClick={() => onChange(o.value)}
          className={`rounded-md px-2.5 py-1 transition disabled:cursor-not-allowed disabled:opacity-35 ${
            o.value === value ? "bg-kit-green-soft font-medium text-kit-green-strong" : "text-muted hover:text-foreground"
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

function BrandMark() {
  // Simple graph glyph (three linked nodes), not a logo of any institution.
  return (
    <svg width="24" height="24" viewBox="0 0 30 30" aria-hidden className="shrink-0">
      <rect width="30" height="30" rx="8" className="fill-kit-green" />
      <path d="M9 20 L15 9 L21 19" stroke="white" strokeWidth="1.6" fill="none" opacity="0.85" />
      <circle cx="9" cy="20" r="2.6" fill="white" />
      <circle cx="15" cy="9" r="2.6" fill="white" />
      <circle cx="21" cy="19" r="2.6" fill="white" />
    </svg>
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
