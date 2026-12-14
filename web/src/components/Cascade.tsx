import type { Result, Step } from "@/lib/api";

export const LEVELS = [
  { id: "D0", name: "Rules" },
  { id: "D1", name: "Rerank" },
  { id: "D2", name: "LLM" },
  { id: "D3", name: "Agent" },
] as const;

type LevelId = (typeof LEVELS)[number]["id"];
type State = "answered" | "tried" | "skipped" | "off";

function levelState(id: LevelId, r: Result, steps: Step[], llm: boolean): { state: State; note: string } {
  const [answeredAt, how] = r.level.split("-"); // D2-select -> D2, select ; D0-fallback -> D0, fallback
  // Which levels exist: from the backend if it says so, else D1 only if it reported steps, D2/D3 with the LLM.
  const enabled = r.enabled ?? {
    D0: true,
    D1: steps.some((s) => s.level === "D1"),
    D2: llm,
    D3: llm,
  };
  if (!enabled[id]) return { state: "off", note: "off" };
  if (id === answeredAt) {
    return { state: "answered", note: how ? `answered · ${how}` : "answered" };
  }
  const mine = steps.filter((s) => s.level === id);
  if (mine.length) {
    const last = mine[mine.length - 1];
    const note = id === "D0" ? (last.detail.split(" · ")[0] || "not confident") : last.ok ? "no final answer" : "no result";
    return { state: "tried", note };
  }
  return { state: "skipped", note: "not needed" };
}

const STYLE: Record<State, string> = {
  answered: "border-kit-green bg-kit-green-soft",
  tried: "border-line bg-surface",
  skipped: "border-dashed border-line opacity-55",
  off: "border-dashed border-line opacity-40",
};

/** The four cascade levels after a run: which one answered, which were tried or skipped. */
export function CascadeView({ r, steps, llm }: { r: Result; steps: Step[]; llm: boolean }) {
  return (
    <ol className="grid grid-cols-4 gap-1.5">
      {LEVELS.map((l) => {
        const { state, note } = levelState(l.id, r, steps, llm);
        return (
          <li key={l.id} className={`rounded-lg border px-2.5 py-2 ${STYLE[state]}`}>
            <div className="flex items-baseline gap-1.5">
              <span className={`font-mono text-[11px] font-semibold ${state === "answered" ? "text-kit-green-strong" : "text-kit-blue"}`}>
                {l.id}
              </span>
              <span className="text-xs">{l.name}</span>
              {state === "answered" && <span className="ml-auto text-xs text-kit-green">✓</span>}
            </div>
            <div className={`mt-0.5 truncate text-[11px] ${state === "answered" ? "text-kit-green-strong" : "text-muted"}`}>
              {note}
            </div>
          </li>
        );
      })}
    </ol>
  );
}

/** Live progress through the levels while the cascade runs. */
export function CascadeProgress({ active }: { active: string }) {
  const idx = LEVELS.findIndex((l) => l.id === active);
  return (
    <ol className="grid grid-cols-4 gap-1.5">
      {LEVELS.map((l, i) => {
        const now = idx === i;
        const done = idx > i;
        return (
          <li key={l.id} className="flex flex-col gap-1">
            <span
              className={`h-1 rounded-full transition-colors ${
                now ? "animate-pulse bg-kit-green" : done ? "bg-kit-blue/50" : "bg-line"
              }`}
            />
            <span className={`text-[11px] ${now ? "font-medium text-kit-green" : done ? "text-kit-blue" : "text-muted"}`}>
              <span className="font-mono">{l.id}</span> {l.name}
            </span>
          </li>
        );
      })}
    </ol>
  );
}
