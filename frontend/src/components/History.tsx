import { prettyLabel } from "@/lib/api";
import { probColor, probColorSoft } from "@/lib/color";

export interface HistoryItem {
  id: number;
  label: string;
  confidence: number;
  confident: boolean;
  at: number; // timestamp (ms)
}

export default function History({ items, onClear }: { items: HistoryItem[]; onClear: () => void }) {
  return (
    <section className="card">
      <div className="card-head">
        <h2>History</h2>
        <span className="count">{items.length} {items.length === 1 ? "prediction" : "predictions"}</span>
        <button className="link subtle" onClick={onClear}>
          Clear
        </button>
      </div>
      <ul className="history">
        {items.map((h) => {
          const color = probColor(h.confidence);
          return (
            <li key={h.id}>
              <span className="h-dot" style={{ background: color, boxShadow: `0 0 8px ${color}` }} />
              <span className="h-word">{prettyLabel(h.label)}</span>
              {!h.confident && <span className="h-tag">unsure</span>}
              <span className="h-time">
                {new Date(h.at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}
              </span>
              <span className="h-pct" style={{ background: probColorSoft(h.confidence), color }}>
                {(h.confidence * 100).toFixed(0)}%
              </span>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
