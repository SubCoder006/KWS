import { prettyLabel, type Prediction } from "@/lib/api";
import { probColor } from "@/lib/color";

const ROW = 32; // px, must match the row height used in globals.css (.bars li)

/**
 * Rows are always rendered in the same DOM order and positioned by rank with a CSS
 * transform, so when a new prediction arrives the rows slide to their new places:
 * the predicted word rises to the top and the others move down.
 */
export default function ProbabilityBars({ probs }: { probs: Prediction["probs"] }) {
  const rank = new Map(probs.map((p, i) => [p.label, i]));
  const stable = [...probs].sort((a, b) => a.label.localeCompare(b.label));

  return (
    <ul className="bars" style={{ height: probs.length * ROW }}>
      {stable.map((p) => {
        const r = rank.get(p.label) ?? 0;
        const color = probColor(p.prob);
        return (
          <li key={p.label} className={r === 0 ? "top" : ""} style={{ transform: `translateY(${r * ROW}px)` }}>
            <span className="bar-label">{prettyLabel(p.label)}</span>
            <span className="bar-track">
              <span className="bar-fill" style={{ width: `${Math.max(p.prob * 100, 0.8)}%`, background: color }} />
            </span>
            <span className="bar-value" style={{ color }}>
              {(p.prob * 100).toFixed(1)}%
            </span>
          </li>
        );
      })}
    </ul>
  );
}
