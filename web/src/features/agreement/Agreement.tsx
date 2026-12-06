import { useState } from "react";
import type { Row } from "../../shared/types";
import { num, pct, pp } from "../../shared/format";
import styles from "./Agreement.module.css";

const METRICS = [
  { key: "discovery" as const, label: "New-restaurant discovery (primary)" },
  { key: "all_orders" as const, label: "All next orders (old metric)" },
];
const W = 560, H = 320, PAD = 44;

/** Offline gain against the true online change, one point per candidate and quarter. */
export function Agreement({ rows, rho, abUsers }: { rows: Row[]; rho: Record<string, number>; abUsers: number }) {
  const [metric, setMetric] = useState(METRICS[0]);
  const xs = rows.map((r) => r[metric.key]);
  const ys = rows.map((r) => r.lift);
  const xmax = Math.max(...xs.map(Math.abs), 1e-6), ymax = Math.max(...ys.map(Math.abs), 1e-6);
  const sx = (v: number) => PAD + ((v + xmax) / (2 * xmax)) * (W - 2 * PAD);
  const sy = (v: number) => H - PAD - ((v + ymax) / (2 * ymax)) * (H - 2 * PAD);
  const key = metric.key === "discovery" ? "discovery_all" : "recall_all";
  const wrongSide = rows.filter((r) => Math.sign(r[metric.key]) !== Math.sign(r.lift)).length;
  return (
    <div className={styles.wrap}>
      <div className={styles.tabs} role="tablist" aria-label="Offline metric">
        {METRICS.map((m) => (
          <button key={m.key} role="tab" aria-selected={m.key === metric.key} className={m.key === metric.key ? styles.on : undefined} onClick={() => setMetric(m)}>{m.label}</button>
        ))}
      </div>
      <div className={styles.body}>
        <svg viewBox={`0 0 ${W} ${H}`} className={styles.svg} role="img" aria-label={`${metric.label} against true online change`}>
          <rect x={sx(0)} y={PAD} width={W - PAD - sx(0)} height={sy(0) - PAD} className={styles.agree} />
          <rect x={PAD} y={sy(0)} width={sx(0) - PAD} height={H - PAD - sy(0)} className={styles.agree} />
          <line x1={PAD} x2={W - PAD} y1={sy(0)} y2={sy(0)} className={styles.axis} />
          <line x1={sx(0)} x2={sx(0)} y1={PAD} y2={H - PAD} className={styles.axis} />
          {rows.map((r) => (
            <circle key={`${r.seed}-${r.candidate}`} cx={sx(r[metric.key])} cy={sy(r.lift)} r={5} className={styles.dot} data-truth={r.truth}>
              <title>{`${r.candidate} (quarter ${r.seed}): offline ${pct(r[metric.key], 1, true)}, online ${pp(r.lift)}`}</title>
            </circle>
          ))}
          <text x={W - PAD} y={H - 12} textAnchor="end" className={styles.lab}>offline gain over production →</text>
          <text x={12} y={PAD - 14} className={styles.lab}>true online change ↑</text>
        </svg>
        <dl className={styles.stats}>
          <div><dt>Rank correlation with the truth</dt><dd className="num">{num(rho[key], 2)}</dd></div>
          <div><dt>Points on the wrong side</dt><dd className="num">{wrongSide} of {rows.length}</dd></div>
          <div><dt>An A/B test with {abUsers} users per arm</dt><dd className="num">{num(rho.observed_ab, 2)}</dd></div>
          <div><dt>IRT ability on calibrated cases</dt><dd className="num">{num(rho.discovery_irt, 2)}</dd></div>
        </dl>
      </div>
      <p className={styles.note}>Blue: worth shipping. Red: must be blocked. Grey: either call is fine. Shaded quadrants: offline and online agree in direction. Hover a point for the candidate.</p>
    </div>
  );
}
