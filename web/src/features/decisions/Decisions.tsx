import { motion, useReducedMotion } from "framer-motion";
import type { Row } from "../../shared/types";
import styles from "./Decisions.module.css";

type Outcome = "right" | "regression" | "missed" | "neutral";
const OUTCOMES: { key: Outcome; label: string }[] = [
  { key: "right", label: "Right call" },
  { key: "regression", label: "Regression shipped" },
  { key: "missed", label: "Real win blocked" },
  { key: "neutral", label: "Either call was fine" },
];

export function outcome(truth: Row["truth"], ship: boolean): Outcome {
  if (truth === "neutral") return "neutral";
  if (truth === "ship") return ship ? "right" : "missed";
  return ship ? "regression" : "right";
}

/** Every release decision of the quarter set, one square each, for the platform and for a leaderboard. */
export function Decisions({ rows, names }: { rows: Row[]; names: Record<string, string> }) {
  const reduce = useReducedMotion();
  const order: Record<Outcome, number> = { right: 0, neutral: 1, missed: 2, regression: 3 };
  const designs = [
    { key: "platform" as const, label: names.platform },
    { key: "leaderboard" as const, label: names.leaderboard },
  ];
  return (
    <figure className={styles.fig} aria-labelledby="dec-cap">
      <figcaption id="dec-cap" className={styles.cap}>
        {rows.length} release decisions, each checked against what the candidate truly does to users.
      </figcaption>
      <ul className={styles.legend} aria-label="Legend">
        {OUTCOMES.map((o) => (
          <li key={o.key}><span className={styles.swatch} data-o={o.key} />{o.label}</li>
        ))}
      </ul>
      {designs.map((d, i) => {
        const cells = rows
          .map((r) => ({ r, o: outcome(r.truth, r[d.key]) }))
          .sort((a, b) => order[a.o] - order[b.o]);
        const count = (o: Outcome) => cells.filter((c) => c.o === o).length;
        return (
          <div key={d.key} className={styles.block}>
            <div className={styles.head}>
              <span className={d.key === "platform" ? styles.strong : undefined}>{d.label}</span>
              <span>
                {count("right")} right, <b data-o="regression">{count("regression")} regressions shipped</b>, {count("missed")} wins blocked
              </span>
            </div>
            <div className={styles.grid} role="img" aria-label={`${d.label}: ${OUTCOMES.map((o) => `${o.label} ${count(o.key)}`).join(", ")}`}>
              {cells.map((c, j) => (
                <motion.span
                  key={`${c.r.seed}-${c.r.candidate}`}
                  className={styles.cell}
                  data-o={c.o}
                  title={`${c.r.candidate}, quarter ${c.r.seed}: truth ${c.r.truth}, ${c.r[d.key] ? "shipped" : "blocked"}`}
                  initial={reduce ? false : { opacity: 0, scale: 0.4 }}
                  animate={{ opacity: 1, scale: 1 }}
                  transition={{ duration: 0.25, delay: 0.1 + i * 0.25 + j * 0.006, ease: [0.2, 0, 0, 1] }}
                />
              ))}
            </div>
          </div>
        );
      })}
    </figure>
  );
}
