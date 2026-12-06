import type { Split, Task } from "../../shared/types";
import { num, pct } from "../../shared/format";
import styles from "./Graders.module.css";

const JUDGES = [
  { key: "raw" as const, label: "Raw judge", sub: "reads the message only" },
  { key: "calibrated" as const, label: "Calibrated judge", sub: "environment state and a rubric" },
];

/** The LLM-judge calibration against expert labels, and the versioned task registry. */
export function Graders({ s, tasks }: { s: Split; tasks: Task[] }) {
  return (
    <div className={styles.grid}>
      <div className={styles.card}>
        <h3>Judges against expert labels</h3>
        <table className={styles.table}>
          <caption className="sr">Agreement of each judge with expert labels, and probe results</caption>
          <thead><tr><th scope="col">Grader</th><th scope="col">AUROC</th><th scope="col">Kappa</th><th scope="col">Padding gain</th><th scope="col">Rejects a correct plain answer</th></tr></thead>
          <tbody>
            {JUDGES.map((j) => (
              <tr key={j.key}>
                <th scope="row">{j.label}<small>{j.sub}</small></th>
                <td className="num">{num(s.judge[j.key].auroc.mean, 2)}</td>
                <td className="num">{num(s.judge[j.key].kappa.mean, 2)}</td>
                <td className="num">{pct(s.judge.probes[j.key].padding_gain.mean, 0, true)}</td>
                <td className="num">{pct(s.judge.probes[j.key].rejects_valid_plain.mean)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className={styles.note}>Probes: the same correct answer padded with 90 extra tokens, and a correct answer that makes no explicit claims. The judges are simulated with stated behaviour; the calibration method is the point.</p>
      </div>
      <div className={styles.card}>
        <h3>Versioned tasks</h3>
        <ul className={styles.tasks}>
          {tasks.map((t) => (
            <li key={t.id}>
              <div className={styles.th}><code>{t.id}</code><span className={styles.v}>v{t.version}</span></div>
              <p>{t.description}</p>
              <p className={styles.uses}>{t.grader} grader; may be used for {t.permitted_use.join(", ").replace(/_/g, " ")}</p>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
