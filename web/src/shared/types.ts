export type CI = { mean: number | null; lo: number | null; hi: number | null; n: number };
export type Row = {
  seed: number; candidate: string; truth: "ship" | "block" | "neutral"; lift: number;
  discovery: number; all_orders: number; platform: boolean; leaderboard: boolean; reason: string;
};
export type Split = {
  split: string;
  seeds: number[];
  designs: Record<string, Record<string, CI>>;
  agreement: Record<string, number> & { mirror_vs_private: CI };
  sign_agreement: Record<string, number>;
  candidates: Record<string, { kind: string; truth: Record<string, number>; ship: Record<string, number>; lift: CI; reasons: Record<string, number> }>;
  judge: {
    raw: Record<string, CI>; calibrated: Record<string, CI>;
    probes: Record<"raw" | "calibrated", Record<string, CI>>;
  };
  irt: Record<string, CI>;
  agent: Record<string, CI> & { failures: Record<string, number> };
  decisions_per_quarter: number;
};
export type Claim = { id: string; owner: string; claim: string; value: number | boolean | null; against: number | boolean | null; passed: boolean };
export type Task = { id: string; version: number; kind: string; grader: string; permitted_use: string[]; description: string };
export type Report = {
  primary: "dev" | "heldout";
  dev: Split;
  heldout: Split | null;
  claims: Claim[];
  names: Record<string, string>;
  what: Record<string, string>;
  notes: Record<string, string>;
  tasks: Task[];
  ab_users: number;
  rows: Partial<Record<"dev" | "heldout", Row[]>>;
};
