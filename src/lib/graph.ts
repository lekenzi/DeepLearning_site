/** Bayesian and Markov networks (chapters 19 and 20). Exact answers by listing every case. No drawing code. */
import { range, sum } from './math';
export type Case = Record<string, number>;
/** The student network of lecture 17. g: 0 = A, 1 = B, 2 = C. */
export const NODES = ['d', 'i', 'g', 's', 'l'] as const, CARD: Record<string, number> = { d: 2, i: 2, g: 3, s: 2, l: 2 };
export const G_ID = [[[0.3, 0.4, 0.3], [0.05, 0.25, 0.7]], [[0.9, 0.08, 0.02], [0.5, 0.3, 0.2]]], S_I = [0.05, 0.8], L_G = [0.9, 0.6, 0.01];
const bern = (p: number, x: number) => (x ? p : 1 - p);
export const pStudent = (c: Case, pd = 0.4, pi = 0.3) => bern(pd, c.d) * bern(pi, c.i) * G_ID[c.i][c.d][c.g] * bern(S_I[c.i], c.s) * bern(L_G[c.g], c.l);
export const cases = (names: readonly string[], card: Record<string, number>): Case[] => names.reduce<Case[]>((a, n) => a.flatMap((c) => range(card[n]).map((v) => ({ ...c, [n]: v }))), [{}]);
const ALL = cases(NODES, CARD);
/** Distribution of one variable given evidence (missing or -1 means unknown). */
export function query(v: string, ev: Case, pd = 0.4, pi = 0.3) { const p = Array(CARD[v]).fill(0); for (const c of ALL) if (Object.entries(ev).every(([k, x]) => x < 0 || c[k] === x)) p[c[v]] += pStudent(c, pd, pi); const z = sum(p); return { p: p.map((x) => x / z), z }; }
export type Edge = [string, string];
const kids = (E: Edge[], a: string) => E.filter((e) => e[0] === a).map((e) => e[1]);
export const descendants = (E: Edge[], a: string): Set<string> => { const S = new Set<string>(), go = (x: string) => kids(E, x).forEach((y) => { if (!S.has(y)) { S.add(y); go(y); } }); go(a); return S; };
/** Every path between a and b, whatever the direction of the arrows, and whether the observed set Z blocks it. */
export function trails(E: Edge[], a: string, b: string, Z: Set<string>) { const out: { path: string[]; open: boolean; at?: string; why?: string }[] = [], nb = (x: string) => [...new Set(E.flatMap((e) => (e[0] === x ? [e[1]] : e[1] === x ? [e[0]] : [])))], into = (x: string, y: string) => E.some((e) => e[0] === x && e[1] === y); const go = (p: string[]) => { const x = p.at(-1)!; if (x === b) { let at, why; for (let i = 1; i < p.length - 1 && !at; i++) { const m = p[i], col = into(p[i - 1], m) && into(p[i + 1], m); if (col ? !Z.has(m) && ![...descendants(E, m)].some((q) => Z.has(q)) : Z.has(m)) { at = m; why = col ? 'collider' : 'observed'; } } out.push({ path: p, open: !at, at, why }); return; } nb(x).filter((y) => !p.includes(y)).forEach((y) => go([...p, y])); }; go([a]); return out; }
export const dsep = (E: Edge[], a: string, b: string, Z: Set<string>) => trails(E, a, b, Z).every((t) => !t.open);
/** Undirected: can a reach b without stepping on Z? Returns everything that a reaches. */
export function reach(E: Edge[], a: string, Z: Set<string>) { const S = new Set([a]), go = (x: string) => E.forEach(([p, q]) => [[p, q], [q, p]].forEach(([u, v]) => { if (u === x && !S.has(v) && !Z.has(v)) { S.add(v); go(v); } })); go(a); return S; }
export const neighbours = (E: Edge[], a: string) => [...new Set(E.flatMap(([p, q]) => (p === a ? [q] : q === a ? [p] : [])))];
/** Largest groups in which everyone is connected with everyone. */
export function cliques(V: string[], E: Edge[]) { const N = (a: string) => new Set(neighbours(E, a)), out: string[][] = []; const bk = (R: string[], P: string[], X: string[]) => { if (!P.length && !X.length) out.push([...R].sort()); for (const v of [...P]) { const n = N(v); bk([...R, v], P.filter((x) => n.has(x)), X.filter((x) => n.has(x))); P = P.filter((x) => x !== v); X = [...X, v]; } }; bk([], V, []); return out; }
/** Four students in a circle. F[k] = [phi(0,0), phi(0,1), phi(1,0), phi(1,1)] for AB, BC, CD, DA. */
export const FOUR = [[30, 5, 1, 10], [100, 1, 1, 100], [1, 100, 100, 1], [100, 1, 1, 100]];
export function four(F: number[][]) { const C = cases(['a', 'b', 'c', 'd'], { a: 2, b: 2, c: 2, d: 2 }).map((c) => ({ ...c, f: [F[0][2 * c.a + c.b], F[1][2 * c.b + c.c], F[2][2 * c.c + c.d], F[3][2 * c.d + c.a]] }) as Case & { f: any }), w = C.map((c) => c.f.reduce((x: number, y: number) => x * y, 1)), Z = sum(w); return { C, w, Z, p: w.map((x) => x / Z) }; }
/** All subsets of a list. */
export const bitsets = (V: string[]) => range(2 ** V.length).map((k) => V.filter((_, i) => (k >> i) & 1));
