const S = require("./swarm_core.js");
let failures = 0;
const ok = (cond, msg) => { console.log((cond ? "PASS " : "FAIL ") + msg); if (!cond) failures++; };

for (const scene of ["space", "medical", "tool"]) {
  const m = S.build(scene);
  const alive = new Array(m.n).fill(true);
  ok(S.components(m.light, alive).sizes.length === 1, `${scene}: light-link graph starts connected`);

  const c = [0.55, 0.5];
  m.pos.forEach((p, i) => { if (Math.hypot(p[0] - c[0], p[1] - c[1]) < 0.22) alive[i] = false; });
  const inMain = S.mainGroup(m, alive);
  const known = inMain.slice();
  const before = known.filter(Boolean).length;
  const { passes, verified } = S.peel(m, alive, known);
  const after = known.filter(Boolean).length;
  ok(verified, `${scene}: peeling verified (${before} -> ${after} of ${m.n} bits, ${passes.length} passes)`);

  const target = m.n - 1;
  const paths = S.disjointPaths(m, new Array(m.n).fill(true), target);
  const seen = new Set(); let disjoint = true;
  paths.forEach((p) => p.slice(0, -1).forEach((v) => { if (seen.has(v)) disjoint = false; seen.add(v); }));
  ok(paths.length >= 1 && disjoint && paths.length <= m.full[target].length + 1, `${scene}: ${paths.length} vertex-disjoint paths from the main brain, none share a bot`);
  ok(paths.every((p) => p.every((v, i) => i === 0 || m.full[p[i - 1]].includes(v))), `${scene}: every path follows real links`);

  const all = new Array(m.n).fill(true);
  const tree = S.kruskal(m, all);
  ok(tree.length === m.n - S.components(m.light, all).sizes.length, `${scene}: Kruskal tree has n - components = ${tree.length} edges`);

  const taken = {}; const salvage = new Set();
  let blocked = 0, builtAll = [];
  for (let k = 0; k < 12; k++) { const r = S.repairRound(m, alive, salvage, taken, 0.35); blocked += r.blocked; builtAll = builtAll.concat(r); }
  ok(Object.values(taken).every((t) => t <= m.cap), `${scene}: conversion never exceeds ${m.cap} per spot (${blocked} refusals at the limit)`);
  ok(builtAll.every((b) => b.source === "salvage" || (b.cell && b.cell.length === 2)), `${scene}: every rebuilt bot names its material source`);
  ok(passes.every((p) => p.every((e) => m.checks.some((c) => c.holder === e.holder && c.bits.includes(e.bit)))), `${scene}: every rebuilt bit names a bot that really holds a check on it`);
}
process.exit(failures ? 1 : 0);