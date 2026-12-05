(function (root) {
  "use strict";

  // Seeded random number generator, so every run of a scene is the same
  function rng(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  const W = 1.6, H = 0.9;
  const vesselMid = (x) => 0.45 + 0.12 * Math.sin((2 * Math.PI * x) / W);
  const SCENES = {
    space: { inside: () => true, cap: 2 },
    medical: { inside: (x, y) => Math.abs(y - vesselMid(x)) < 0.2, cap: 2 },
    tool: { inside: (x, y) => { const r = Math.hypot(x - 0.8, y - 0.45); return r > 0.2 && r < 0.43; }, cap: 1 },
  };

  function shuffle(a, rand) {
    for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
    return a;
  }

  // Places the bots for a scene, links nearby pairs, picks banks and builds the parity checks
  function build(sceneName, seed = 453, n = 220, nBanks = 10) {
    const rand = rng(seed), scene = SCENES[sceneName];
    const pos = [];
    while (pos.length < n) { const x = rand() * W, y = rand() * H; if (scene.inside(x, y)) pos.push([x, y]); }
    let hits = 0; for (let i = 0; i < 20000; i++) if (scene.inside(rand() * W, rand() * H)) hits++;
    const area = (hits / 20000) * W * H;
    const r = Math.sqrt((12 * area) / (n * Math.PI));
    const light = Array.from({ length: n }, () => []);
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++)
      if (Math.hypot(pos[i][0] - pos[j][0], pos[i][1] - pos[j][1]) < r) { light[i].push(j); light[j].push(i); }
    const banks = [Math.floor(rand() * n)];
    const d = pos.map((p) => Math.hypot(p[0] - pos[banks[0]][0], p[1] - pos[banks[0]][1]));
    while (banks.length < nBanks) {
      let best = 0; for (let i = 1; i < n; i++) if (d[i] > d[best]) best = i;
      banks.push(best);
      for (let i = 0; i < n; i++) d[i] = Math.min(d[i], Math.hypot(pos[i][0] - pos[best][0], pos[i][1] - pos[best][1]));
    }
    const isBank = new Array(n).fill(false); banks.forEach((b) => (isBank[b] = true));
    const full = light.map((nb, i) => (isBank[i] ? nb.concat(banks.filter((b) => b !== i && !nb.includes(b))) : nb.slice()));
    const checks = [];
    for (let b = 0; b < n; b++) {
      const reach = new Set([b]); let frontier = [b];
      for (let h = 0; h < 2; h++) { const nx = []; frontier.forEach((u) => light[u].forEach((v) => { if (!reach.has(v)) { reach.add(v); nx.push(v); } })); frontier = nx; }
      const others = [...reach].filter((v) => v !== b);
      for (let k = 0; k < 2; k++) checks.push({ holder: b, bits: [b].concat(shuffle(others.slice(), rand).slice(0, 5)) });
    }
    banks.forEach((b) => { for (let k = 0; k < 12; k++) checks.push({ holder: b, bits: shuffle([...Array(n).keys()], rand).slice(0, 6) }); });
    const truth = Array.from({ length: n }, () => (rand() < 0.5 ? 1 : 0));
    checks.forEach((c) => (c.parity = c.bits.reduce((s, v) => s ^ truth[v], 0)));
    return { scene: sceneName, cap: scene.cap, seed, n, pos, r, light, full, banks, isBank, checks, truth, rand };
  }

  // Power each bot harvests per step, by source; blood flow is laminar: fastest mid-vessel, zero at the wall
  function power(m) {
    const jitter = rng(m.seed + 1);
    const sources = m.pos.map(([x, y]) => {
      if (m.scene === "space") return { solar: 0.004 + (x < 1.0 ? 0.004 : 0) };
      if (m.scene === "tool") return { coil: 0.002 + 0.012 * Math.exp(-((y / 0.25) ** 2)) };
      const d = Math.abs(y - vesselMid(x)) / 0.2;
      return { flow: 0.006 * Math.max(0, 1 - d * d), heat: 0.0015, glucose: 0.0015 };
    });
    const rate = sources.map((s) => Object.values(s).reduce((a, b) => a + b, 0) * (0.6 + 0.8 * jitter()));
    return { sources, rate, drain: 0.006 };
  }

  function components(adj, alive) {
    const comp = new Array(adj.length).fill(-1); let c = 0; const sizes = [];
    for (let s = 0; s < adj.length; s++) {
      if (!alive[s] || comp[s] >= 0) continue;
      const q = [s]; comp[s] = c; let size = 0;
      while (q.length) { const u = q.pop(); size++; adj[u].forEach((v) => { if (alive[v] && comp[v] < 0) { comp[v] = c; q.push(v); } }); }
      sizes.push(size); c++;
    }
    return { comp, sizes };
  }

  // Bots in the largest connected group of survivors
  function mainGroup(m, alive) {
    const { comp, sizes } = components(m.full, alive);
    if (!sizes.length) return new Array(m.n).fill(false);
    const big = sizes.indexOf(Math.max(...sizes));
    return comp.map((c) => c === big);
  }

  // Erasure decoding: a check with one unknown bit fixes it; repeat until nothing changes
  function peel(m, alive, known) {
    const inMain = mainGroup(m, alive);
    const usable = m.checks.filter((c) => inMain[c.holder]);
    const value = known.map((k, v) => (k ? m.truth[v] : -1));
    const passes = [];
    for (;;) {
      const fresh = [];
      for (const c of usable) {
        const miss = c.bits.filter((v) => !known[v]);
        if (miss.length !== 1) continue;
        const v = miss[0];
        value[v] = c.bits.reduce((s, u) => (u === v ? s : s ^ value[u]), c.parity);
        known[v] = true; fresh.push({ bit: v, holder: c.holder });
      }
      if (!fresh.length) break;
      passes.push(fresh);
    }
    const verified = value.every((x, v) => !known[v] || x === m.truth[v]);
    return { passes, verified };
  }

  // Grid cell of host material a rebuilt bot draws from (capped per cell)
  function sourceCell(m, s) {
    let [x, y] = m.pos[s];
    if (m.scene === "tool") { const dx = x - 0.8, dy = y - 0.45, L = Math.hypot(dx, dy); x = 0.8 + (0.44 * dx) / L; y = 0.45 + (0.44 * dy) / L; }
    return [Math.floor(x / 0.1), Math.floor(y / 0.1)];
  }

  // One ring of rebuilding: dead bots next to the main group come back if material allows
  function repairRound(m, alive, salvage, taken, convertP) {
    const inMain = mainGroup(m, alive);
    const built = []; let blocked = 0, frontier = 0;
    for (let s = 0; s < m.n; s++) {
      if (alive[s] || !m.light[s].some((v) => inMain[v])) continue;
      frontier++;
      if (salvage.has(s)) { salvage.delete(s); built.push({ site: s, source: "salvage", cell: null }); continue; }
      const c = sourceCell(m, s), key = c[0] + "," + c[1];
      if ((taken[key] || 0) >= m.cap) { blocked++; continue; }
      if (m.rand() < convertP) { taken[key] = (taken[key] || 0) + 1; built.push({ site: s, source: "convert", cell: c }); }
    }
    built.forEach((b) => (alive[b.site] = true));
    built.blocked = blocked; built.frontier = frontier;
    return built;
  }

  // Menger: vertex-disjoint paths from the operator to a bot, via max-flow on split vertices
  function disjointPaths(m, alive, target) {
    const n = m.n, OP = 2 * n;
    const cap = new Map(), adj = new Map();
    const add = (u, v, c) => {
      const k = u + ">" + v;
      if (!cap.has(k)) { cap.set(k, 0); cap.set(v + ">" + u, cap.get(v + ">" + u) || 0); (adj.get(u) || adj.set(u, []).get(u)).push(v); (adj.get(v) || adj.set(v, []).get(v)).push(u); }
      cap.set(k, cap.get(k) + c);
    };
    for (let v = 0; v < n; v++) if (alive[v]) { add(2 * v, 2 * v + 1, v === target ? 99 : 1); m.full[v].forEach((u) => { if (alive[u]) add(2 * v + 1, 2 * u, 1); }); }
    m.banks.forEach((b) => { if (alive[b]) add(OP, 2 * b, 1); });
    const sink = 2 * target;
    const paths = [];
    for (;;) {
      const prev = new Map([[OP, -1]]); const q = [OP];
      while (q.length && !prev.has(sink)) { const u = q.shift(); (adj.get(u) || []).forEach((v) => { if (!prev.has(v) && cap.get(u + ">" + v) > 0) { prev.set(v, u); q.push(v); } }); }
      if (!prev.has(sink)) break;
      for (let v = sink; prev.get(v) !== -1; v = prev.get(v)) { const u = prev.get(v); cap.set(u + ">" + v, cap.get(u + ">" + v) - 1); cap.set(v + ">" + u, cap.get(v + ">" + u) + 1); }
    }
    m.banks.forEach((b) => {
      if (!alive[b] || cap.get(OP + ">" + 2 * b) !== 0) return;
      const path = [b]; let v = b, guard = 0;
      while (v !== target && guard++ < n) {
        const out = 2 * v + 1;
        const nxt = (adj.get(out) || []).find((w) => w % 2 === 0 && w !== OP && cap.get(w + ">" + out) > 0);
        if (nxt === undefined) break;
        cap.set(nxt + ">" + out, cap.get(nxt + ">" + out) - 1);
        v = nxt / 2; path.push(v);
      }
      if (v === target) paths.push(path);
    });
    return paths.sort((a, b) => a.length - b.length);
  }

  // Kruskal minimum spanning forest over the surviving light links
  function kruskal(m, alive) {
    const edges = [];
    for (let u = 0; u < m.n; u++) if (alive[u]) m.light[u].forEach((v) => { if (v > u && alive[v]) edges.push([u, v, (m.pos[u][0] - m.pos[v][0]) ** 2 + (m.pos[u][1] - m.pos[v][1]) ** 2]); });
    edges.sort((a, b) => a[2] - b[2]);
    const parent = [...Array(m.n).keys()];
    const find = (x) => { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
    const tree = [];
    for (const [u, v] of edges) { const a = find(u), b = find(v); if (a !== b) { parent[a] = b; tree.push([u, v]); } }
    return tree;
  }

  // Hops along the tree from the gateway (the bot of the largest tree nearest the main brain); -1 where the tree does not reach
  function treeHops(m, tree) {
    const adj = Array.from({ length: m.n }, () => []);
    tree.forEach(([u, v]) => { adj[u].push(v); adj[v].push(u); });
    const { comp, sizes } = components(adj, adj.map((a) => a.length > 0));
    const hops = new Array(m.n).fill(-1);
    if (!sizes.length) return { gateway: -1, hops };
    const big = sizes.indexOf(Math.max(...sizes));
    let gateway = -1, best = Infinity;
    comp.forEach((c, v) => { const d = Math.hypot(m.pos[v][0], m.pos[v][1] - H); if (c === big && d < best) { best = d; gateway = v; } });
    hops[gateway] = 0;
    for (let q = [gateway], i = 0; i < q.length; i++) adj[q[i]].forEach((v) => { if (hops[v] < 0) { hops[v] = hops[q[i]] + 1; q.push(v); } });
    return { gateway, hops };
  }

  const api = { rng, build, components, mainGroup, peel, repairRound, sourceCell, disjointPaths, kruskal, treeHops, power, vesselMid, W, H };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.SwarmCore = api;
})(typeof window !== "undefined" ? window : this);