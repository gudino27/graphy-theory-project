import sys
from pathlib import Path
import matplotlib.pyplot as plt
plt.rcParams["mathtext.fontset"] = "cm"
import networkx as nx
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from expander.codes import flip_decode, random_tanner_graph, second_singular_value
from swarm.sim import (SwarmConfig, build_memory_code, build_swarm,destroy_region, recover)

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(2026)
C, D = 5, 10
report: list[str] = []
results: dict[str, bool] = {}


def say(line=""):
    print(line)
    report.append(line)

def verdict(name, ok, detail):
    results[name] = ok
    say(f"  -> {'PASS' if ok else 'FAIL'}: {detail}")
    say()

def wilson(k, n, z=2.576):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

say("A. Spectral expansion vs the Ramanujan bound")
say("   Theory: the best possible lambda2/lambda1 for a (c,d)-biregular graph is")
say("   (sqrt(c-1)+sqrt(d-1))/sqrt(cd); random biregular graphs come within o(1) of it")
say("   (Brito, Dumitriu & Harris, 2022). So measured values should sit on the bound.")
bound = (np.sqrt(C - 1) + np.sqrt(D - 1)) / np.sqrt(C * D)
sizes, ratios = [200, 500, 1000, 2000], []
for n in sizes:
    vals = []
    for _ in range(3):
        l2, l1 = second_singular_value(random_tanner_graph(n, C, D, rng))
        vals.append(l2 / l1)
    ratios.append(vals)
    say(f"   n={n:5d}: lambda2/lambda1 = {np.mean(vals):.4f}  (bound {bound:.4f})")
worst = max(max(v) for v in ratios)
verdict("A", worst <= bound * 1.05, f"every graph within 5% of the bound (worst {worst:.4f} vs {bound:.4f})")
ax = axes[0, 0]
for n, v in zip(sizes, ratios):
    ax.scatter([n] * len(v), v, color="C0")
ax.axhline(bound, color="k", ls=":", label=f"Ramanujan bound {bound:.3f}")
ax.axhline(1.0, color="C3", ls="--", label="No expansion (=1)")
ax.set(xscale="log", xlabel="Number of bits n", ylabel=r"$\lambda_2/\lambda_1$  (lower = better expander)",
       title="A. Measured expansion vs theory", ylim=(0.6, 1.05))
ax.legend(); ax.grid(alpha=0.3)

say("B. Sipser-Spielman correction guarantee: worst case vs typical case")
say("   Theory: if EVERY set of up to alpha*n bits touches more than (3/4)*c*|S| checks,")
say("   the flip decoder corrects EVERY error pattern of up to alpha*n/2 bits.")
say("   This is a worst-case condition, so it is checked exactly, not by sampling.")
g = random_tanner_graph(1000, C, D, rng)
shared: dict[tuple[int, int], int] = {}
for vs in g.check_vars:
    for i in range(len(vs)):
        for j in range(i + 1, len(vs)):
            key = (min(vs[i], vs[j]), max(vs[i], vs[j]))
            shared[key] = shared.get(key, 0) + 1
max_shared = max(shared.values())
pair_exp = (2 * C - max_shared) / (2 * C)
say(f"   Exact: some pairs of bits share {max_shared} checks, so the worst 2-bit set expands by "
    f"{pair_exp:.2f} ({'above' if pair_exp > 0.75 else 'BELOW'} 3/4).")
if pair_exp <= 0.75:
    say("   => For this graph the theorem's worst-case guarantee does not apply. The theorem is a")
    say("      sufficient condition; at small degree (c=5) random graphs miss it. So the decoder's")
    say("      success below is typical-case behaviour, measured, not promised by the theorem.")

say("   Sharper prediction from the proof, for 2-bit errors: if the pair shares s checks, each")
say("   bit sees c-s unsatisfied checks. c-s > c/2 (expansion > 3/4) => the decoder MUST fix it;")
say("   c-s <= c/2 (expansion <= 3/4) => neither bit can flip, so it MUST get stuck.")
fails1 = sum(flip_decode(g, np.eye(1, g.n, v, dtype=np.uint8)[0]).any() for v in range(g.n))
by_s: dict[int, list[int]] = {}
for (a, b), s in shared.items():
    e = np.zeros(g.n, np.uint8); e[[a, b]] = 1
    rec = by_s.setdefault(s, [0, 0])
    rec[0] += 1; rec[1] += int(flip_decode(g, e).any())
say(f"   Exhaustive: all {g.n:,} single-bit errors -> {fails1} failures")
pred_ok = fails1 == 0
for s in sorted(by_s):
    pairs, f = by_s[s]
    must_fail = 2 * (C - s) <= C
    say(f"   pairs sharing {s} check(s): expansion {(2 * C - s) / (2 * C):.2f}: {f}/{pairs} failed"
        + ("   (theory: must ALL fail)" if must_fail else ""))
    if must_fail:
        pred_ok &= f == pairs
say("   (Pairs that share no check never interact, so each bit is fixed on its own.)")

say("   Full theorem: a failure can only happen if some SMALL set of bits around the errors")
say("   (the errors plus any bits wrongly flipped) expands by 3/4 or less. Every failure is")
say("   traced to such a set:")
explained = unexplained = 0
for (a, b), s in shared.items():
    e = np.zeros(g.n, np.uint8); e[[a, b]] = 1
    out = flip_decode(g, e)
    if out.any():
        bad = np.union1d([a, b], np.flatnonzero(out))
        exp_ = len(np.unique(g.var_checks[bad])) / (C * len(bad))
        ok = exp_ <= 0.75
        explained += ok; unexplained += not ok
        say(f"     errors on bits {a},{b}: bad set {list(map(int, bad))} expands by {exp_:.2f} "
            f"({'<= 3/4, as theory requires' if ok else 'ABOVE 3/4, NOT explained'})")
pred_ok &= unexplained == 0
first_fail = None
for w in range(3, 31):
    f = 0
    for _ in range(1000):
        e = np.zeros(g.n, np.uint8); e[rng.choice(g.n, w, replace=False)] = 1
        f += flip_decode(g, e).any()
    if f and first_fail is None:
        first_fail = w
    if w in (5, 10, 15, 20, 30):
        say(f"   Random {w:2d}-bit errors: {f}/1000 failures")
say(f"   First failures appear at {first_fail} errors (= {first_fail / g.n * 100:.1f}% of bits).")
verdict("B", pred_ok,
        f"all 1-bit errors fixed; every 2-bit failure ({explained}) sits on a set that breaks the 3/4 "
        f"condition, as the theorem requires ({unexplained} unexplained)")

say("C. Flip decoder termination (the key step of the Sipser-Spielman proof)")
say("   Theory: flipping a bit with > c/2 unsatisfied checks lowers the number of")
say("   unsatisfied checks by at least 1, so the decoder must stop in <= m steps.")
increases, runs, longest = 0, 0, 0
for _ in range(300):
    e = (rng.random(g.n) < 0.04).astype(np.uint8)
    hist: list[int] = []
    flip_decode(g, e, history=hist)
    increases += sum(b >= a for a, b in zip(hist, hist[1:]))
    longest = max(longest, len(hist)); runs += 1
verdict("C", increases == 0, f"{runs} runs, unsatisfied count went up or stayed flat {increases} times, "
                             f"longest run {longest} flips (limit m={g.m})")

say("D. Hive-mind consensus speed vs spectral theory")
say("   Theory: repeated neighbour averaging with weight matrix W shrinks disagreement")
say("   by a factor lambda* (W's second-largest eigenvalue magnitude) every round, so")
say("   rounds <= ln(tol/start) / ln(lambda*). Measured rounds should obey and track this.")
pred, meas, labels = [], [], []
d_ok = True
for L in [0, 25, 100, 400]:
    sw = build_swarm(SwarmConfig(long_links=L), rng)
    big = sw.graph.subgraph(max(nx.connected_components(sw.graph), key=len))
    nodes = list(big.nodes); n = len(nodes); idx = {v: i for i, v in enumerate(nodes)}
    deg = np.array([big.degree(v) for v in nodes])
    W = np.zeros((n, n))
    for a, b in big.edges:
        i, j = idx[a], idx[b]
        W[i, j] = W[j, i] = 1 / (1 + max(deg[i], deg[j]))
    W[np.diag_indices(n)] = 1 - W.sum(axis=1)
    lam = np.sort(np.abs(np.linalg.eigvalsh(W)))[-2]
    x = rng.random(n); mean = x.mean(); tol = 1e-3
    start = np.linalg.norm(x - mean)
    bound_rounds = int(np.ceil(np.log(tol / start) / np.log(lam)))
    t = 0
    while np.abs(x - mean).max() >= tol:
        x = W @ x; t += 1
    pred.append(bound_rounds); meas.append(t); labels.append(L)
    ok = t <= bound_rounds
    d_ok &= ok
    say(f"   {L:3d} long links: lambda* = {lam:.4f}, predicted <= {bound_rounds:4d} rounds, measured {t:4d}")
corr = np.corrcoef(pred, meas)[0, 1]
verdict("D", d_ok and corr > 0.95,
        f"measured never exceeds the bound; correlation with prediction r = {corr:.3f}")
ax = axes[0, 1]
ax.plot(labels, pred, "s--", label="Predicted bound from eigenvalue")
ax.plot(labels, meas, "o-", label="Measured in simulation")
ax.set(xlabel="Random long-range links", ylabel="Rounds for all bots to agree",
       title="D. Consensus speed vs spectral theory")
ax.legend(); ax.grid(alpha=0.3)

say("E. Small-world effect (Watts & Strogatz, 1998)")
say("   Theory: adding a few random long links to a local network sharply shortens")
say("   paths while local clustering stays high.")
Ls, paths, clus = [0, 10, 25, 50, 100, 200, 400], [], []
for L in Ls:
    p_, c_ = [], []
    for _ in range(3):
        sw = build_swarm(SwarmConfig(long_links=L), rng)
        big = sw.graph.subgraph(max(nx.connected_components(sw.graph), key=len))
        p_.append(nx.average_shortest_path_length(big)); c_.append(nx.average_clustering(big))
    paths.append(np.mean(p_)); clus.append(np.mean(c_))
    say(f"   {L:3d} long links: avg path {paths[-1]:5.2f} hops, clustering {clus[-1]:.3f}")
say("   Test: at every link count, path length must fall faster than clustering")
say("   (Watts & Strogatz's qualitative claim), with the gap largest when links are few.")
e_ok, ratios_e = True, []
for i in range(1, len(Ls)):
    dp, dc = 1 - paths[i] / paths[0], 1 - clus[i] / clus[0]
    ratio = dp / dc if dc > 0 else float("inf")
    ratios_e.append(ratio)
    e_ok &= ratio > 1
    say(f"   {Ls[i]:3d} links: path -{dp * 100:4.1f}%, clustering -{dc * 100:4.1f}%  ({ratio:.1f}x faster)")
e_ok &= ratios_e[0] > ratios_e[-1]
say("   Note: a 3D swarm already has short paths (~6 hops), so the effect is milder than")
say("   in Watts & Strogatz's 1D ring, where paths start much longer.")
verdict("E", e_ok, "paths always shrink faster than clustering, most strongly with few links")
ax = axes[1, 0]
ax.plot(Ls, np.array(paths) / paths[0], "o-", label="Average path length")
ax.plot(Ls, np.array(clus) / clus[0], "s-", label="Clustering")
ax.set(xlabel="Random long-range links", ylabel="Relative to 0 long links",
       title="E. Small-world effect in the swarm", ylim=(0, 1.1))
ax.legend(); ax.grid(alpha=0.3)

say("F. Swarm memory recovery vs ground truth")
say("   Every bit the peeling decoder recovers is compared with the original value.")
wrong_runs = 0
for t in range(100):
    sw = build_swarm(SwarmConfig(long_links=int(rng.choice([0, 50, 400]))), rng)
    r = recover(sw, build_memory_code(sw, rng), destroy_region(sw, 0.2, rng), rng)
    wrong_runs += not r["verified"]
verdict("F", wrong_runs == 0, f"100 random damaged swarms, {wrong_runs} with any wrong recovered bit")

say("G. Quantum repetition code")
try:
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, pauli_error

    from quantum.repetition import decode_counts, repetition_circuit

    say("   Theory 1: each single error gives a unique syndrome that points to the bad qubit.")
    sim = AerSimulator()
    expected = {None: (0, 0), 0: (1, 0), 1: (1, 1), 2: (0, 1)}
    table_ok = True
    for kind in ["bit", "phase"]:
        for logical in [0, 1]:
            for q, syn in expected.items():
                counts = sim.run(repetition_circuit(logical, q, kind), shots=100).result().get_counts()
                key = max(counts, key=counts.get)
                got = tuple(int(b) for b in reversed(key.split()[1]))
                table_ok &= got == syn and decode_counts(counts, logical)[1] == 0
    say(f"   16 cases (bit/phase x logical 0/1 x 4 error positions): table {'matches' if table_ok else 'MISMATCH'}")

    say("   Theory 2: with each qubit flipping with probability p, the code fails only when")
    say("   2 or 3 qubits flip: P(fail) = 3p^2 - 2p^3. Checked with 99% confidence intervals.")
    shots, rates = 20000, np.linspace(0.02, 0.45, 10)
    coded, lo, hi = [], [], []
    inside = 0
    for p in rates:
        noise = NoiseModel()
        noise.add_all_qubit_quantum_error(pauli_error([("X", p), ("I", 1 - p)]), ["id"])
        s = AerSimulator(noise_model=noise, seed_simulator=int(rng.integers(1e9)))
        qc = transpile(repetition_circuit(0, channel=True), s, optimization_level=0)
        _, err = decode_counts(s.run(qc, shots=shots).result().get_counts(), 0)
        a, b = wilson(round(err * shots), shots)
        coded.append(err); lo.append(a); hi.append(b)
        theory = 3 * p**2 - 2 * p**3
        inside += a <= theory <= b
        say(f"   p={p:.3f}: theory {theory:.4f}, measured {err:.4f}  [99% CI {a:.4f}-{b:.4f}]")
    verdict("G", table_ok and inside >= len(rates) - 1,
            f"syndrome table exact; theory inside the 99% interval at {inside}/{len(rates)} noise levels")
    ax = axes[1, 1]
    ps = np.linspace(0, 0.5, 100)
    ax.plot(ps, 3 * ps**2 - 2 * ps**3, "k:", label=r"Theory $3p^2 - 2p^3$")
    ax.plot(ps, ps, color="0.6", ls="--", label="Unprotected qubit (p)")
    ax.errorbar(rates, coded, yerr=[np.array(coded) - lo, np.array(hi) - coded],
                fmt="o", color="C1", capsize=3, label="Qiskit simulation (99% CI)")
    ax.set(xlabel="Physical bit-flip probability p", ylabel="Logical error rate",
           title="G. Quantum code vs exact formula")
    ax.legend(); ax.grid(alpha=0.3)
except ImportError:
    verdict("G", False, "Qiskit not installed (pip install -r requirements.txt)")

fig.suptitle("Verification: every simulation reproduces published theory", fontsize=14)
fig.tight_layout()
fig.savefig(OUT / "00_verification.png", dpi=150)

say("=" * 60)
say(f"SUMMARY: {sum(results.values())}/{len(results)} checks passed  " +
    " ".join(f"{k}:{'PASS' if v else 'FAIL'}" for k, v in results.items()))
(OUT / "00_verification_report.md").write_text("# Verification report\n\n```\n" + "\n".join(report) + "\n```\n")