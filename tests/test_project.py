import importlib.util
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from expander.codes import flip_decode, random_tanner_graph, second_singular_value
from swarm.sim import SwarmConfig, build_memory_code, build_swarm, destroy_region, recover

def load_hw():
    spec = importlib.util.spec_from_file_location("hw", ROOT / "experiments" / "04_ibm_hardware.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

@pytest.fixture(scope="module")
def graph():
    return random_tanner_graph(500, 5, 10, np.random.default_rng(0))

def test_graph_is_simple_and_biregular(graph):
    assert all(len(set(row)) == 5 for row in graph.var_checks)
    assert all(len(vs) == 10 for vs in graph.check_vars)

def test_near_ramanujan(graph):
    l2, l1 = second_singular_value(graph)
    bound = (np.sqrt(4) + np.sqrt(9)) / np.sqrt(50)
    assert l2 / l1 <= bound * 1.05

def test_every_single_error_corrected(graph):
    for v in range(graph.n):
        e = np.zeros(graph.n, np.uint8); e[v] = 1
        assert not flip_decode(graph, e).any()

def test_flips_always_reduce_unsatisfied_checks(graph):
    rng = np.random.default_rng(1)
    for _ in range(50):
        hist = []
        flip_decode(graph, (rng.random(graph.n) < 0.05).astype(np.uint8), history=hist)
        assert all(b < a for a, b in zip(hist, hist[1:]))

def test_swarm_recovery_matches_ground_truth():
    rng = np.random.default_rng(2)
    for L in (0, 100):
        sw = build_swarm(SwarmConfig(n_bots=200, long_links=L), rng)
        r = recover(sw, build_memory_code(sw, rng), destroy_region(sw, 0.2, rng), rng)
        assert r["verified"]
        assert r["known_after"] >= r["known_before"]

@pytest.mark.parametrize("kind", ["bit", "phase"])
def test_syndrome_table(kind):
    from qiskit_aer import AerSimulator
    from quantum.repetition import decode_counts, repetition_circuit
    sim = AerSimulator()
    expected = {None: "00", 0: "01", 1: "11", 2: "10"}
    for logical in (0, 1):
        for q, syn in expected.items():
            counts = sim.run(repetition_circuit(logical, q, kind), shots=50).result().get_counts()
            assert set(counts) == {f"{_data(logical, q)} {syn}"}
            assert decode_counts(counts, logical)[1] == 0

def _data(logical, q):
    bits = [logical] * 3
    if q is not None:
        bits[q] ^= 1
    return "".join(str(b) for b in reversed(bits))

def test_hardware_pipeline_on_fake_chip(tmp_path):
    from qiskit_ibm_runtime import SamplerV2
    from qiskit_ibm_runtime.fake_provider import FakeFez
    hw = load_hw()
    hw.OUT = tmp_path
    backend = FakeFez()
    result = SamplerV2(mode=backend).run(hw.build_circuits(backend), shots=500).result()
    rows = hw.report(result, "test", "out.csv")
    assert (tmp_path / "out.csv").exists()
    for q, logical, single, corrected in rows:
        if q == 0:
            assert single > 0.8 and corrected < 0.15

def test_live_sim_is_seeded_and_corrects(tmp_path):
    from qiskit_ibm_runtime import SamplerV2
    from qiskit_ibm_runtime.fake_provider import FakeFez
    hw = load_hw()
    hw.OUT = tmp_path
    backend = FakeFez()
    circuits = hw.build_circuits(backend)

    def run():
        sampler = SamplerV2(mode=hw.live_simulator(backend), options={"simulator": {"seed_simulator": hw.SEED}})
        return sampler.run(circuits, shots=500).result()

    a, b = run(), run()
    for pa, pb in zip(a, b):
        assert pa.data.out.get_bitstrings() == pb.data.out.get_bitstrings()
    for q, logical, single, corrected in hw.report(a, "test", "out.csv"):
        if q == 0:
            assert single > 0.8 and corrected < 0.15

def test_env_credentials_are_used(monkeypatch):
    import qiskit_ibm_runtime
    hw = load_hw()
    seen = {}

    class FakeService:
        def __init__(self, **kw):
            seen.update(kw)

    monkeypatch.setattr(qiskit_ibm_runtime, "QiskitRuntimeService", FakeService)
    monkeypatch.setenv("IBM_QUANTUM_TOKEN", "test-token-not-real")
    monkeypatch.setenv("IBM_QUANTUM_INSTANCE", "crn:test")
    hw.get_service()
    assert seen == {"token": "test-token-not-real", "instance": "crn:test"}

@pytest.mark.parametrize("encoder", ["center", "path", "star"])
def test_encoders_are_correct_quantum_codes(encoder):
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    from quantum.repetition import repetition_circuit
    qc = repetition_circuit(0, None, encoder=encoder)
    qc.remove_final_measurements()
    prep = QuantumCircuit(5)
    prep.h(1 if encoder == "center" else 0)
    probs = Statevector(qc.compose(prep, front=True)).probabilities_dict()
    assert set(k for k, p in probs.items() if p > 1e-9) == {"00000", "00111"}
    assert abs(probs["00000"] - 0.5) < 1e-9

def test_graph_facts_behind_the_circuit_design():
    import networkx as nx
    from networkx.algorithms import isomorphism
    from qiskit import transpile
    from qiskit_ibm_runtime.fake_provider import FakeBrisbane, FakeFez, FakeTorino
    from quantum.repetition import interaction_graph, repetition_circuit
    star = interaction_graph(repetition_circuit(0, None, encoder="star"))
    center = interaction_graph(repetition_circuit(0, None))
    assert sum(nx.triangles(star).values()) // 3 == 1 and not nx.is_bipartite(star)
    assert nx.is_isomorphic(center, nx.path_graph(5)) and nx.is_bipartite(center)
    for B in (FakeBrisbane, FakeTorino, FakeFez):
        b = B()
        chip = nx.Graph()
        chip.add_edges_from(list(b.coupling_map.get_edges()))
        assert nx.is_bipartite(chip)
        assert not isomorphism.GraphMatcher(chip, star).subgraph_is_monomorphic()
        assert isomorphism.GraphMatcher(chip, center).subgraph_is_monomorphic()
        t = transpile(repetition_circuit(0, 0), b, optimization_level=1, seed_transpiler=1)
        assert sum(1 for i in t.data if i.operation.num_qubits == 2) == 10

def test_bare_baseline_sits_on_the_codes_qubits():
    from qiskit import transpile
    from qiskit_ibm_runtime.fake_provider import FakeTorino
    from quantum.repetition import bare_baseline_circuits, repetition_circuit
    b = FakeTorino()
    coded = transpile(repetition_circuit(0, None), b, optimization_level=1, seed_transpiler=1)
    bare = bare_baseline_circuits(b, coded)
    assert len(bare) == 6
    assert sorted({c.layout.initial_index_layout()[0] for c in bare}) == sorted(coded.layout.initial_index_layout()[:3])

def test_random_losses_are_what_they_claim():
    from swarm.sim import destroy_random, drop_links
    rng = np.random.default_rng(7)
    sw = build_swarm(SwarmConfig(n_bots=200, long_links=50), rng)
    checks = build_memory_code(sw, rng)
    alive = destroy_random(sw, 0.3, rng)
    assert (~alive).sum() == 60
    assert recover(sw, checks, alive, rng)["verified"]
    cut = drop_links(sw, 0.5, rng)
    assert cut.graph.number_of_nodes() == 200
    assert abs(cut.graph.number_of_edges() / sw.graph.number_of_edges() - 0.5) < 0.1
    assert set(cut.graph.edges) <= set(sw.graph.edges)
    assert recover(cut, checks, np.ones(200, bool), rng)["verified"]

def test_self_repair_rules():
    import networkx as nx
    from swarm.repair import encode, lose_and_recover, repair
    rng = np.random.default_rng(3)
    sw = build_swarm(SwarmConfig(n_bots=300, long_links=30), rng)
    light = sw.graph.copy(); light.remove_edges_from(sw.long_edges)
    truth = rng.integers(0, 2, 300); host = np.arange(300)
    dead = set(np.argsort(np.linalg.norm(sw.pos - 0.5, axis=1))[:60].tolist())
    known, main = lose_and_recover(sw.graph, host, encode(sw.graph, host, truth, rng), truth, dead)
    alive = set(range(300)) - dead
    kits = set(list(main)[:10])
    built, rounds, hops, used = repair(sw.graph, light, alive, sorted(dead), rng, kits, set(), 0.0, 99)
    assert len(built) == used["kit"] <= 10 and len(used["kits_left"]) == 10 - len(built)
    present = set(alive)
    for s in built:
        assert any(nb in present for nb in light.neighbors(s)); present.add(s)
    built2, _, hops2, used2 = repair(sw.graph, light, alive, sorted(dead), rng, set(), set(dead), 0.0, 99)
    assert used2["salvage"] == len(built2) > 0 and hops2 == []

def test_menger_kruskal_and_dfs_on_a_swarm():
    import importlib.util
    import networkx as nx
    spec = importlib.util.spec_from_file_location("e16", ROOT / "experiments" / "16_trees_and_weak_points.py")
    e16 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e16)
    rng = np.random.default_rng(5)
    sw = build_swarm(SwarmConfig(n_bots=150, long_links=10), rng)
    g = sw.graph.subgraph(max(nx.connected_components(sw.graph), key=len)).copy()
    nodes = list(g)
    for _ in range(15):
        s, t = rng.choice(nodes, 2, replace=False)
        if not g.has_edge(s, t):
            assert len(list(nx.node_disjoint_paths(g, s, t))) == len(nx.minimum_node_cut(g, s, t))
    for u, v in g.edges:
        g[u][v]["energy"] = float(np.sum((sw.pos[u] - sw.pos[v]) ** 2))
    mst = e16.kruskal(g, "energy")
    assert nx.is_tree(mst)
    assert abs(mst.size("energy") - nx.minimum_spanning_tree(g, weight="energy", algorithm="prim").size("energy")) < 1e-9
    for v in nx.articulation_points(g):
        h = g.copy(); h.remove_node(v)
        assert nx.number_connected_components(h) > 1

def test_readout_together_gives_the_same_syndromes():
    from qiskit_aer import AerSimulator
    from quantum.repetition import decode_counts, repetition_circuit
    sim = AerSimulator()
    for logical in (0, 1):
        for q in (None, 0, 1, 2):
            a = sim.run(repetition_circuit(logical, q), shots=50, seed_simulator=1).result().get_counts()
            b = sim.run(repetition_circuit(logical, q, readout="together"), shots=50, seed_simulator=1).result().get_counts()
            assert set(a) == set(b) and decode_counts(b, logical)[1] == 0

def test_path_code_corrects_up_to_floor_d_over_2_errors():
    import itertools
    from qiskit_aer import AerSimulator
    from quantum.path_code import correction, decode_path_counts, path_code_circuit
    from quantum.repetition import LOOKUP
    sim = AerSimulator()
    for s, q in LOOKUP.items():
        e = correction(list(s)); assert e == [int(i == q) for i in range(3)]
    for d in (3, 5):
        for logical in (0, 1):
            for k in range((d - 1) // 2 + 1):
                for errs in itertools.combinations(range(d), k):
                    qc = path_code_circuit(d, logical, errs)
                    assert sum(1 for i in qc.data if i.operation.num_qubits == 2) == 2 * (d - 1)
                    counts = sim.run(qc, shots=20, seed_simulator=1).result().get_counts()
                    assert decode_path_counts(counts, d, logical)[1] == 0

def test_phase_flip_path_code_corrects_z_errors():
    import itertools
    from qiskit_aer import AerSimulator
    from quantum.path_code import decode_path_counts, path_code_circuit
    sim = AerSimulator()
    for d in (3, 5):
        for logical in (0, 1):
            for k in range((d - 1) // 2 + 1):
                for errs in itertools.combinations(range(d), k):
                    counts = sim.run(path_code_circuit(d, logical, errs, basis="X"), shots=20, seed_simulator=1).result().get_counts()
                    assert decode_path_counts(counts, d, logical)[1] == 0

def test_banked_swarm_has_the_three_codes_and_banks_beat_the_local_control():
    from swarm.banks import BANK_CHECKS, BANKS, build_banked_swarm
    rng = np.random.default_rng(11)
    gain = []
    for _ in range(4):
        sw, banks, codes = build_banked_swarm(rng)
        n = sw.cfg.n_bots
        assert len(set(banks)) == BANKS and len(codes["A"]) == 2 * n
        assert len(codes["B"]) == 3 * n and len(codes["C"]) == 2 * n + BANKS * BANK_CHECKS
        assert all(sw.graph.has_edge(a, b) for a in banks for b in banks if a != b)
        alive = destroy_region(sw, 0.3, rng)
        state = rng.integers(1 << 32)
        r = {k: recover(sw, codes[k], alive, np.random.default_rng(state)) for k in "BC"}
        assert r["B"]["verified"] and r["C"]["verified"]
        gain.append(r["C"]["known_after"] - r["B"]["known_after"])
    assert np.mean(gain) > 0.05

def test_bank_rotation_freshness_matches_theory():
    from swarm.banks import fresh_mask
    rng = np.random.default_rng(12)
    checks = [(0, rng.choice(500, 6, replace=False)) for _ in range(500)]
    assert fresh_mask(500, checks, 0, rng, change_prob=0.0, rounds=50)[0].all()
    assert not fresh_mask(500, checks, 0, rng, change_prob=0.5, rounds=50)[0].any()
    assert fresh_mask(500, checks, 500, rng, change_prob=0.2, rounds=50)[0].all()
    u, per_round = 0.01, 25
    T, q = 500 / per_round, (1 - u) ** 6
    theory = (1 - q ** T) / (T * (1 - q))
    measured = np.mean([fresh_mask(500, checks, per_round, rng, u, 400)[0].mean() for _ in range(20)])
    assert abs(measured - theory) < 0.03

def test_regrouping_reconnects_survivors_and_keeps_the_floor():
    import networkx as nx
    from swarm.banks import build_banked_swarm, regroup
    rng = np.random.default_rng(13)
    sw, banks, codes = build_banked_swarm(rng)
    alive = destroy_region(sw, 0.5, rng)
    alive[rng.choice(np.flatnonzero(alive), 150, replace=False)] = False
    survivors = np.flatnonzero(alive)
    before = nx.number_connected_components(sw.graph.subgraph(survivors))
    rg = regroup(sw, alive)
    assert before > 1 and nx.number_connected_components(rg.graph.subgraph(survivors)) == 1
    assert rg.graph.number_of_edges() - sw.graph.number_of_edges() == before - 1
    r = recover(rg, codes["C"], alive, rng)
    assert r["verified"] and r["known_after"] >= alive.mean() - 1e-12

def test_meta_parity_rebuilds_a_dead_banks_checks():
    spec = importlib.util.spec_from_file_location("e12", ROOT / "experiments" / "12_bank_hierarchy.py")
    e12 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e12)
    rng = np.random.default_rng(14)
    sw, banks, local, bank_checks, groups, meta_holder, extra = e12.setup(rng)
    assert sorted(b for g in groups for b in g) == sorted(banks) and all(len(g) == 5 for g in groups)
    rebuilt_any = False
    for f in (0.3, 0.5):
        alive = destroy_region(sw, f, rng)
        state = rng.integers(1 << 32)
        a, _ = e12.decode(sw, alive, local, bank_checks, groups, meta_holder, extra, "banks", np.random.default_rng(state))
        b, nb = e12.decode(sw, alive, local, bank_checks, groups, meta_holder, extra, "meta", np.random.default_rng(state))
        assert b >= a - 1e-12
        rebuilt_any |= nb > 0
    assert rebuilt_any

def test_js_simulator_core():
    import shutil
    import subprocess
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    out = subprocess.run([node, str(ROOT / "presentation" / "test_core.js")], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and "FAIL" not in out.stdout, out.stdout[-800:]