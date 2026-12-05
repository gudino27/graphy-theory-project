# Expander Codes: From Error Correction to Quantum Codes and Nanobot Swarms

Graph Theory final project, Jaime Gudino.


## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt      # exact versions (requirements.txt = loose)
pytest -q                                 # 26 tests, ~20 s; also runs presentation/test_core.js if node is installed
```

Every script writes its figure and CSV to `results/` (created on first run). Each random experiment uses a fixed seed.

## Layout

| Path | Contents |
|---|---|
| `expander/codes.py` | Tanner graphs, spectral gap, vertex expansion, Sipser–Spielman flip decoder |
| `swarm/sim.py`, `banks.py`, `repair.py` | Swarm graph (3D random geometric graph + long links), shared-memory code, regional damage, peeling recovery, memory banks, self-repair |
| `quantum/repetition.py`, `path_code.py`, `ibm.py` | Repetition codes (3-qubit and any distance on a chip path), decoders, IBM Quantum helpers |
| `experiments/` | One script per result (table below) |
| `tests/test_project.py` | Test suite |
| `notebooks/` | Two interactive notebooks that go with the report & presentation  |
| `presentation/swarm_sim.html` | Interactive swarm simulator; `swarm_core.js` is its model, `test_core.js` its checks |

## Experiments

| Script | What it shows |
|---|---|
| `00_verify.py` | Run first: 7 checks against published theory (Ramanujan bound, Sipser–Spielman, consensus bound, $3p^2 - 2p^3$, ...) |
| `01_flip_decoder.py` | Flip decoder on a random expander vs a local graph with the same degrees |
| `02_swarm.py` | Swarm with light + long links: regional loss, recovered knowledge, consensus speed |
| `03_qiskit_simulator.py` | 3-qubit bit/phase-flip codes: noise sweep vs $3p^2 - 2p^3$, fake IBM backend |
| `04_ibm_hardware.py` | 3-qubit code on IBM hardware (see below) |
| `05_hardware_comparison.py` | Bare qubit vs coded error per chip, from the `04_*` CSVs |
| `06_circuit_graph.py` | Circuit graph vs chip graph: König, triangle vs Tanner path, edge colouring |
| `07_random_losses.py` | Regional vs random-bot vs random-link loss, percolation prediction |
| `08_self_repair.py` | Six repeated regional losses with and without self-repair |
| `09_real_circuit.py` | Designed vs compiled circuit of a real job (uses the cached `results/09_job_circuit.qpy`) |
| `10_memory_banks.py` | 25 long-range memory banks vs the same storage kept local |
| `11_bank_rotation.py` | Banks rotating checks as data changes; staleness formula vs measured |
| `12_bank_hierarchy.py` | Banks checking banks vs the same storage as plain checks |
| `13_menger.py` | Menger's theorem on swarm pairs; commands split over disjoint paths |
| `14_bb84.py` | BB84 eavesdropper detection, theory f/4, plus the real-chip points |
| `15_stress_map.py` | Knowledge kept under every mix of regional and random losses |
| `16_trees_and_weak_points.py` | Kruskal vs BFS broadcast tree; DFS cut vertices and bridges |
| `17_swarm_story.py` | Story videos of the model (needs ffmpeg) |
| `18_bb84_hardware.py` | BB84 on a real chip |
| `19_better_code.py` | Direct-prep d=3/d=5 codes on the best chip path vs bare qubit |
| `20_bigger_codes.py` | d=3,5,7,9 bit-flip and phase-flip codes on one 17-qubit path |
| `21_sensitivity.py` | Swarm settings varied one at a time (~10 min) |

## IBM Quantum

`cp .env.example .env` and fill in `IBM_QUANTUM_TOKEN` and `IBM_QUANTUM_INSTANCE` 
The hardware scripts (`04`, `18`, `19`, `20`) share one ladder:

```bash
python experiments/04_ibm_hardware.py --fake       # simulated IBM chip, free
python experiments/04_ibm_hardware.py              # dry run on your account, no QPU time
python experiments/04_ibm_hardware.py --live-sim   # today's calibration, simulated, no QPU time
python experiments/04_ibm_hardware.py --submit     # real run, capped by --max-seconds
python experiments/04_ibm_hardware.py --job <id>   # fetch a finished job
```

The real-hardware CSVs in `results/` are committed because they cost QPU time. Jobs behind them (ibm_marrakesh):

| Date | Job ID | Script | Result |
|---|---|---|---|
| 2026-11-05 | `dbmo7cu74qds73dsmv3g` | `18_bb84_hardware.py` | QBER 0.78% without eavesdropper, 25.96% with |
| 2026-11-05 | `dbmo9kt8mdtc73d8cfdg` | `04_ibm_hardware.py` | Code 1.84% vs bare 1.13% (data decayed during mid-circuit readout) |
| 2026-11-06 | `dbn49boou4as73b3rf0g` | `04_ibm_hardware.py --readout together` | Code 1.45% vs bare 1.12% |
| 2026-11-06 | `dbn52tc4148s7390b250` | `19_better_code.py` | $d = 3$ direct prep 0.16% vs bare 1.15% (~7×) |
| 2026-11-06 | `dbncn4c4148s7390oq70` | `20_bigger_codes.py` | $d = 3, 5, 7, 9$ beat bare 4–9×, flat with $d$ |

`09_real_circuit.py` reads job `dbmlsbhkbkrc73cpou70` (ibm_fez) once and caches it.

## Main results

- **Expander codes:** spectral ratio $\dfrac{\lambda_2}{\lambda_1} = 0.706$ vs the Ramanujan bound $\dfrac{\sqrt{c-1}+\sqrt{d-1}}{\sqrt{cd}} \approx 0.707$ for bit degree $c = 5$ and check degree $d = 10$; the flip decoder works up to ~3% errors on the expander vs 0.5% on a local graph with the same degrees.
- **Quantum (real IBM chip):** a 3-qubit code fitted to the chip's graph beat a bare qubit about 7× (0.16% vs 1.15%); BB84 caught an eavesdropper (0.78% vs 25.96%).
- **Swarm (model, 200 trials):** 25 memory banks rebuild 98.4% of data lost to a 50% region (same storage kept local: 49.2%); random losses collapse near 70%, matching percolation theory (72%).

The swarm is a graph model, not physics yet; its numbers depend on its settings (500 bots, link range 0.18, 2-hop reach, 6 bits per check).

## References

Sipser & Spielman, "Expander Codes" (1996) · Hoory, Linial & Wigderson, "Expander Graphs and Their Applications" (2006) ·
Lubotzky, Phillips & Sarnak (1988) · Marcus, Spielman & Srivastava (2015) · Tanner (1981) · Gallager (1962) ·
Watts & Strogatz (1998) · Menger (1927) · König (1936) · Bennett & Brassard (1984) · Shor & Preskill (2000) ·
Leverrier, Tillich & Zémor, "Quantum Expander Codes" (2015) · Wootters & Zurek (1982)
