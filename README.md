# Compiling Quantum Graph States on a Line With Per-Link Gate Bounds

The compiler takes a graph and returns an output order and an adjacent-gate circuit. The cost certificate contains the binary cut rank and actual controlled-X count at each link. The experiments use simulated channels with archived IBM Quantum calibrations.

## Check the archived results

Use Python 3.11 in a virtual environment. Run the following commands at the repository root. The plotting program reads the saved results directly and writes selectable vector figures to `article/figures`.

~~~sh
python -m pip install -r requirements.txt
python src/dynamic_circuits/state_results.py full
python src/dynamic_circuits/state_scale_results.py full
python src/dynamic_circuits/state_summary.py
python src/dynamic_circuits/plot_state_results.py
~~~

Under `results/dynamic_circuits/bus`, the main comparison is in `state_study_full`. The selected circuits and their candidate scores are in `state_full`. Independent cross-date scores are in `state_drift_full` and `state_drift_full_matching`. Bell-pair scores are in `state_pairs_full`. The larger-path comparisons use `state_scale_refined_full` and `state_transfer_full`. Each pair is indexed by device and graph. The 105 endpoint choices on one graph share a compilation.

## Recompute

The benchmark circuit inputs come from MQT Bench. Physical paths and the graph inputs are under `data/dynamic_circuits/bus`. Use the following command to extract the archived 2024 and 2026 calibrations from the two public Qiskit IBM Runtime wheels. The installed version supplies the 2025 targets.

~~~sh
python -c "import sys; sys.path.insert(0,'src'); from dynamic_circuits import bus_history,bus_new_devices; bus_history.acquire(); bus_new_devices.acquire()"
~~~

Use the small panels first. For the complete runs replace `smoke` with `full` in each command. Dependencies such as the exact fixed-order table and the frozen cross-date programs are included. A rerun replaces the corresponding local outputs.

~~~sh
python src/dynamic_circuits/state_exact.py smoke
python src/dynamic_circuits/state_intervals.py smoke
python src/dynamic_circuits/state_weighted.py smoke
python src/dynamic_circuits/state_bench.py smoke
python src/dynamic_circuits/state_cycle_bench.py smoke
python src/dynamic_circuits/state_drift.py smoke
python src/dynamic_circuits/state_drift.py smoke --matching
python src/dynamic_circuits/state_pairs.py smoke
python src/dynamic_circuits/state_scale.py smoke
python src/dynamic_circuits/state_scale.py frontier_smoke
python src/dynamic_circuits/state_scale.py refined_smoke
python src/dynamic_circuits/state_transfer.py smoke
~~~

The reference includes the line-mapping adaptations described in the supplementary material. The annealed exchange network loads the authors' two modules at a fixed commit with file digests. The other routing decisions are reimplementations. To recompute the comparison portfolio in a shell, run the following stages in order. All baseline inputs to the state experiments are also included in the repository.

~~~sh
python src/dynamic_circuits/bus_cut_bench.py full
python src/dynamic_circuits/bus_cut_bench.py transfer
python src/dynamic_circuits/bus_graph_scale.py matched_full
for panel in full transfer external confirm
do
  python src/dynamic_circuits/bus_clock_bench.py "$panel"
  python src/dynamic_circuits/summarize_clock.py "$panel"
  python src/dynamic_circuits/bus_graph_bench.py "$panel"
  python src/dynamic_circuits/summarize_graph.py "$panel"
  python src/dynamic_circuits/bus_graph_polish.py "$panel"
  python src/dynamic_circuits/summarize_polish.py "$panel"
  python src/dynamic_circuits/bus_graph_screen.py "$panel"
done
python src/dynamic_circuits/summarize_graph_study.py full
~~~

The full scripts record the random seeds. Compilation time depends on the processor and concurrent workload. Candidate selection uses planning scores. The independent thermal validation uses distinct random streams.
