# Mean-field replicator with demographic noise

This Workflow 0.18.1 project selects `mean_field_replicator_demographic`. It
consumes the same checked-in `EcologicalInputs` fixture as the deterministic and
spatial examples, then requests one member-scoped runtime seed named `noise`.
Workflow records the actual derived seed with the member output.

The task declares no local state JSON; `GlvUnit` supplies Ecological State Toolkit's canonical
ecological schema through Workflow's standard provider API.

Stochastic GLV uses `observation.mode = terminal_only`; deterministic
equilibrium evidence is intentionally unavailable under active noise.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install \
  "scientific_workflow-0.7.2-cp314-abi3-manylinux_2_28_x86_64.whl[npy]"
cargo run --manifest-path examples/mean_field_replicator_demographic/Cargo.toml -- --wait
```

The final reserved `$npy` phase converts the completed member recording into
current v3 manifests and C-contiguous arrays.

Linux and Python 3.14+ are required. Activate `.venv` before every launch,
including in each new shell; Cargo does not install or activate Python. Keep
`wf_configs/study.json`, `runtime.json` and `parameters.json` in their standard locations.

The study runs headless in an independent Workflow engine; `--wait` returns its
actual outcome. `wf_configs/runtime.json` places results and the workspace under
`/tmp/glv-examples/`; change both (absolute, outside this folder) before real use.
Attach `workflow-dashboard SOCKET` to the printed socket to watch a live run. After
a disk-guard pause, free space and send `workflow resume SOCKET`.

Workflow captures the authored inputs and runner before execution and commits
task-result v3 receipts; results are read through the run inventory under the
storage root. The private example consumes published GLV 0.22.0 / Workflow
0.18.1; it is not published. Download the Python 0.7.2 wheel from the Workflow
v0.18.1 release and verify it against `SHA256SUMS`.
