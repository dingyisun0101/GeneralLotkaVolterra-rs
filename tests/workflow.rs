//! Workflow 0.17 integration test for the registered `glv` execution unit.
//!
//! This target uses `harness = false` because Workflow 0.17 runs every study in
//! an independent engine process launched from the model-linked runner, which
//! is the current executable. When the engine re-invokes this binary with a
//! `--workflow-*` argument, [`main`] hands control to
//! [`scientific_workflow::run`]; otherwise it executes the test cases below
//! sequentially and panics on the first failure.

mod support;
use support::*;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ecological_state_toolkit::initial_state::{
    InitialStateArtifactReference, InitialStateRecipe, persist_initial_state,
};
use ecological_state_toolkit::inputs::EcologicalInputs;
use ecological_state_toolkit::interaction::{
    InteractionArtifactReference, InteractionMatrix, persist_interaction_matrix,
};
use general_lotka_volterra_rs::{
    ABUNDANCE_FIELD, AggregateAbundance, SPACE_FIELD, SpatialAbundance, TOTAL_FIELD, TotalAbundance,
};
use physics_in_parallel::prelude::basic::SquareLatticeGeometry;
use scientific_workflow::artifact::{RunArchive, StorageLocation};
use scientific_workflow::persistence::{JsonPayloadDecoderRegistry, StoredStateSeriesReader};
use scientific_workflow::study::StudyPlan;

/// Upper bound on bytes materialized from the test run, far above its size.
const MATERIALIZE_LIMIT: u64 = 1 << 30;

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

struct TempProject(PathBuf);

impl TempProject {
    fn new() -> Self {
        let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("glv-workflow-{}-{sequence}", std::process::id()));
        // The authored input tree must be disjoint from storage and workspace.
        let configs = root.join("input/wf_configs");
        fs::create_dir_all(&configs).unwrap();
        let inputs = prepared_inputs(&root.join("prepared"));
        fs::write(
            configs.join("study.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "workflow_schema": 2,
                "seed": 73,
                "phases": {
                    "simulate": {
                        "tasks": [{"execution_unit": "glv"}]
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            configs.join("runtime.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "threads": 2,
                "compute": {"mode": "auto"},
                "active_phases": [0],
                "interface": "headless",
                "storage": {"backend": "filesystem", "root": root.join("results")},
                "workspace": {"root": root.join("work"), "max_bytes": MATERIALIZE_LIMIT}
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            configs.join("parameters.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "glv": {
                    "identity": "mean-field",
                    "inputs": inputs,
                    "model": {
                        "kind": "mean_field_replicator_demographic",
                        "growth": 0.0,
                        "extinction_cutoff": 0.0,
                        "time_step": 0.1,
                        "sigma": 0.0
                    },
                    "recording": {
                        "signal_interval": 1,
                        "space_interval": 1,
                        "checkpoint_interval": 1
                    },
                    "observation": {"mode": "terminal_only"},
                    "maximum_iterations": 2
                }
            }))
            .unwrap(),
        )
        .unwrap();
        Self(root)
    }

    /// Authored input folder passed to Workflow.
    fn input(&self) -> PathBuf {
        self.0.join("input")
    }

    /// Filesystem destination holding the authoritative run inventory.
    fn storage(&self) -> StorageLocation {
        StorageLocation::Filesystem {
            root: self.0.join("results"),
        }
    }

    /// Private cache for materialized artifacts.
    fn cache(&self) -> PathBuf {
        self.0.join("cache")
    }
}

impl Drop for TempProject {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_dir_all(&self.0) {
            eprintln!("failed to clean {}: {error}", self.0.display());
        }
    }
}

fn prepared_inputs(root: &Path) -> EcologicalInputs {
    let interaction = InteractionMatrix::from_rows(vec![vec![0.0, 0.0], vec![0.0, 0.0]]).unwrap();
    let interaction = persist_interaction_matrix(root, &interaction).unwrap();
    let initial = InitialStateRecipe::BalancedUniform {
        rng: indexed_rng(101),
    }
    .create(SquareLatticeGeometry::periodic(&[8, 8]).unwrap(), 2)
    .unwrap();
    let initial = persist_initial_state(root, &initial).unwrap();
    EcologicalInputs::new(
        InteractionArtifactReference::new(root.to_path_buf(), interaction.into_descriptor()),
        InitialStateArtifactReference::new(root.to_path_buf(), initial.into_descriptor()),
    )
    .unwrap()
}

fn decoders() -> JsonPayloadDecoderRegistry {
    JsonPayloadDecoderRegistry::with_capacity(3)
        .with_json_field::<AggregateAbundance>(ABUNDANCE_FIELD)
        .unwrap()
        .with_json_field::<SpatialAbundance>(SPACE_FIELD)
        .unwrap()
        .with_json_field::<TotalAbundance>(TOTAL_FIELD)
        .unwrap()
}

/// Runs one two-iteration mean-field study headless and checks its recording.
fn workflow_uses_prepared_inputs_and_records_requested_noise_seed() {
    let project = TempProject::new();
    let handle = scientific_workflow::start(&project.input()).unwrap();
    let status = handle.wait().unwrap();
    assert_eq!(
        serde_json::to_value(status.outcome).unwrap(),
        "completed",
        "{:?}",
        status.message
    );

    let archive = RunArchive::open(&project.storage(), &handle.run_id).unwrap();
    let member = member_prefix(&archive, "mean-field");
    let lease = archive
        .materialize(&member, &project.cache(), MATERIALIZE_LIMIT)
        .unwrap();
    let reader =
        StoredStateSeriesReader::open_completed_recording(lease.path(), decoders()).unwrap();
    let final_state = reader.read_latest_state_from_stream("checkpoint").unwrap();
    assert_eq!(final_state.time().iteration(), 2);
    assert_eq!(
        final_state
            .payload::<AggregateAbundance>(ABUNDANCE_FIELD)
            .unwrap()
            .as_slice(),
        &[0.5, 0.5]
    );
    assert!(
        final_state
            .payload::<SpatialAbundance>(SPACE_FIELD)
            .unwrap()
            .is_none()
    );
    assert_eq!(
        *final_state.payload::<TotalAbundance>(TOTAL_FIELD).unwrap(),
        1.0
    );

    let requests = reader.user_metadata()["workflow"]["seed_derivation"]["requests"]
        .as_array()
        .unwrap();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0]["scope"], "member");
    assert_eq!(requests[0]["member_identity"], "mean-field");
    assert_eq!(requests[0]["purpose"], "noise");
    assert!(requests[0]["seed"].is_u64());

    let completion = &reader.terminal_metadata()["completion_reason"];
    assert_eq!(completion["kind"], "maximum_iterations");
    assert_eq!(completion["terminal_state"]["iteration"], 2);
    assert_eq!(
        completion["terminal_state"]["composition"],
        serde_json::json!([0.5, 0.5])
    );
}

/// Returns the logical archive prefix of the recording of one member.
///
/// Every task commits a `workflow-result.json` (task-result v3) whose
/// `workload.members[*].artifacts.prefix` locates each member's recording in
/// the run inventory. Exactly one member named `identity` must exist, so an
/// ambiguous or missing result fails loudly.
fn member_prefix(archive: &RunArchive, identity: &str) -> String {
    let mut matches = Vec::new();
    for key in archive
        .manifest()
        .artifacts
        .keys()
        .filter(|key| key.ends_with("/workflow-result.json"))
    {
        let result: serde_json::Value =
            serde_json::from_reader(archive.reader(key).unwrap()).unwrap();
        for member in result["workload"]["members"]
            .as_array()
            .into_iter()
            .flatten()
        {
            if member["identity"] == identity {
                matches.push(member["artifacts"]["prefix"].as_str().unwrap().to_owned());
            }
        }
    }
    assert_eq!(matches.len(), 1, "member {identity}: {matches:?}");
    matches.pop().unwrap()
}

/// Validates the private example workspaces of a source checkout.
///
/// Runs only when `GLV_CHECK_EXAMPLES=1`, because the examples are excluded
/// from the published package.
fn checked_in_examples_use_the_standard_provider_without_state_files() {
    let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
    for name in [
        "mean_field_replicator",
        "mean_field_replicator_demographic",
        "spatial_general_lotka_volterra",
        "spatial_replicator",
    ] {
        let project = repository.join("examples").join(name);
        assert!(
            !project.join("wf_configs/states").exists(),
            "{name} must obtain its schema from GlvUnit's standard provider"
        );
        StudyPlan::load(&project).unwrap_or_else(|error| {
            panic!("{name} must preflight through Workflow's public boundary: {error}")
        });
        let parameters: serde_json::Value =
            serde_json::from_slice(&fs::read(project.join("wf_configs/parameters.json")).unwrap())
                .unwrap();
        let mut inputs = parameters["glv"]["inputs"].clone();
        for field in ["interaction", "initial_state"] {
            let root = inputs[field]["artifact_root"].as_str().unwrap();
            inputs[field]["artifact_root"] = serde_json::to_value(project.join(root)).unwrap();
        }
        let inputs: EcologicalInputs = serde_json::from_value(inputs).unwrap();
        let (interaction, initial) = inputs
            .resolve()
            .unwrap_or_else(|error| {
                panic!("{name} must load its checked-in ecological inputs: {error}")
            })
            .into_parts();
        assert_eq!(interaction.species(), 2);
        assert_eq!(interaction.coefficient(0, 1), 1.0);
        assert_eq!(interaction.coefficient(1, 0), -1.0);
        assert_eq!(initial.counts(), &[8, 8]);
    }
}

/// Dispatches engine re-invocations to Workflow, otherwise runs the tests.
fn main() -> Result<(), scientific_workflow::WorkflowError> {
    if std::env::args()
        .nth(1)
        .is_some_and(|arg| arg.starts_with("--workflow-"))
    {
        return scientific_workflow::run(Path::new("."));
    }
    workflow_uses_prepared_inputs_and_records_requested_noise_seed();
    println!("test workflow_uses_prepared_inputs_and_records_requested_noise_seed ... ok");
    if std::env::var("GLV_CHECK_EXAMPLES").as_deref() == Ok("1") {
        checked_in_examples_use_the_standard_provider_without_state_files();
        println!("test checked_in_examples_use_the_standard_provider_without_state_files ... ok");
    }
    Ok(())
}
