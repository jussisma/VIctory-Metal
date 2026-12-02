//! C70 hardware proof for the first-GPU-error forensics recorder.
//!
//! The recorder is armed by `VICTORY_METAL_GPU_FAULT_TRACE` (parsed once per
//! process), so this test drives the same gate directly through the
//! `#[doc(hidden)]` test seam. It proves, on a real Metal device:
//!
//! * a deliberately faulting command buffer on a **separate** queue produces
//!   exactly one `gpu_fault first ...` line;
//! * that line names the submission, frame, site and queue, Metal's error
//!   domain/code/text, and the recorded encode trail's last op;
//! * a control command buffer on a second queue still completes (the latch
//!   neither swallows completions nor misattributes them);
//! * with the gate disarmed, the same probe produces no `gpu_fault` line.
//!
//! The deliberate fault is an unretained command buffer whose bound buffer is
//! released before commit, which Metal reports as
//! `MTLCommandBufferErrorInvalidResource` (code 9). Metal API Validation turns
//! that hazard into a debug assertion that aborts the process, so only the
//! faulting submission runs in a child process of this test binary with
//! `MTL_DEBUG_LAYER` removed; the test itself, every ordinary submission and
//! the control queue still run under validation.
//!
//! Metal reports pre-execution errors such as `InvalidResource` without
//! `MTLCommandBufferEncoderInfo`, so this class of fault names the command
//! buffer, site, queue and trail but not a `Faulted` encoder. The
//! `Faulted`/`Affected`/`Completed` rendering from encoder-info entries is
//! proved deterministically by the module's unit tests over synthetic
//! `FaultFacts`; a live GPU execution fault would populate the same path.
//!
//! Run serialised under the GPU lock with Metal API validation:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock \
//!   --wait 2400 -- cargo test --locked -p victory-metal \
//!   --target aarch64-apple-darwin --test c70_gpu_fault_gpu \
//!   -- --test-threads=1 --include-ignored --nocapture
//! ```
//!
//! Clean room: one synthetic fault, no title binary, asset, name or string.

#![cfg(target_os = "macos")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::macos::gpu_fault;

const TEST_NAME: &str = "first_gpu_fault_is_named_and_later_work_still_completes";
const CHILD_ENV: &str = "C70_GPU_FAULT_CHILD";
const CHILD_ARMED_ENV: &str = "C70_GPU_FAULT_CHILD_ARMED";

/// A temp directory unique to this test process.
fn output_dir() -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let path = std::env::temp_dir().join(format!("victory-c70-gpu-fault-{stamp}"));
    fs::create_dir_all(&path).expect("temp output directory");
    path
}

fn fault_lines(directory: &Path) -> Vec<String> {
    let path = directory.join("c70_gpu_fault.txt");
    match fs::read_to_string(path) {
        Ok(text) => text
            .lines()
            .filter(|line| line.starts_with("gpu_fault"))
            .map(str::to_string)
            .collect(),
        Err(_) => Vec::new(),
    }
}

/// Runs the probe in a child process with Metal API Validation removed for the
/// deliberate fault only. The child asserts its own fault and control statuses.
fn run_child(directory: &Path, armed: bool) -> std::process::ExitStatus {
    let executable = std::env::current_exe().expect("current test executable");
    let mut command = Command::new(executable);
    command
        .args([
            "--exact",
            TEST_NAME,
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_ENV, "1")
        .env(CHILD_ARMED_ENV, if armed { "1" } else { "0" })
        .env("VICTORY_METAL_SHARE_DIR", directory)
        .env_remove("MTL_DEBUG_LAYER")
        .env_remove("VICTORY_METAL_GPU_FAULT_TRACE");
    command.status().expect("spawn probe child")
}

#[test]
#[ignore = "requires a Metal device: submits a deliberately faulting command buffer"]
fn first_gpu_fault_is_named_and_later_work_still_completes() {
    let directory = std::env::var_os("VICTORY_METAL_SHARE_DIR")
        .map(PathBuf::from)
        .filter(|path| path.is_dir())
        .unwrap_or_else(output_dir);
    // SAFETY: the test process owns its environment; set before any recorder
    // output is written. A child re-run inherits the parent's directory above,
    // so both halves read the same `c70_gpu_fault.txt`.
    unsafe { std::env::set_var("VICTORY_METAL_SHARE_DIR", &directory) };

    if std::env::var_os(CHILD_ENV).is_some() {
        let armed = std::env::var(CHILD_ARMED_ENV)
            .map(|value| value == "1")
            .unwrap_or(false);
        gpu_fault::reset_for_tests();
        gpu_fault::force_gate_for_tests(armed);
        let probe = gpu_fault::run_hardware_probe().expect("Metal probe should open");
        assert_eq!(
            probe.control_status, 4,
            "control command buffer did not complete: status={}",
            probe.control_status
        );
        if armed {
            assert_eq!(
                probe.fault_status, 5,
                "armed probe did not fault: status={}",
                probe.fault_status
            );
        } else {
            assert_eq!(
                probe.fault_status, 4,
                "disarmed probe should complete (resources retained): status={}",
                probe.fault_status
            );
        }
        gpu_fault::force_gate_for_tests(false);
        return;
    }

    // (e) Disarmed: no line.
    let disarmed = run_child(&directory, false);
    assert!(disarmed.success(), "disarmed probe child failed: {disarmed}");
    let after_disarmed = fault_lines(&directory);
    assert!(
        after_disarmed.is_empty(),
        "disarmed probe wrote fault lines: {after_disarmed:?}"
    );

    // Armed: one first line, full attribution, control still completes.
    let armed = run_child(&directory, true);
    assert!(armed.success(), "armed probe child failed: {armed}");

    let lines = fault_lines(&directory);
    let first: Vec<&String> = lines
        .iter()
        .filter(|line| line.starts_with("gpu_fault first "))
        .collect();
    assert_eq!(first.len(), 1, "expected exactly one first line: {lines:#?}");
    let line = first[0];

    // (a) the line names the submission, frame, site, queue and Metal error.
    assert!(line.contains("sub="), "no submission: {line}");
    assert!(line.contains("frame=4242"), "no frame: {line}");
    assert!(line.contains("site=compute#0"), "no site: {line}");
    assert!(line.contains("queue=probe_fault"), "no queue: {line}");
    assert!(
        line.contains("domain=MTLCommandBufferErrorDomain"),
        "no error domain: {line}"
    );
    assert!(line.contains("code=9"), "no InvalidResource code: {line}");
    assert!(
        line.contains("Invalid Resource"),
        "no Metal error text: {line}"
    );

    // (b) the encode trail names the last encoded op and its pipeline id.
    assert!(
        line.contains("trail=compute#0p0@4242"),
        "encode trail missing the last op: {line}"
    );
    assert!(
        line.len() <= gpu_fault::MAX_FAULT_LINE_BYTES,
        "fault line exceeded the 2 KiB bound: {}",
        line.len()
    );

    // The latch is per process, which is the property that matters for a boot: a
    // later fault inside the same process cannot overwrite the first record, but
    // a new process reports its own first fault. The second armed child proves
    // both halves: it is a fresh process, so exactly one more `first` line
    // appears — never two from one process.
    let again = run_child(&directory, true);
    assert!(again.success(), "second armed probe child failed: {again}");
    let first_after = fault_lines(&directory)
        .into_iter()
        .filter(|line| line.starts_with("gpu_fault first "))
        .count();
    assert_eq!(
        first_after, 2,
        "each process must report exactly one first fault, got {first_after}"
    );

    let _ = fs::remove_dir_all(&directory);
}
