//! Cycle 65: the live read-family census, on the shader containers a boot
//! names in `VICTORY_TWOSLOT_CORPUS`.
//!
//! This test is `#[ignore]`d because it needs a corpus directory and the
//! title's own containers. It reads every file in place (read-only), asks the
//! two-slot translator for a translation, and prints only **counts and family
//! names**: no container bytes, file names, addresses or title strings are
//! copied, printed or committed.
//!
//! The family histogram is the process-global
//! [`victory_shader::two_slot_read_family_counts`] the two-slot gate fills as
//! it computes each program's read proof. A container that halves admits, or
//! that never reaches the two-slot gate, adds nothing.

use std::path::{Path, PathBuf};

use victory_shader::emit::{self, Options};

/// Why a two-slot read proof refused a per-lane read, as the gate names it.
const LOAD: &str = "a per-lane memory read under a two-slot wave64";
/// The LDS family the same gate names (unchanged by Cycle 65 for the shapes
/// whose write/read pair the one-wave placement cannot separate).
const LDS: &str = "LDS one console wave64 shares without barriers";

fn containers(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_dir() {
            containers(&path, out);
        } else if kind.is_file() {
            out.push(path);
        }
    }
}

#[test]
#[ignore = "reads the live corpus named by VICTORY_TWOSLOT_CORPUS; run explicitly"]
fn the_live_two_slot_read_families() {
    let Some(dir) = std::env::var_os("VICTORY_TWOSLOT_CORPUS") else {
        eprintln!("c65 census: VICTORY_TWOSLOT_CORPUS is unset; nothing to read");
        return;
    };
    let mut files = Vec::new();
    containers(Path::new(&dir), &mut files);

    // The two-slot options: a 32-lane host that carries two console lanes.
    let options = Options {
        host_wave32: true,
        wave64_two_slot: true,
        ..Options::default()
    };

    let before = victory_shader::two_slot_read_family_counts();
    let (mut translated, mut load_refused, mut lds_refused, mut other_refused) = (0u64, 0u64, 0u64, 0u64);
    for path in &files {
        // Read in place; a file that is not a container is just skipped.
        let Ok(bytes) = std::fs::read(path) else {
            continue;
        };
        match emit::translate_with(&bytes, options) {
            Ok(_) => translated += 1,
            Err(error) => {
                let text = error.to_string();
                if text.contains(LOAD) {
                    load_refused += 1;
                } else if text.contains(LDS) {
                    lds_refused += 1;
                } else {
                    other_refused += 1;
                }
            }
        }
    }
    let after = victory_shader::two_slot_read_family_counts();

    println!(
        "c65 census: files={} translated={translated} load_refused={load_refused} \
         lds_refused={lds_refused} other_refused={other_refused}",
        files.len()
    );
    for ((name, first), (_, last)) in before.iter().zip(after.iter()) {
        println!("c65 census: family={name} refusals={}", last - first);
    }
}
