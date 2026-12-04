//! Native ARM64 Metal backend producer (`VICTORY_BACKEND=metal`).
//!
//! Reserved by the orchestrator so the producer and the native presenter own
//! separate files. `producer` translates recorded D3D12 command-list state into
//! version 3 wire submissions; `present` connects the swapchain present path to
//! the host's IOSurface presenter without D3DMetal and without CPU readback.
//!
//! `pso` registers title buffers (kind 2) and precompiled pipelines (kind
//! 4/129) through the same transport and owns the IRConverter pool wiring.
//!
//! Neither module may fall back to D3D12/D3DMetal after native submission
//! starts: an unimplemented opcode returns an explicit error (ADR-008).

pub mod abi_trace;
/// Cycle 79: pending tokens for graphics first binds whose host registration
/// runs beside the render thread, resolved right before a submission encodes.
pub mod async_bind;
pub mod bindings;
pub mod client;
pub mod copy;
pub mod fence_page_guest;
/// The target-independent record cores of the three hot list operations.
pub mod list_fast;
/// Cycle 83: record-time versus execute-time descriptor bytes (diagnostic).
#[cfg(all(windows, feature = "diagnostics"))]
pub mod late_audit;
/// C70: counts the overlap of native pipeline registration (translation in
/// flight) with the first bind of a pipeline, the leading hypothesis for the
/// world-load guest fault.
pub mod overlap;
pub mod present;
pub mod producer;
pub mod pso;
pub mod queue;
pub mod sampler;
pub mod shader_translate;
pub mod state;
pub mod table_cache;
pub mod telemetry;
