//! Asynchronous first binds of graphics pipelines (Cycle 79).
//!
//! `c78-final` died in the title's own 30 s liveness watchdog: at world load
//! the title created about 23,500 pipeline state objects in four seconds, the
//! bounded prewarm queue refused 64,534 of them, and the first world frame then
//! bound 121 of the unregistered ones **serially** on the render thread at
//! 150-400 ms each (one cold Metal compile per bind), all inside frame 1838.
//! An M4 Max compiles one cold pipeline in about 180 ms alone and about 38 per
//! second at twelve-way concurrency, so no compile-gate setting can bring a
//! serial chain of 121 below the watchdog; only running the binds' host
//! registrations side by side can.
//!
//! This module is the portable half of that change. A graphics first bind that
//! has nothing registered yet still prepares its stages on the bind thread (so
//! a guest-side refusal stays synchronous and exact), then receives a **pending
//! token** from [`reserve`] instead of a host id and hands the host round trip
//! to a worker. The list records the token like any id. Right before a
//! submission is encoded, [`resolve_submission`] waits for every token that
//! submission names, swaps in the host id, and — when a registration was
//! refused — drops exactly the draws that would have run with it, counted by
//! name. The host never sees a token.
//!
//! Tokens live above [`TOKEN_BASE`]; host ids are minted from a small counter
//! and never reach that range.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use victory_metal::wire_v3::CommandV3;

/// Every pending token is at least this value; a host id never is.
pub const TOKEN_BASE: u64 = 1 << 62;

/// How long one submission waits for one pending registration before treating
/// it as refused. The host's own compile gate refuses an admission after
/// 120 s, so this only fires for a wedged transport.
pub const RESOLVE_TIMEOUT: Duration = Duration::from_secs(150);

/// Whether `id` is a pending token rather than a host pipeline id.
pub const fn is_token(id: u64) -> bool {
    id >= TOKEN_BASE
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Waiting,
    Ready(u64),
    Refused,
}

/// One pending registration: the bind thread holds the token, the worker
/// completes it, and every submission that names it waits on it.
#[derive(Debug)]
pub struct PendingBind {
    token: u64,
    outcome: Mutex<Outcome>,
    settled: Condvar,
}

impl PendingBind {
    /// The token the list records in place of a host id.
    pub fn token(&self) -> u64 {
        self.token
    }

    /// Settles the registration: `Some(id)` when the host registered it,
    /// `None` when it was refused. A second completion is ignored.
    pub fn complete(&self, id: Option<u64>) {
        let mut outcome = self.outcome.lock().unwrap_or_else(|e| e.into_inner());
        if *outcome != Outcome::Waiting {
            return;
        }
        *outcome = match id {
            Some(id) if id != 0 && !is_token(id) => Outcome::Ready(id),
            _ => Outcome::Refused,
        };
        drop(outcome);
        self.settled.notify_all();
        match id {
            Some(_) => add(&COMPLETED_OK),
            None => add(&COMPLETED_REFUSED),
        }
    }

    /// Waits up to `timeout` for the registration to settle (either way).
    /// `false` when it is still running after `timeout`.
    pub fn wait_settled(&self, timeout: Duration) -> bool {
        self.wait(timeout).is_some()
    }

    /// Waits up to `timeout` for the outcome. `None` means still waiting.
    fn wait(&self, timeout: Duration) -> Option<Outcome> {
        let deadline = Instant::now() + timeout;
        let mut outcome = self.outcome.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if *outcome != Outcome::Waiting {
                return Some(*outcome);
            }
            let left = deadline.checked_duration_since(Instant::now())?;
            outcome = self
                .settled
                .wait_timeout(outcome, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
}

fn table() -> &'static Mutex<HashMap<u64, Arc<PendingBind>>> {
    static TABLE: OnceLock<Mutex<HashMap<u64, Arc<PendingBind>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(TOKEN_BASE);

/// Mints a token and its pending registration.
pub fn reserve() -> Arc<PendingBind> {
    let token = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    let pending = Arc::new(PendingBind {
        token,
        outcome: Mutex::new(Outcome::Waiting),
        settled: Condvar::new(),
    });
    table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(token, Arc::clone(&pending));
    add(&RESERVED);
    pending
}

fn lookup(token: u64) -> Option<Arc<PendingBind>> {
    table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&token)
        .cloned()
}

/// What [`resolve_submission`] did to one submission's commands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Resolved {
    /// Pipeline references whose token was replaced by a host id.
    pub replaced: usize,
    /// Distinct tokens this submission had to wait for (not yet settled).
    pub waited: usize,
    /// Pipeline selections removed because their registration was refused.
    pub refused_selections: usize,
    /// Draws removed because they would have run with a refused pipeline.
    pub dropped_draws: usize,
    /// Wall time spent waiting, in microseconds.
    pub wait_us: u64,
}

/// Whether any graphics or mesh pipeline reference in `commands` is a pending token.
pub fn names_token(commands: &[CommandV3]) -> bool {
    commands
        .iter()
        .any(|command| pipeline_reference(command).is_some_and(is_token))
}

/// The graphics or mesh pipeline a command names, if it names one.
fn pipeline_reference(command: &CommandV3) -> Option<u64> {
    match command {
        CommandV3::SetGraphicsPipeline(pipeline) | CommandV3::SetMeshPipeline(pipeline) => {
            Some(pipeline.pipeline_id)
        }
        CommandV3::SetPipeline(pipeline) => Some(pipeline.pipeline_id),
        CommandV3::DispatchMesh(dispatch) => Some(dispatch.pipeline_id),
        CommandV3::ExecuteIndirectDispatchMesh(dispatch) => Some(dispatch.pipeline_id),
        _ => None,
    }
}

/// The pipeline id field of a command that names one, for replacement.
fn pipeline_reference_mut(command: &mut CommandV3) -> Option<&mut u64> {
    match command {
        CommandV3::SetGraphicsPipeline(pipeline) | CommandV3::SetMeshPipeline(pipeline) => {
            Some(&mut pipeline.pipeline_id)
        }
        CommandV3::SetPipeline(pipeline) => Some(&mut pipeline.pipeline_id),
        CommandV3::DispatchMesh(dispatch) => Some(&mut dispatch.pipeline_id),
        CommandV3::ExecuteIndirectDispatchMesh(dispatch) => Some(&mut dispatch.pipeline_id),
        _ => None,
    }
}

fn is_graphics_draw(command: &CommandV3) -> bool {
    matches!(
        command,
        CommandV3::Draw(_)
            | CommandV3::DrawIndexed(_)
            | CommandV3::DrawInstanced(_)
            | CommandV3::DrawIndexedInstanced(_)
            | CommandV3::ExecuteIndirectDraw(_)
            | CommandV3::ExecuteIndirectDrawIndexed(_)
    )
}

/// Replaces every pending token in `commands` with its host id, waiting for
/// registrations that have not settled yet.
///
/// A token whose registration was refused (or did not settle inside
/// `timeout`) is never sent: its selection is removed, and every vertex draw
/// recorded while it was the current graphics pipeline is removed with it and
/// counted, which is exactly what the synchronous path does for a refused bind
/// (the draw after a refused `SetPipelineState` is skipped, never run with the
/// previous pipeline). A mesh selection ends the graphics selection, as it
/// does on the host.
pub fn resolve_submission(commands: &mut Vec<CommandV3>, timeout: Duration) -> Resolved {
    let mut resolved = Resolved::default();
    if !names_token(commands) {
        return resolved;
    }
    // Settle every token first: the registrations already run side by side,
    // so waiting for them one after another costs the slowest, not the sum.
    let started = Instant::now();
    let mut settled: HashMap<u64, Option<u64>> = HashMap::new();
    for command in commands.iter() {
        let Some(id) = pipeline_reference(command) else {
            continue;
        };
        if !is_token(id) || settled.contains_key(&id) {
            continue;
        }
        let outcome = match lookup(id) {
            Some(pending) => {
                let already = pending.wait(Duration::ZERO);
                if already.is_none() {
                    resolved.waited += 1;
                }
                already.or_else(|| pending.wait(timeout))
            }
            None => Some(Outcome::Refused),
        };
        let host = match outcome {
            Some(Outcome::Ready(host)) => Some(host),
            Some(Outcome::Refused) => None,
            Some(Outcome::Waiting) | None => {
                add(&TIMEOUTS);
                None
            }
        };
        settled.insert(id, host);
    }
    resolved.wait_us = started.elapsed().as_micros().try_into().unwrap_or(u64::MAX);

    // A refused graphics selection drops the vertex draws recorded under it;
    // a refused mesh selection drops the mesh dispatches recorded under it.
    // Each family's own next selection ends its refusal.
    let mut refused_graphics = false;
    let mut refused_mesh = false;
    let mut kept = Vec::with_capacity(commands.len());
    for mut command in commands.drain(..) {
        let is_mesh_selection = matches!(command, CommandV3::SetMeshPipeline(_));
        let is_mesh_dispatch = matches!(
            command,
            CommandV3::DispatchMesh(_) | CommandV3::ExecuteIndirectDispatchMesh(_)
        );
        if let Some(id) = pipeline_reference_mut(&mut command) {
            let refused = if is_token(*id) {
                match settled.get(id).copied().flatten() {
                    Some(host) => {
                        *id = host;
                        resolved.replaced += 1;
                        false
                    }
                    None => true,
                }
            } else {
                false
            };
            if is_mesh_dispatch {
                // Each mesh dispatch names its own pipeline. It is
                // itself the work that would run with a refused one.
                if refused || refused_mesh {
                    resolved.dropped_draws += 1;
                    continue;
                }
            } else if is_mesh_selection {
                // The host clears the graphics selection on a mesh selection
                // (and the producer reselects on every family switch), so a
                // selection of either family ends the other's refusal.
                refused_mesh = refused;
                refused_graphics = false;
            } else {
                refused_graphics = refused;
                refused_mesh = false;
            }
            if refused && !is_mesh_dispatch {
                resolved.refused_selections += 1;
                continue;
            }
            kept.push(command);
            continue;
        }
        if refused_graphics && is_graphics_draw(&command) {
            resolved.dropped_draws += 1;
            continue;
        }
        kept.push(command);
    }
    *commands = kept;

    add_n(&REPLACED, resolved.replaced as u64);
    add_n(&WAITED, resolved.waited as u64);
    add_n(&REFUSED_SELECTIONS, resolved.refused_selections as u64);
    add_n(&DROPPED_DRAWS, resolved.dropped_draws as u64);
    add_n(&WAIT_US, resolved.wait_us);
    WAIT_MAX_US.fetch_max(resolved.wait_us, Ordering::Relaxed);
    resolved
}

static RESERVED: AtomicU64 = AtomicU64::new(0);
static COMPLETED_OK: AtomicU64 = AtomicU64::new(0);
static COMPLETED_REFUSED: AtomicU64 = AtomicU64::new(0);
static REPLACED: AtomicU64 = AtomicU64::new(0);
static WAITED: AtomicU64 = AtomicU64::new(0);
static REFUSED_SELECTIONS: AtomicU64 = AtomicU64::new(0);
static DROPPED_DRAWS: AtomicU64 = AtomicU64::new(0);
static WAIT_US: AtomicU64 = AtomicU64::new(0);
static WAIT_MAX_US: AtomicU64 = AtomicU64::new(0);
static TIMEOUTS: AtomicU64 = AtomicU64::new(0);

fn add(counter: &AtomicU64) {
    counter.fetch_add(1, Ordering::Relaxed);
}

fn add_n(counter: &AtomicU64, n: u64) {
    if n != 0 {
        counter.fetch_add(n, Ordering::Relaxed);
    }
}

/// The session totals as `key=value` fields for the frame telemetry line.
pub fn fields() -> String {
    format!(
        "async_bind_reserved={} async_bind_ok={} async_bind_refused={} async_bind_replaced={} \
         async_bind_waited={} async_bind_wait_ms={} async_bind_wait_max_ms={} \
         async_bind_refused_selections={} async_bind_dropped_draws={} async_bind_timeouts={}",
        RESERVED.load(Ordering::Relaxed),
        COMPLETED_OK.load(Ordering::Relaxed),
        COMPLETED_REFUSED.load(Ordering::Relaxed),
        REPLACED.load(Ordering::Relaxed),
        WAITED.load(Ordering::Relaxed),
        WAIT_US.load(Ordering::Relaxed) / 1_000,
        WAIT_MAX_US.load(Ordering::Relaxed) / 1_000,
        REFUSED_SELECTIONS.load(Ordering::Relaxed),
        DROPPED_DRAWS.load(Ordering::Relaxed),
        TIMEOUTS.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_metal::wire_v3::{DrawInstanced, PipelineRef};

    fn select(id: u64) -> CommandV3 {
        CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id: id })
    }

    fn draw() -> CommandV3 {
        CommandV3::DrawInstanced(DrawInstanced {
            vertex_count_per_instance: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        })
    }

    #[test]
    fn host_ids_never_reach_the_token_range() {
        assert!(!is_token(100));
        assert!(!is_token(u64::from(u32::MAX)));
        let pending = reserve();
        assert!(is_token(pending.token()));
    }

    #[test]
    fn a_settled_token_becomes_its_host_id_and_keeps_its_draws() {
        let pending = reserve();
        pending.complete(Some(4242));
        let mut commands = vec![select(pending.token()), draw(), draw()];
        let resolved = resolve_submission(&mut commands, Duration::from_secs(1));
        assert_eq!(resolved.replaced, 1);
        assert_eq!(resolved.dropped_draws, 0);
        assert_eq!(commands.len(), 3);
        assert_eq!(commands[0], select(4242));
    }

    #[test]
    fn a_pending_token_is_waited_for_not_skipped() {
        let pending = reserve();
        let worker = Arc::clone(&pending);
        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            worker.complete(Some(777));
        });
        let mut commands = vec![select(pending.token()), draw()];
        let resolved = resolve_submission(&mut commands, Duration::from_secs(5));
        handle.join().unwrap();
        assert_eq!(resolved.waited, 1);
        assert!(resolved.wait_us >= 40_000, "{resolved:?}");
        assert_eq!(commands, vec![select(777), draw()]);
    }

    #[test]
    fn a_refused_token_drops_exactly_its_draws() {
        let good = reserve();
        good.complete(Some(9));
        let bad = reserve();
        bad.complete(None);
        let mut commands = vec![
            select(good.token()),
            draw(),
            select(bad.token()),
            draw(),
            draw(),
            CommandV3::EndRenderPass,
            draw(),
            select(5),
            draw(),
        ];
        let resolved = resolve_submission(&mut commands, Duration::from_secs(1));
        assert_eq!(resolved.refused_selections, 1);
        assert_eq!(resolved.dropped_draws, 3);
        assert_eq!(
            commands,
            vec![select(9), draw(), CommandV3::EndRenderPass, select(5), draw()]
        );
    }

    #[test]
    fn a_mesh_selection_ends_a_refused_graphics_selection() {
        let bad = reserve();
        bad.complete(None);
        let mesh = CommandV3::SetMeshPipeline(PipelineRef { pipeline_id: 12 });
        let mut commands = vec![select(bad.token()), draw(), mesh.clone(), draw()];
        let resolved = resolve_submission(&mut commands, Duration::from_secs(1));
        assert_eq!(resolved.dropped_draws, 1);
        assert_eq!(commands, vec![mesh, draw()]);
    }

    fn dispatch_mesh(pipeline_id: u64) -> CommandV3 {
        CommandV3::DispatchMesh(victory_metal::wire::DispatchMesh {
            pipeline_id,
            group_counts: [1, 1, 1],
            bindings: Vec::new(),
        })
    }

    #[test]
    fn a_mesh_token_is_resolved_in_its_selection_and_both_dispatches() {
        use victory_metal::wire_v3::{ExecuteIndirectDispatchMesh, IndirectArguments};
        let mesh = reserve();
        mesh.complete(Some(321));
        let arguments = IndirectArguments {
            allocation_id: 1,
            generation: 1,
            offset: 0,
            max_count: 1,
            count: None,
        };
        let mut commands = vec![
            CommandV3::SetMeshPipeline(PipelineRef { pipeline_id: mesh.token() }),
            dispatch_mesh(mesh.token()),
            CommandV3::ExecuteIndirectDispatchMesh(ExecuteIndirectDispatchMesh {
                pipeline_id: mesh.token(),
                arguments,
            }),
        ];
        let resolved = resolve_submission(&mut commands, Duration::from_secs(1));
        assert_eq!(resolved.replaced, 3);
        assert_eq!(
            commands,
            vec![
                CommandV3::SetMeshPipeline(PipelineRef { pipeline_id: 321 }),
                dispatch_mesh(321),
                CommandV3::ExecuteIndirectDispatchMesh(ExecuteIndirectDispatchMesh {
                    pipeline_id: 321,
                    arguments,
                }),
            ]
        );
    }

    #[test]
    fn a_refused_mesh_token_drops_its_dispatches_but_not_vertex_draws() {
        use victory_metal::wire_v3::{ExecuteIndirectDispatchMesh, IndirectArguments};
        let bad = reserve();
        bad.complete(None);
        let arguments = IndirectArguments {
            allocation_id: 1,
            generation: 1,
            offset: 0,
            max_count: 1,
            count: None,
        };
        let mut commands = vec![
            select(5),
            draw(),
            CommandV3::SetMeshPipeline(PipelineRef { pipeline_id: bad.token() }),
            dispatch_mesh(bad.token()),
            CommandV3::ExecuteIndirectDispatchMesh(ExecuteIndirectDispatchMesh {
                pipeline_id: bad.token(),
                arguments,
            }),
            select(5),
            draw(),
        ];
        let resolved = resolve_submission(&mut commands, Duration::from_secs(1));
        assert_eq!(resolved.refused_selections, 1);
        assert_eq!(resolved.dropped_draws, 2);
        assert_eq!(commands, vec![select(5), draw(), select(5), draw()]);
    }

    #[test]
    fn an_unsettled_token_times_out_as_refused() {
        let stuck = reserve();
        let mut commands = vec![select(stuck.token()), draw()];
        let resolved = resolve_submission(&mut commands, Duration::from_millis(20));
        assert_eq!(resolved.refused_selections, 1);
        assert_eq!(resolved.dropped_draws, 1);
        assert!(commands.is_empty());
    }

    #[test]
    fn a_submission_without_tokens_is_untouched() {
        let mut commands = vec![select(7), draw()];
        let before = commands.clone();
        assert_eq!(
            resolve_submission(&mut commands, Duration::from_secs(1)),
            Resolved::default()
        );
        assert_eq!(commands, before);
    }
}
