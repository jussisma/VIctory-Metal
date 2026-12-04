#!/bin/sh
# C6 / ADR-026b: one-command diagnostic launcher for a Win64 Wine guest on the
# native ARM64 Metal host.
#
# It starts `victory_metal_host`, waits for the machine-readable ready line,
# runs an arbitrary Wine Win64 executable with the full `VICTORY_*` environment,
# captures a structured `key=value` summary, and shuts the daemon down on
# exit/interrupt. When the guest is the existing `live_d3d12_gate` binary it
# also prepares the DXIL pool metallibs and reflection-derived `VAB1` ABIs the
# gate needs (the same stages `live-d3d12-gate.sh` runs), so the gate can be
# driven through this single entry point.
#
# Usage:
#   run-title-metal.sh [--window|--headless] [--frames N] [--out DIR]
#                      [--keep-session] [--print-env] -- <exe> [guest args...]
#
#   --window        pass `--window` to the host so the native window presents
#   --headless      force headless (default); refuses together with --window
#   --frames N      diagnostic frame count, exported as VICTORY_FRAME_MEASURED
#   --out DIR       directory for guest.log, host.log, telemetry.json, summary.txt
#                   (default: this run's own mktemp directory). A caller-supplied
#                   directory is never removed; the default one is removed on
#                   exit unless --keep-session is given.
#   --keep-session  keep the isolated session directory (share dir, wineprefix)
#                   and the default --out directory. `--keep` and
#                   VICTORY_KEEP_LOGS=1 / VICTORY_KEEP_SESSION=1 are the same
#                   opt-in (historical aliases). Removal is the default on every
#                   exit path, including setup failure, guest failure, the
#                   internal timeout and INT/TERM/HUP.
#   --print-env     print the resolved endpoint, share dir and fence page as
#                   `LAUNCH_ENV key=value` lines before the guest starts. The
#                   session secret is never printed. ADR-031's wrapper reads them
#                   for its own summary; other callers do not need the flag.
#
# Environment overrides are honoured where they are meaningful (WINE, DXC_DIR,
# TOOLCHAIN_ROOT, VICTORY_METAL_IRCONVERTER, VICTORY_FRAME_WARMUP,
# VICTORY_FRAME_MEASURED, and the gate asset paths). VICTORY_BACKEND selects the
# guest backend: `metal` (default, the native path) or `d3d12` (the D3D12 host
# reference path, which is what `abi-diff.py` diffs against). Any other value is
# a usage error before anything is created. The rest of the connection variables
# (port, secret, share dir, fence page) are owned by this launcher.
#
# ADR-038 keeps the converter worker and its dylib host-only: the launcher
# resolves them (VICTORY_METAL_IRCONVERTER, then D3DMETAL_RES, then the D3DMetal
# install), builds the x86_64 worker if needed, and exports both for
# `victory_metal_host` immediately before the daemon starts, so its pool always
# has an explicit `--converter`. It then unsets both before the Wine guest
# starts. The guest must not build a pool around a macOS binary; it reaches the
# VP3 host-translation path instead (see
# `crates/victory-gpu/src/native_metal/pso.rs`).
#
# With VICTORY_BACKEND=d3d12 the native daemon is not started (it can only serve
# a metal guest) and the D3DMetal DLL override is exported so the guest reaches
# Apple's translation layer. The summary reports the native-only host fields as
# `n/a`; the run's verdict then comes from the guest, not from host telemetry.
#
# Exit codes:
#   0  guest exited 0, no D3DMetal fallback/module and, in gate mode, a clean
#      guest report; also a clean windowed boot that reached the measured frame
#      count and was stopped at the launcher timeout (`boot_class=presenting-timeout`)
#   2  usage error
#   3  setup failure (missing Wine, host build, daemon not ready, ...)
#  10  the guest exited non-zero
#  11  a D3DMetal fallback / module / image was observed
#  12  the gate guest report is incomplete or reports a failing stage (PARTIAL)
#  13  a child started by this run survived cleanup (orphan); the
#      `PROCESS_ORPHAN_SURVIVED` line names it. See `process-hygiene.sh`.
#  14  the host daemon exited non-zero on its own
#  15  the diagnostic summary could not be produced (e.g. host telemetry lost;
#      never raised in d3d12 reference mode, which has no host telemetry)
# 130  interrupted by SIGINT; 143 by SIGTERM; 129 by SIGHUP
#
# Boot status: every summary carries `boot_class=` besides `status=`, so a
# windowed boot that presented its frames and was stopped by the launcher is no
# longer indistinguishable from a stall, a crash or a D3DMetal fallback:
#   presenting-timeout  windowed, presenting frames >= frames_expected, 0 crashes,
#                       0 D3DMetal fallback/module, 0 survivors -> PASS, exit 0
#   presenting-exit     windowed, the guest presented its frames and exited 0
#   stalled             the guest timed out or stopped with too few frames -> 10
#   crash               the guest exited non-zero on its own -> 10
#   d3dmetal            fallback/module/image observed -> 11
#   telemetry-missing   the host telemetry could not prove 0 fallbacks -> 15
#   host-exit           the host exited non-zero on its own -> 14
#   orphan              a child this run started survived -> 13
#   headless/reference  a clean non-windowed title boot
#   gate               gate mode keeps its strict report/measurement verdict
# `frames=` stays the guest CSV count (a title boot has no CSV); the presenting
# evidence is `presenting_frames=`, taken from the host window counters when the
# guest writes no CSV. `guest_timed_out=` and `survivors_before_cleanup=` make
# the PASS conditions auditable. A `gate`-mode run keeps its old semantics.
#
# The session directory is removed on every exit path unless --keep-session (or
# one of its aliases) is given; children are still reaped and the orphan
# assertion still runs when the session is kept.
#
# ADR-068 session hygiene: a boot copies several GB into
# $TMPDIR/victory-title.XXXXXXXX, so a session that outlives its launcher is
# expensive (67 stale directories held 111 GB on 2026-11-28). Two guards run
# before a new session is created:
#
#   * `session_sweep` removes `$TMPDIR/victory-title.*` and
#     `victory-title-out.*` directories whose `owner.pid` marker names a process
#     that is gone (or a PID that was recycled by an unrelated process), and
#     markerless directories older than VICTORY_SESSION_MAX_AGE seconds
#     (default 7200 = 2 h; 0 disables the age rule). A directory whose owner is
#     provably alive is never removed, whatever its age. It always prints one
#     bounded `session_sweep removed=N kept=M` line.
#   * `session_preflight` refuses to boot when fewer than VICTORY_MIN_FREE_GB
#     GB (default 60; 0 disables) are free on the session volume, instead of
#     filling the disk and failing halfway through a boot.
#
# The only cleanup hole left is SIGKILL: no trap can run after it, which is
# exactly why the next launch (or victory-metal.sh's own exit sweep) sweeps.
#
# One GPU task at a time: the script takes /tmp/victory-gpu.lock. A hermetic
# test may point VICTORY_GPU_LOCK at a private directory (the same ownership
# protocol and owner record apply); a live run keeps the default so concurrent
# GPU gates serialise.
set -eu

SELF_DIR="$(cd "$(dirname "$0")" && pwd)"
. "$SELF_DIR/process-hygiene.sh"

# --- This run's identity ---------------------------------------------------
# Recorded before any child exists, so the last-resort reap below can prove a
# process started with (or after) this launcher and nothing older.
LAUNCHER_START_EPOCH="$(date +%s)"

# Seconds PID has been running, or nothing when it cannot be derived.
# `ps -o etime=` is the portable source on macOS ([[dd-]hh:]mm:ss).
_session_start_epoch() {
    _sse_etime="$(ps -o etime= -p "${1:-0}" 2>/dev/null | tr -d ' ')"
    [ -n "$_sse_etime" ] || return 1
    _sse_days=0
    _sse_h=0
    _sse_m=0
    _sse_s=0
    case "$_sse_etime" in
        *-*)
            _sse_days="${_sse_etime%%-*}"
            _sse_etime="${_sse_etime#*-}"
            ;;
    esac
    case "$_sse_etime" in
        *:*:*)
            _sse_h="${_sse_etime%%:*}"
            _sse_rest="${_sse_etime#*:}"
            _sse_m="${_sse_rest%%:*}"
            _sse_s="${_sse_rest#*:}"
            ;;
        *:*)
            _sse_m="${_sse_etime%%:*}"
            _sse_s="${_sse_etime#*:}"
            ;;
        *)
            return 1
            ;;
    esac
    for _sse_n in "$_sse_days" "$_sse_h" "$_sse_m" "$_sse_s"; do
        case "$_sse_n" in
            ''|*[!0-9]*) return 1 ;;
        esac
    done
    printf '%s\n' $(( _sse_days * 86400 + _sse_h * 3600 + _sse_m * 60 + _sse_s ))
}

# --- Ownership-proven marker reap -----------------------------------------
# process-hygiene.sh is shared (and read-only here): its last-resort reap sends
# TERM/KILL to *every* `pgrep -f <WORK>` match except this shell. That can
# include an ancestor shell, a sibling agent's monitor, `opencode`, or any
# process whose argv merely mentions the session directory. This local override
# keeps the intent and adds the ownership proof the shared helper lacks:
#   * the candidate must name this run's literal temp directory in its argv;
#   * it must descend from this shell, or be reparented to pid 1 and have
#     started at or after this launcher (a daemonised Wine/converter child);
#   * this shell, its ancestors, pid 1 and any argv naming `opencode` are never
#     signalled. Direct children are reaped by `victory_hygiene_reap` by PID.
# The TERM -> bounded grace -> KILL -> bounded wait -> survivor accounting is
# identical to the shared helper, so `victory_hygiene_finalize` still exits 13.
_vhr_is_descendant() {
    _vhr_d_pid="${1:-}"
    case "$_vhr_d_pid" in ''|0|*[!0-9]*) return 1 ;; esac
    _vhr_d_cur="$_vhr_d_pid"
    _vhr_d_guard=0
    while [ "$_vhr_d_guard" -lt 64 ] && [ "$_vhr_d_cur" -gt 1 ]; do
        _vhr_d_cur="$(ps -o ppid= -p "$_vhr_d_cur" 2>/dev/null | tr -d ' ')"
        case "$_vhr_d_cur" in ''|*[!0-9]*) return 1 ;; esac
        if [ "$_vhr_d_cur" = "$$" ]; then
            return 0
        fi
        _vhr_d_guard=$((_vhr_d_guard + 1))
    done
    return 1
}

# True when PID started at or after this launcher (five seconds of slack for
# `ps` second rounding). Used only with the reparented-to-pid-1 proof.
_vhr_started_with_run() {
    _vhr_s_elapsed="$(_session_start_epoch "${1:-0}" 2>/dev/null || true)"
    case "$_vhr_s_elapsed" in ''|*[!0-9]*) return 1 ;; esac
    _vhr_s_started=$(( $(date +%s) - _vhr_s_elapsed ))
    [ "$_vhr_s_started" -ge $(( LAUNCHER_START_EPOCH - 5 )) ]
}

# True only when PID provably belongs to this run.
_vhr_owned_by_run() {
    _vhr_o_pid="${1:-}"
    case "$_vhr_o_pid" in ''|0|*[!0-9]*) return 1 ;; esac
    if [ "$_vhr_o_pid" = "$$" ]; then
        return 1
    fi
    if _vh_lock_pid_is_ancestor "$_vhr_o_pid"; then
        return 1
    fi
    if _vhr_is_descendant "$_vhr_o_pid"; then
        return 0
    fi
    _vhr_o_ppid="$(ps -o ppid= -p "$_vhr_o_pid" 2>/dev/null | tr -d ' ')"
    if [ "$_vhr_o_ppid" != 1 ]; then
        return 1
    fi
    _vhr_started_with_run "$_vhr_o_pid"
}

# Print `own PID` or `skip PID` for every process whose argv names MARKER.
# `-ww` keeps long command lines intact so a marker late in argv is visible.
_vhr_marker_scan() {
    _vhr_m_marker="${1:-}"
    [ -n "$_vhr_m_marker" ] || return 0
    ps -ax -ww -o pid=,command= 2>/dev/null | while read -r _vhr_m_pid _vhr_m_cmd; do
        case "$_vhr_m_cmd" in
            *"$_vhr_m_marker"*) ;;
            *) continue ;;
        esac
        case "$_vhr_m_cmd" in
            *opencode*|*OpenCode*)
                printf 'skip %s\n' "$_vhr_m_pid"
                continue
                ;;
        esac
        if _vhr_owned_by_run "$_vhr_m_pid"; then
            printf 'own %s\n' "$_vhr_m_pid"
        else
            printf 'skip %s\n' "$_vhr_m_pid"
        fi
    done
}

# Print the owned PIDs whose argv names MARKER, one per line. No signal is sent.
_vhr_owned_marker_pids() {
    _vhr_p_marker="${1:-}"
    [ -n "$_vhr_p_marker" ] || return 0
    _vhr_p_scan="$(_vhr_marker_scan "$_vhr_p_marker")"
    _vhr_p_out=""
    _vhr_p_prev=""
    for _vhr_p_tok in $_vhr_p_scan; do
        if [ "$_vhr_p_prev" = "own" ]; then
            _vhr_p_out="$_vhr_p_out $_vhr_p_tok"
        fi
        _vhr_p_prev="$_vhr_p_tok"
    done
    printf '%s\n' "$_vhr_p_out"
}

victory_hygiene_reap_marker() {
    _vhr_marker="${1:-}"
    if [ -z "$_vhr_marker" ]; then
        return 0
    fi
    if ! command -v ps >/dev/null 2>&1; then
        return 0
    fi
    _vhr_scan="$(_vhr_marker_scan "$_vhr_marker")"
    _vhr_owned=""
    _vhr_skipped=0
    _vhr_prev=""
    for _vhr_tok in $_vhr_scan; do
        if [ "$_vhr_prev" = "own" ]; then
            _vhr_owned="$_vhr_owned $_vhr_tok"
        elif [ "$_vhr_prev" = "skip" ]; then
            _vhr_skipped=$((_vhr_skipped + 1))
        fi
        _vhr_prev="$_vhr_tok"
    done
    if [ "$_vhr_skipped" -gt 0 ]; then
        echo "process-hygiene: marker reap left $_vhr_skipped unowned marker match(es) alone" >&2
    fi
    if [ -z "$_vhr_owned" ]; then
        return 0
    fi
    echo "process-hygiene: reaping marker-owned pids:$_vhr_owned" >&2
    for _vhr_pid in $_vhr_owned; do
        kill -TERM "$_vhr_pid" 2>/dev/null || true
    done
    _vhr_ticks=0
    _vhr_limit=$(( ${VICTORY_HYGIENE_GRACE:-5} * 10 ))
    while [ "$_vhr_ticks" -lt "$_vhr_limit" ]; do
        _vhr_any=0
        for _vhr_pid in $_vhr_owned; do
            if victory_hygiene_alive "$_vhr_pid"; then
                _vhr_any=1
                break
            fi
        done
        if [ "$_vhr_any" -eq 0 ]; then
            break
        fi
        sleep 0.1
        _vhr_ticks=$((_vhr_ticks + 1))
    done
    for _vhr_pid in $_vhr_owned; do
        if victory_hygiene_alive "$_vhr_pid"; then
            VICTORY_HYGIENE_ESCALATED=1
            kill -KILL "$_vhr_pid" 2>/dev/null || true
        fi
    done
    _vhr_ticks=0
    while [ "$_vhr_ticks" -lt 20 ]; do
        _vhr_any=0
        for _vhr_pid in $_vhr_owned; do
            if victory_hygiene_alive "$_vhr_pid"; then
                _vhr_any=1
                break
            fi
        done
        if [ "$_vhr_any" -eq 0 ]; then
            break
        fi
        sleep 0.1
        _vhr_ticks=$((_vhr_ticks + 1))
    done
    for _vhr_pid in $_vhr_owned; do
        if victory_hygiene_alive "$_vhr_pid"; then
            VICTORY_HYGIENE_SURVIVORS="$VICTORY_HYGIENE_SURVIVORS $_vhr_pid"
        fi
    done
}

# --- Helper-only test hook -------------------------------------------------
# The hook itself lives just before `trap cleanup EXIT`, after every helper is
# defined; sourcing therefore runs the ordinary argument parsing first.

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
START_DIR="$(pwd)"
# Homebrew's rustup is keg-only; put it first like the other macOS harnesses.
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"

usage() {
    cat <<'USAGE'
usage: run-title-metal.sh [--window|--headless] [--frames N] [--out DIR] [--keep-session] [--print-env] -- <exe> [guest args...]

  --window        open the native window and present the guest's surface
  --headless      force headless presentation (default); conflicts with --window
  --frames N      diagnostic frame count (exported as VICTORY_FRAME_MEASURED)
  --out DIR       keep guest.log, host.log, telemetry.json and summary.txt here
  --keep-session  keep the session directory and the default --out directory
                  (--keep, VICTORY_KEEP_LOGS=1 and VICTORY_KEEP_SESSION=1 alias it)
  --print-env     print LAUNCH_ENV backend/endpoint/share_dir/fence_page lines
  -h, --help

VICTORY_BACKEND selects the guest backend: metal (default) or d3d12 (the D3D12
host reference path). Any other value is a usage error.
USAGE
}

WINDOW=0
WINDOW_SET=0
HEADLESS_SET=0
FRAMES=""
OUT=""
KEEP=0
PRINT_ENV=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --window)
            WINDOW=1
            WINDOW_SET=1
            shift
            ;;
        --headless)
            WINDOW=0
            HEADLESS_SET=1
            shift
            ;;
        --frames)
            [ "$#" -ge 2 ] || { echo "run-title-metal.sh: --frames requires a value" >&2; exit 2; }
            FRAMES="$2"
            shift 2
            ;;
        --out)
            [ "$#" -ge 2 ] || { echo "run-title-metal.sh: --out requires a value" >&2; exit 2; }
            OUT="$2"
            shift 2
            ;;
        --keep-session|--keep)
            KEEP=1
            shift
            ;;
        --print-env)
            PRINT_ENV=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            break
            ;;
        -*)
            echo "run-title-metal.sh: unknown option $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            echo "run-title-metal.sh: expected -- before the guest executable" >&2
            exit 2
            ;;
    esac
done

if [ "$WINDOW_SET" = 1 ] && [ "$HEADLESS_SET" = 1 ]; then
    echo "run-title-metal.sh: --window conflicts with --headless" >&2
    exit 2
fi
if [ "$#" -lt 1 ]; then
    echo "run-title-metal.sh: missing -- <exe> [guest args...]" >&2
    usage >&2
    exit 2
fi
case "$FRAMES" in
    "") ;;
    *[!0-9]*) echo "run-title-metal.sh: --frames must be a positive integer" >&2; exit 2 ;;
    0) echo "run-title-metal.sh: --frames must be a positive integer" >&2; exit 2 ;;
esac

# The guest backend is resolved before anything is created, so a typo is a
# usage error with no temp directory to clean up. An inherited value wins: the
# ADR-031 wrapper selects d3d12 for the reference run through the environment.
BACKEND="${VICTORY_BACKEND:-metal}"
case "$BACKEND" in
    metal|d3d12) ;;
    *)
        echo "run-title-metal.sh: unsupported VICTORY_BACKEND=$BACKEND (expected metal or d3d12)" >&2
        usage >&2
        exit 2
        ;;
esac
export VICTORY_BACKEND="$BACKEND"

GUEST_EXE="$1"
shift
# The remaining positional parameters are the guest arguments and stay intact
# for `launch_guest`; functions get their own positional-parameter copy.
case "$GUEST_EXE" in
    */*)
        [ -f "$GUEST_EXE" ] || { echo "run-title-metal.sh: guest executable not found: $GUEST_EXE" >&2; exit 2; }
        GUEST_EXE="$(cd "$(dirname "$GUEST_EXE")" && pwd)/$(basename "$GUEST_EXE")"
        ;;
esac

cd "$ROOT"

# --- Session state ---------------------------------------------------------
# Everything cleanup needs exists before the first directory is created, so the
# EXIT trap can be installed before this run owns any path on disk.
HOST_PID=""
GUEST_PID=""
HOST_RC=0
GUEST_RC=0
GUEST_TIMED_OUT=0
HOST_TERMINATED=0
HOST_READY_LINE=""
WINDOW_SIZE=""
PORT=""
MODE="title"
GATE_MODE=0
POOL_STATUS="skipped"
POOL_SUMMARY=""
ABI_STATUS="skipped"
ABI_SUMMARY=""
HOST_STARTED=0
LOCK="${VICTORY_GPU_LOCK:-/tmp/victory-gpu.lock}"
WORK=""
OUT_OWNED=0

fail_setup() {
    echo "run-title-metal.sh: FAIL: $1" >&2
    exit 3
}

# Remove exactly the session directory this run created. WORK is the literal
# `mktemp` result, so it is the ownership proof; there is no wildcard sweep of
# $TMPDIR here. `is_session_dir_path` rejects empty, `/`, `.` and `..` before the
# `rm -rf`, so a mutated variable can never widen a deletion.
is_session_dir_path() {
    case "${1:-}" in
        ''|/|.|..) return 1 ;;
    esac
    case "${1:-}" in
        */victory-title.????????|*/victory-title-out.????????) return 0 ;;
    esac
    return 1
}

# Size of a session directory in MiB, printed as a number or `unknown`. Used by
# the keep messages so a preserved session is never silent about its cost.
session_size_mb() {
    _ssm_kb="$(du -sk "${1:-}" 2>/dev/null | awk 'NR==1 {print $1}')"
    case "$_ssm_kb" in
        ''|*[!0-9]*) printf 'unknown\n'; return 0 ;;
    esac
    printf '%s\n' $(( _ssm_kb / 1024 ))
}

remove_session_work() {
    [ -n "${WORK:-}" ] || return 0
    [ -e "$WORK" ] || return 0
    if ! is_session_dir_path "$WORK"; then
        echo "run-title-metal.sh: WARN: refusing to remove unexpected session path $WORK" >&2
        return 1
    fi
    if victory_hygiene_keep_logs; then
        echo "run-title-metal.sh: kept session files in $WORK"
        echo "run-title-metal.sh: WARNING: --keep-session (or an alias) disabled cleanup; $WORK is $(session_size_mb "$WORK") MiB. Remove it with: rm -rf -- \"$WORK\""
        return 0
    fi
    victory_hygiene_remove_work || true
    if [ -e "$WORK" ]; then
        # One ownership-proven retry: the helper only reports a survivor.
        rm -rf -- "$WORK" 2>/dev/null || true
    fi
    if [ -e "$WORK" ]; then
        echo "run-title-metal.sh: WARN: session directory survived removal: $WORK" >&2
        return 1
    fi
    echo "run-title-metal.sh: removed the session directory (use --keep-session to keep it)"
    return 0
}

# A diagnostics directory this run created itself (no --out) is removed with
# the same rule. A caller-supplied --out is never touched.
remove_owned_out() {
    [ "${OUT_OWNED:-0}" = 1 ] || return 0
    [ -n "${OUT:-}" ] || return 0
    [ -e "$OUT" ] || return 0
    if ! is_session_dir_path "$OUT"; then
        echo "run-title-metal.sh: WARN: refusing to remove unexpected diagnostics path $OUT" >&2
        return 1
    fi
    if victory_hygiene_keep_logs; then
        echo "run-title-metal.sh: kept diagnostics in $OUT"
        echo "run-title-metal.sh: WARNING: --keep-session (or an alias) disabled cleanup; $OUT is $(session_size_mb "$OUT") MiB. Remove it with: rm -rf -- \"$OUT\""
        return 0
    fi
    rm -rf -- "$OUT" 2>/dev/null || true
    if [ -e "$OUT" ]; then
        echo "run-title-metal.sh: WARN: diagnostics directory survived removal: $OUT" >&2
        return 1
    fi
    return 0
}

# --- ADR-068: stale-session sweep and free-space preflight -----------------
# The sweep inspects only direct children of $TMPDIR, and only paths that pass
# `is_session_dir_path`. Ownership is proven by the `owner.pid` marker this
# launcher writes at creation (`<pid> <epoch>`): a live PID with a start time
# that is not after the marker belongs to another live launcher and is kept.
SESSION_ROOT="${TMPDIR:-/tmp}"
while [ -n "$SESSION_ROOT" ] && [ "${SESSION_ROOT%/}" != "$SESSION_ROOT" ]; do
    SESSION_ROOT="${SESSION_ROOT%/}"
done
[ -n "$SESSION_ROOT" ] || SESSION_ROOT=/tmp
SESSION_MAX_AGE="${VICTORY_SESSION_MAX_AGE:-7200}"
case "$SESSION_MAX_AGE" in
    ''|*[!0-9]*) SESSION_MAX_AGE=7200 ;;
esac
SESSION_MIN_FREE_GB="${VICTORY_MIN_FREE_GB:-60}"
case "$SESSION_MIN_FREE_GB" in
    ''|*[!0-9]*) SESSION_MIN_FREE_GB=60 ;;
esac

# `_session_start_epoch` (elapsed seconds for a PID) is defined with this run's
# identity at the top of the file.

# Print `alive`, `dead` or `none` for the session directory in $1.
#   alive - the marker names a running process that started before the marker
#           was written, so another live launcher owns this directory
#   dead  - the marker names a PID that is gone, or that belongs to a process
#           that started after the marker (the number was recycled)
#   none  - no marker, or one that cannot be parsed; only its age can decide
_session_owner_state() {
    _sos_marker="${1:-}/owner.pid"
    if [ ! -f "$_sos_marker" ]; then
        printf 'none\n'
        return 0
    fi
    _sos_pid=""
    _sos_start=""
    _sos_rest=""
    read -r _sos_pid _sos_start _sos_rest <"$_sos_marker" 2>/dev/null || true
    case "$_sos_pid" in
        ''|0|*[!0-9]*) printf 'none\n'; return 0 ;;
    esac
    if ! kill -0 "$_sos_pid" 2>/dev/null; then
        # kill(2) also fails with EPERM for a live process owned by another
        # user, so confirm absence with ps before calling the owner dead.
        if ps -p "$_sos_pid" >/dev/null 2>&1; then
            printf 'alive\n'
            return 0
        fi
        printf 'dead\n'
        return 0
    fi
    case "$_sos_start" in
        ''|*[!0-9]*) printf 'alive\n'; return 0 ;;
    esac
    _sos_live="$(_session_start_epoch "$_sos_pid" || true)"
    case "$_sos_live" in
        ''|*[!0-9]*) printf 'alive\n'; return 0 ;;
    esac
    # Five seconds of slack covers `ps` second rounding. The direction matters:
    # only a process that started after the marker can be a recycled PID, so a
    # live owner is never mistaken for a stale one.
    if [ "$_sos_live" -gt $(( _sos_start + 5 )) ]; then
        printf 'dead\n'
        return 0
    fi
    printf 'alive\n'
}

# Write this run's ownership marker into a session directory it created.
session_marker_write() {
    [ -n "${1:-}" ] || return 0
    [ -d "${1:-}" ] || return 0
    printf '%s %s\n' "$$" "$(date +%s)" >"$1/owner.pid" 2>/dev/null || true
}

# Remove stale `victory-title.*` / `victory-title-out.*` sessions under
# $SESSION_ROOT, then print exactly one `session_sweep removed=N kept=M` line.
session_sweep() {
    _sss_removed=0
    _sss_kept=0
    _sss_minutes=$(( (SESSION_MAX_AGE + 59) / 60 ))
    [ "$_sss_minutes" -ge 1 ] || _sss_minutes=1
    if [ -d "$SESSION_ROOT" ]; then
        for _sss_dir in "$SESSION_ROOT"/victory-title.* "$SESSION_ROOT"/victory-title-out.*; do
            [ -d "$_sss_dir" ] || continue
            # This run's own paths can never be stale (the sweep also runs from
            # the wrapper's teardown, while its directories still exist).
            if [ "$_sss_dir" = "${WORK:-}" ] || [ "$_sss_dir" = "${OUT:-}" ]; then
                _sss_kept=$((_sss_kept + 1))
                continue
            fi
            if ! is_session_dir_path "$_sss_dir"; then
                _sss_kept=$((_sss_kept + 1))
                continue
            fi
            case "$(_session_owner_state "$_sss_dir")" in
                alive)
                    _sss_kept=$((_sss_kept + 1))
                    continue
                    ;;
                dead)
                    : # the owner is gone: stale at any age
                    ;;
                *)
                    # No usable marker: only a bounded age makes it stale. A
                    # fresh markerless directory is a launcher mid-creation.
                    if [ "$SESSION_MAX_AGE" -gt 0 ] && \
                        [ -n "$(find "$_sss_dir" -maxdepth 0 -mmin "+$_sss_minutes" 2>/dev/null)" ]; then
                        : # aged out
                    else
                        _sss_kept=$((_sss_kept + 1))
                        continue
                    fi
                    ;;
            esac
            if rm -rf -- "$_sss_dir" 2>/dev/null && [ ! -e "$_sss_dir" ]; then
                _sss_removed=$((_sss_removed + 1))
            else
                _sss_kept=$((_sss_kept + 1))
            fi
        done
    fi
    echo "session_sweep removed=$_sss_removed kept=$_sss_kept"
}

# Free GB on the volume that holds $1 (integer, truncated), or nothing when df
# cannot be read. `df -k` keeps the units KiB and is identical on macOS and
# Linux; no GNU-only flag is used anywhere here.
session_free_gb() {
    _sfg_kb="$(df -k "${1:-$SESSION_ROOT}" 2>/dev/null | awk 'END {print $4}')"
    case "$_sfg_kb" in
        ''|*[!0-9]*) return 1 ;;
    esac
    printf '%s\n' $(( _sfg_kb / 1048576 ))
}

# Refuse to boot when the session volume cannot hold several sessions.
session_preflight() {
    [ "$SESSION_MIN_FREE_GB" -gt 0 ] || return 0
    _sp_free="$(session_free_gb "$SESSION_ROOT" || true)"
    case "$_sp_free" in
        ''|*[!0-9]*)
            echo "run-title-metal.sh: WARN: cannot read free space for $SESSION_ROOT; skipping the disk preflight" >&2
            return 0
            ;;
    esac
    if [ "$_sp_free" -lt "$SESSION_MIN_FREE_GB" ]; then
        echo "run-title-metal.sh: FAIL: only ${_sp_free} GB free on the session volume ($SESSION_ROOT), below the ${SESSION_MIN_FREE_GB} GB preflight (a title boot copies several GB per session). Free space or lower VICTORY_MIN_FREE_GB." >&2
        return 1
    fi
    echo "disk_preflight root=$SESSION_ROOT free_gb=$_sp_free required_gb=$SESSION_MIN_FREE_GB"
    return 0
}

cleanup() {
    status=$?
    # The EXIT trap owns teardown: ignore further signals and disable `set -e`
    # so a second signal, a failing helper or a full disk cannot abort the
    # session removal. Traps are cleared only for the final exit.
    trap '' INT TERM HUP
    set +e
    # Stop the private prefix's wineserver first so its guests do not linger.
    if [ -n "${WORK:-}" ] && [ -d "$WORK/wineprefix" ] && [ -n "${WINE:-}" ] && [ -x "${WINE%/*}/wineserver" ]; then
        WINEPREFIX="$WORK/wineprefix" "${WINE%/*}/wineserver" -k -w >/dev/null 2>&1 || true
    fi
    # Reap every PID this launcher started (host daemon, Wine guest, helper
    # children): TERM, bounded wait, KILL survivors, bounded wait. The unique
    # temp dir is the ownership proof for any leftover grandchild; the local
    # `victory_hygiene_reap_marker` override above signs only a marker match
    # whose parentage or start time proves it belongs to this run.
    victory_hygiene_reap || true
    victory_hygiene_reap_marker "${WORK:-}" || true
    echo "PROCESS_CHECK host=0 guest=0 survivors=${VICTORY_HYGIENE_SURVIVORS:-0}"
    victory_hygiene_lock_release || true
    remove_session_work || true
    remove_owned_out || true
    trap - EXIT INT TERM HUP
    victory_hygiene_finalize "$status"
}
# --- Helper-only test hook -------------------------------------------------
# test-launcher-hygiene.sh sources this file (with a valid `--headless --
# /usr/bin/true` argument list) and VICTORY_LAUNCHER_HELPERS_ONLY=1 to exercise
# the cleanup helpers without a host, a guest, Wine or a GPU. It returns after
# every helper is defined and before the EXIT trap, the session sweep or any
# directory is created. `return` applies to a sourced file; `exit` covers direct
# execution.
if [ "${VICTORY_LAUNCHER_HELPERS_ONLY:-0}" = 1 ]; then
    return 0 2>/dev/null || exit 0
fi

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

# --- ADR-068: sweep first, preflight second, then create -------------------
# Nothing this run owns exists yet, so a sweep here can only remove sessions
# whose owner is provably gone and a failed preflight leaves the disk untouched.
session_sweep
if ! session_preflight; then
    exit 3
fi

if [ -n "$OUT" ]; then
    case "$OUT" in
        /*) ;;
        *) OUT="$START_DIR/$OUT" ;;
    esac
    mkdir -p "$OUT" || { echo "run-title-metal.sh: cannot create --out $OUT" >&2; exit 2; }
    OUT_OWNED=0
else
    OUT="$(mktemp -d "${TMPDIR:-/tmp}/victory-title-out.XXXXXXXX")" \
        || fail_setup "cannot create the default diagnostics directory"
    OUT_OWNED=1
fi
OUT="$(cd "$OUT" && pwd)"
if [ "$OUT_OWNED" = 1 ]; then
    session_marker_write "$OUT"
fi

if [ -z "${WINE:-}" ]; then
    for wine in "$ROOT/target/wine-cx/bin/wine" \
        "$ROOT/../../../VIctory-macOS/target/wine-cx/bin/wine" \
        "$HOME/Library/Caches/victory-macos/target/wine-cx/bin/wine"; do
        if [ -x "$wine" ]; then
            WINE="$wine"
            break
        fi
    done
fi
if [ -z "${WINE:-}" ]; then
    WINE="$(command -v wine || true)"
fi
export WINE

WORK="$(mktemp -d "${TMPDIR:-/tmp}/victory-title.XXXXXXXX")" \
    || fail_setup "cannot create the session directory"
# The ownership marker is written before anything else touches WORK: the sweep
# in another (or the next) launcher keeps a session whose marker names a live
# process, so an interrupted boot is recoverable without a SIGKILL trap.
session_marker_write "$WORK"
SHARE="$WORK/share"
SECRET="$WORK/secret.hex"
FENCE_PAGE="$SHARE/gpu-fence.v1.page"
TELEMETRY="$OUT/telemetry.json"
HOST_LOG="$OUT/host.log"
GUEST_LOG="$OUT/guest.log"
SUMMARY="$OUT/summary.txt"
GUEST_REPORT="$SHARE/live-gate.report"
FRAMES_CSV="$SHARE/live-gate.frames.csv"
victory_hygiene_work "$WORK"

# --- Serialise exclusive GPU work ------------------------------------------
victory_hygiene_lock_acquire "$LOCK"

mkdir -m 700 "$SHARE"
SECRET_HEX=""
if [ "$BACKEND" = metal ]; then
    if ! command -v openssl >/dev/null 2>&1; then
        fail_setup "openssl is required for the fresh host secret"
    fi
    openssl rand -hex 32 >"$SECRET" || fail_setup "cannot generate the host secret"
    chmod 600 "$SECRET"
    SECRET_HEX="$(cat "$SECRET")"
fi

winpath() {
    printf 'Z:%s' "$(printf '%s' "$1" | tr '/' '\\')"
}

if [ -z "${WINE:-}" ] || [ ! -x "$WINE" ]; then
    fail_setup "no Wine executable found (set WINE=...)"
fi

TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
case "$TARGET_DIR" in
    /*) ;;
    *) TARGET_DIR="$ROOT/$TARGET_DIR" ;;
esac
HOST_PROFILE="${VICTORY_HOST_PROFILE:-diag}"
case "$HOST_PROFILE" in
    dev|debug) HOST_PROFILE=dev; HOST_DIR=debug ;;
    *) HOST_DIR="$HOST_PROFILE" ;;
esac
HOST_BIN="$TARGET_DIR/aarch64-apple-darwin/$HOST_DIR/victory_metal_host"

if [ "$BACKEND" = metal ] && [ ! -x "$HOST_BIN" ]; then
    echo "run-title-metal.sh: building the ARM64 victory_metal_host (missing $HOST_BIN, profile $HOST_PROFILE)..."
    if ! victory_hygiene_run cargo build --locked --profile "$HOST_PROFILE" -p victory-metal --target aarch64-apple-darwin --bin victory_metal_host; then
        fail_setup "the ARM64 host daemon did not build"
    fi
fi
if [ "$BACKEND" = metal ] && [ ! -x "$HOST_BIN" ]; then
    fail_setup "missing $HOST_BIN after the build"
fi

# --- Gate detection --------------------------------------------------------
GATE_MODE=0
case "$GUEST_EXE" in
    *live_d3d12_gate*) GATE_MODE=1 ;;
esac
for argument in "$@"; do
    if [ "$argument" = "live_d3d12_guest_gate" ]; then
        GATE_MODE=1
    fi
done
if [ "${VICTORY_LIVE_GATE:-}" = "1" ]; then
    GATE_MODE=1
fi
if [ "$GATE_MODE" = 1 ]; then
    MODE="gate"
fi

# --- Prepare the DXIL pool and reflection ABIs (gate guest only) -----------
# Adapted from tools/macos/metal-poc/live-d3d12-gate.sh so the gate can be
# launched through this single entry point. Generic titles skip this entirely.
METALLIB_DIR="$WORK/metallib"
HLSL_DIR="$WORK/hlsl"
DXIL_DIR="$WORK/dxil"
ABI_DIR="$WORK/abi"
SHARE_PIPE="$SHARE/pipelines"
IRCONV="$TARGET_DIR/x86_64-apple-darwin/debug/victory-irconverter"
# The converter library, resolved in the same order the pool uses:
# VICTORY_METAL_IRCONVERTER names the dylib itself, D3DMETAL_RES names the
# resource directory that holds it, and the D3DMetal install is the fallback.
if [ -n "${VICTORY_METAL_IRCONVERTER:-}" ]; then
    CONV="$VICTORY_METAL_IRCONVERTER"
elif [ -n "${D3DMETAL_RES:-}" ]; then
    CONV="$D3DMETAL_RES/libmetalirconverter.dylib"
else
    CONV="$HOME/Library/Caches/victory-macos/target/wine-cx/lib/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib"
fi

find_tool() {
    # $1 = relative path under a candidate root
    for base in "${TOOLCHAIN_ROOT:-}" "$ROOT/../../.." "$ROOT" "$HOME/developer/compatibility"; do
        [ -n "$base" ] || continue
        if [ -e "$base/$1" ]; then
            printf '%s/%s' "$base" "$1"
            return 0
        fi
    done
    return 1
}

DXC_DIR="${DXC_DIR:-$(dirname "$(find_tool toolchains/dxc/bin/x64/dxc.exe 2>/dev/null || echo /nonexistent/dxc.exe)")}"
DXC_EXE="$DXC_DIR/dxc.exe"

write_hlsl() {
    mkdir -p "$HLSL_DIR" "$DXIL_DIR" "$METALLIB_DIR"
    cat >"$HLSL_DIR/vs.hlsl" <<'EOS'
struct VSOut { float4 pos : SV_Position; };
[RootSignature("RootFlags(0)")]
VSOut main(uint vid : SV_VertexID) {
    float2 c[3] = { float2(-1.0,-1.0), float2(3.0,-1.0), float2(-1.0,3.0) };
    VSOut o; o.pos = float4(c[vid], 0.0, 1.0); return o;
}
EOS
    cat >"$HLSL_DIR/ps.hlsl" <<'EOS'
struct PSOut { float4 c0 : SV_Target0; float4 c1 : SV_Target1; };
[RootSignature("RootFlags(0)")]
PSOut main() {
    PSOut o;
    o.c0 = float4(1.0, 128.0/255.0, 0.0, 1.0);
    o.c1 = float4(0.0, 128.0/255.0, 1.0, 1.0);
    return o;
}
EOS
    cat >"$HLSL_DIR/psm.hlsl" <<'EOS'
[RootSignature("RootFlags(0)")]
float4 main() : SV_Target { return float4(0.0, 1.0, 1.0, 1.0); }
EOS
    cat >"$HLSL_DIR/cs.hlsl" <<'EOS'
// The culling kernel writes the indirect draw record the following
// ExecuteIndirect reads; the Wave64 values keep the console wave intrinsics.
RWStructuredBuffer<uint> gArgs : register(u0);
[RootSignature("RootFlags(0), UAV(u0)")]
[numthreads(64,1,1)]
void main(uint tid : SV_DispatchThreadID) {
    uint lanes = WaveGetLaneCount();
    uint sum = WaveActiveSum(tid + 1u);
    if (tid == 0u) {
        gArgs[0] = 3u;
        gArgs[1] = 1u;
        gArgs[2] = 0u;
        gArgs[3] = 0u;
    }
    if (sum == 0xdeadbeefu && lanes == 12345u) {
        gArgs[3] = 0xdeadbeefu;
    }
}
EOS
    # A mesh shader whose used constant table pushes the Mesh+Pixel pair well
    # over Metal's 32 KiB mesh-output budget class.
    python3 - "$HLSL_DIR/ms.hlsl" <<'PY'
import sys
n = 8192
vals = ",".join(str((i * 2654435761) & 0xffffffff) for i in range(n))
src = f'''struct VOut {{ float4 pos : SV_Position; }};
static const uint gTable[{n}] = {{{vals}}};
[outputtopology("triangle")]
[numthreads(32,1,1)]
[RootSignature("RootFlags(0)")]
void main(out indices uint3 tri[1], out vertices VOut verts[3], uint gid : SV_GroupID) {{
    SetMeshOutputCounts(3, 1);
    uint acc = gTable[gid % {n}] ^ gTable[(gid * 7u + 1u) % {n}];
    float2 c[3] = {{ float2(-1.0,-1.0), float2(3.0,-1.0), float2(-1.0,3.0) }};
    for (uint i = 0; i < 3; i++) {{
        verts[i].pos = float4(c[i] + float(acc & 1u), 0.0, 1.0);
    }}
    tri[0] = uint3(0, 1, 2);
}}
'''
open(sys.argv[1], "w").write(src)
PY
}

compile_dxil() {
    # $1 = source, $2 = profile, $3 = entry, $4 = output stem
    src_win="$("$WINE" winepath -w "$HLSL_DIR/$1" 2>/dev/null | tr -d '\r\n')"
    out_win="$("$WINE" winepath -w "$DXIL_DIR/$4.dxil" 2>/dev/null | tr -d '\r\n')"
    ( cd "$DXC_DIR" && "$WINE" ./dxc.exe -T "$2" -E "$3" -Od -Fo "$out_win" "$src_win" ) \
        >"$WORK/dxc-$4.log" 2>&1 || true
    if [ ! -s "$DXIL_DIR/$4.dxil" ]; then
        echo "DXC_ERROR stem=$4 profile=$2 entry=$3"
        tail -5 "$WORK/dxc-$4.log" >&2 || true
        return 1
    fi
    return 0
}

pool_stage() {
    POOL_STATUS="unavailable"
    [ -f "$DXC_EXE" ] || { echo "POOL_UNAVAILABLE dxc.exe missing"; return 0; }
    [ -f "$CONV" ] || { echo "POOL_UNAVAILABLE libmetalirconverter.dylib missing"; return 0; }
    if [ ! -x "$IRCONV" ]; then
        echo "run-title-metal.sh: building the x86_64 victory-irconverter worker..."
        if ! victory_hygiene_run cargo build --locked -p victory-metal --target x86_64-apple-darwin --bin victory-irconverter; then
            echo "POOL_UNAVAILABLE victory-irconverter did not build"
            return 0
        fi
    fi
    [ -x "$IRCONV" ] || { echo "POOL_UNAVAILABLE victory-irconverter missing"; return 0; }
    write_hlsl
    compile_dxil vs.hlsl vs_6_0 main vs || return 0
    compile_dxil ps.hlsl ps_6_0 main ps || return 0
    compile_dxil ms.hlsl ms_6_5 main ms || return 0
    compile_dxil psm.hlsl ps_6_0 main psm || return 0
    compile_dxil cs.hlsl cs_6_6 main cs || return 0

    cat >"$WORK/pool_worker.py" <<'PY'
import atexit
import json
import os
import signal
import subprocess
import sys
import time

dxil_dir, worker, converter, out_dir = sys.argv[1:5]
os.makedirs(out_dir, exist_ok=True)
jobs = [("vs", 1, "main"), ("ps", 2, "main"), ("ms", 5, "main"),
        ("psm", 2, "main"), ("cs", 8, "main")]
env = dict(os.environ)
env["VICTORY_IRCONVERTER_STDIO_REFLECTION"] = "1"
proc = subprocess.Popen([worker, "--stdio", "--converter", converter],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE, env=env)


def _reap_worker():
    # Reap the stdio worker on normal exit, protocol error, SIGTERM or SIGHUP.
    try:
        if proc.stdin is not None:
            proc.stdin.close()
    except OSError:
        pass
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
    for stream in (proc.stdout, proc.stderr):
        try:
            if stream is not None:
                stream.close()
        except OSError:
            pass


atexit.register(_reap_worker)


def _on_signal(signum, frame):
    raise SystemExit(128 + signum)


signal.signal(signal.SIGTERM, _on_signal)
signal.signal(signal.SIGHUP, _on_signal)

timings = []
written = {}
reflections = {}
started = time.time()
for index, (name, stage, entry) in enumerate(jobs):
    path = os.path.join(dxil_dir, name + ".dxil")
    dxil = open(path, "rb").read()
    header = f"VMJOB {index + 1} {1000 + index} {stage} {len(entry)} {len(dxil)}\n".encode()
    began = time.time()
    proc.stdin.write(header + entry.encode() + dxil)
    proc.stdin.flush()
    line = proc.stdout.readline()
    parts = line.split()
    if not parts or parts[0] != b"VMRES2":
        print(f"POOL_ERROR {name} protocol={line[:80]!r}")
        proc.kill()
        sys.exit(3)
    status = int(parts[3])
    metallib_len = int(parts[4])
    reflection_len = int(parts[5])
    metallib = proc.stdout.read(metallib_len)
    reflection = proc.stdout.read(reflection_len)
    elapsed = (time.time() - began) * 1000.0
    timings.append((name, elapsed, status, len(metallib)))
    if status != 0 or not metallib.startswith(b"MTLB"):
        print(f"POOL_ERROR {name} status={status} message={metallib[:160]!r}")
        proc.kill()
        sys.exit(3)
    if not reflection:
        print(f"POOL_ERROR {name} reflection JSON is empty")
        proc.kill()
        sys.exit(3)
    try:
        parsed = json.loads(reflection)
    except ValueError as error:
        print(f"POOL_ERROR {name} reflection JSON does not parse: {error}")
        proc.kill()
        sys.exit(3)
    if "TopLevelArgumentBuffer" not in parsed:
        print(f"POOL_ERROR {name} reflection has no TopLevelArgumentBuffer")
        proc.kill()
        sys.exit(3)
    written[name] = os.path.join(out_dir, name + ".metallib")
    open(written[name], "wb").write(metallib)
    reflection_path = os.path.join(out_dir, name + ".reflection.json")
    open(reflection_path, "wb").write(reflection)
    reflections[name] = {
        "bytes": len(reflection),
        "path": reflection_path,
        "params": len(parsed.get("TopLevelArgumentBuffer", [])),
        "entry": parsed.get("EntryPoint", ""),
    }
proc.stdin.close()
proc.wait()
total_s = max(time.time() - started, 1e-9)
jobs_per_s = len(jobs) / total_s
first_ms = timings[0][1]
warm = [t for _, t, _, _ in timings[1:]]
warm_avg = sum(warm) / len(warm) if warm else 0.0
summary = {
    "jobs": len(jobs),
    "seconds": round(total_s, 3),
    "jobs_per_s": round(jobs_per_s, 2),
    "first_job_ms": round(first_ms, 3),
    "subsequent_avg_ms": round(warm_avg, 3),
    "mesh_pair_bytes": os.path.getsize(written["ms"]) + os.path.getsize(written["psm"]),
    "metallib_bytes": {k: os.path.getsize(v) for k, v in written.items()},
    "reflection": reflections,
    "reflection_bytes": {k: v["bytes"] for k, v in reflections.items()},
}
print("POOL_SUMMARY " + json.dumps(summary))
PY
    pool_worker_rc=0
    victory_hygiene_run python3 "$WORK/pool_worker.py" \
        "$DXIL_DIR" "$IRCONV" "$CONV" "$METALLIB_DIR" \
        >"$WORK/pool-worker.log" 2>&1 || pool_worker_rc=$?
    cat "$WORK/pool-worker.log" || true
    if [ "$pool_worker_rc" -ne 0 ]; then
        echo "POOL_UNAVAILABLE the --stdio worker refused a job (see above)"
        POOL_STATUS="failed"
        return 0
    fi
    POOL_STATUS="translated"
}

build_abis() {
    mkdir -p "$ABI_DIR" "$WORK/abi-helper/src" "$SHARE_PIPE"
    cat >"$WORK/abi-helper/Cargo.toml" <<EOS
[package]
name = "gate-abi"
version = "0.0.0"
edition = "2021"

[workspace]

[dependencies]
victory-metal = { path = "$ROOT/crates/victory-metal" }
EOS
    cat >"$WORK/abi-helper/src/main.rs" <<'EOS'
fn main() {
    let mut groups: Vec<Vec<String>> = vec![Vec::new()];
    for argument in std::env::args().skip(1) {
        if argument == "--" {
            groups.push(Vec::new());
        } else {
            groups.last_mut().expect("a group").push(argument);
        }
    }
    for group in groups.iter().filter(|group| !group.is_empty()) {
        let out = &group[0];
        let mut stages: Vec<(u8, String)> = Vec::new();
        let mut index = 1;
        while index + 1 < group.len() {
            let stage: u8 = group[index].parse().expect("wire stage code");
            let path = &group[index + 1];
            let json = std::fs::read_to_string(path).expect("read reflection JSON");
            let layout =
                victory_metal::macos::bindings::RootSignatureLayout::from_converter_reflection_json(
                    &json,
                )
                .unwrap_or_else(|error| panic!("{path}: {error}"));
            eprintln!(
                "ABI_STAGE path={path} stage={stage} params={} argbuf={} entry={}",
                layout.parameters().len(),
                layout.argument_buffer_len(),
                layout.entry_point()
            );
            stages.push((stage, json));
            index += 2;
        }
        let mut abi = Vec::with_capacity(6 + stages.len() * 8);
        abi.extend_from_slice(b"VAB1");
        abi.push(1);
        abi.push(u8::try_from(stages.len()).expect("stage count fits u8"));
        for (stage, json) in &stages {
            abi.push(*stage);
            abi.extend_from_slice(
                &u32::try_from(json.len())
                    .expect("reflection JSON length fits u32")
                    .to_le_bytes(),
            );
            abi.extend_from_slice(json.as_bytes());
        }
        std::fs::write(out, &abi).expect("write VAB1");
        eprintln!("ABI_WRITTEN path={out} bytes={} stages={}", abi.len(), stages.len());
    }
}
EOS
    if [ "$POOL_STATUS" = "translated" ]; then
        echo "run-title-metal.sh: encoding reflection-derived pipeline ABIs..."
        if CARGO_TARGET_DIR="$TARGET_DIR" victory_hygiene_run cargo run --offline --quiet \
            --manifest-path "$WORK/abi-helper/Cargo.toml" --target aarch64-apple-darwin -- \
            "$ABI_DIR/graphics.vab1" 0 "$METALLIB_DIR/vs.reflection.json" \
                1 "$METALLIB_DIR/ps.reflection.json" -- \
            "$ABI_DIR/mesh.vab1" 2 "$METALLIB_DIR/ms.reflection.json" \
                1 "$METALLIB_DIR/psm.reflection.json" -- \
            "$ABI_DIR/compute.vab1" 4 "$METALLIB_DIR/cs.reflection.json" \
            >"$WORK/abi.log" 2>&1; then
            ABI_STATUS="built"
            ABI_SUMMARY="$(grep '^ABI_' "$WORK/abi.log" | tr '\n' ' ')"
        else
            ABI_STATUS="failed"
        fi
        cat "$WORK/abi.log" || true
    fi
    if [ "$POOL_STATUS" = "translated" ] && [ "$ABI_STATUS" = "built" ]; then
        cp "$METALLIB_DIR"/*.metallib "$METALLIB_DIR"/*.reflection.json "$ABI_DIR"/*.vab1 "$SHARE_PIPE"/
    fi
}

if [ "$GATE_MODE" = 1 ] && [ "$BACKEND" = metal ]; then
    echo "run-title-metal.sh: preparing the gate DXIL pool and reflection ABIs..."
    pool_stage >"$WORK/pool.log" 2>&1 || true
    cat "$WORK/pool.log"
    POOL_SUMMARY="$(sed -n 's/^POOL_SUMMARY //p' "$WORK/pool.log" | tail -1)"
    build_abis
elif [ "$GATE_MODE" = 1 ]; then
    # The metallib pool and VAB1 ABIs are native-metal artifacts and cannot be
    # built without starting the native daemon's toolchain; the reference run
    # records what the D3D12 path returned instead.
    echo "run-title-metal.sh: VICTORY_BACKEND=d3d12: skipping the native metallib/ABI pool"
fi

# --- Converter worker availability (ADR-038) -------------------------------
# `victory_metal_host` runs the ADR-038 translation pool: it spawns
# `victory-irconverter --stdio --converter <libmetalirconverter.dylib>` for
# every stage. The pool resolves both paths from its own environment once, at
# startup, so this launcher resolves and exports them here, before `start_host`
# backgrounds the daemon. It never overrides a value the caller already
# exported, and it builds the x86_64 worker when the gate's pool stage did not
# (a title run does not compile HLSL first). The Win64 guest must not inherit
# any of them: `unset` after `start_host` keeps its pool cache-only so the VP3
# host-translation path is selected (ADR-038).
prepare_converter_env() {
    if [ ! -x "$IRCONV" ]; then
        echo "run-title-metal.sh: building the x86_64 victory-irconverter worker (missing $IRCONV)..."
        if ! victory_hygiene_run cargo build --locked -p victory-metal \
            --target x86_64-apple-darwin --bin victory-irconverter; then
            echo "run-title-metal.sh: WARN: the x86_64 converter worker did not build; host translation will be refused" >&2
        fi
    fi
    if [ -z "${VICTORY_IRCONVERTER_WORKER:-}" ] && [ -x "$IRCONV" ]; then
        VICTORY_IRCONVERTER_WORKER="$IRCONV"
    fi
    if [ -n "${VICTORY_IRCONVERTER_WORKER:-}" ] && [ -x "${VICTORY_IRCONVERTER_WORKER}" ]; then
        export VICTORY_IRCONVERTER_WORKER
    fi
    if [ -z "${VICTORY_METAL_IRCONVERTER:-}" ] && [ -f "$CONV" ]; then
        VICTORY_METAL_IRCONVERTER="$CONV"
    fi
    if [ -n "${VICTORY_METAL_IRCONVERTER:-}" ] && [ -f "${VICTORY_METAL_IRCONVERTER}" ]; then
        export VICTORY_METAL_IRCONVERTER
    fi
    echo "CONVERTER_ENV worker=${VICTORY_IRCONVERTER_WORKER:-none} converter=${VICTORY_METAL_IRCONVERTER:-none}"
}

# --- Start the ARM64 daemon ------------------------------------------------
start_host() {
    set -- --secret-file "$SECRET" --port 0 --once --share-dir "$SHARE" \
        --telemetry-json "$TELEMETRY"
    if [ "$WINDOW" = 1 ]; then
        set -- "$@" --window
    else
        set -- "$@" --headless
    fi
    if [ "$GATE_MODE" = 1 ]; then
        set -- "$@" --aaa-frame
    fi
    : >"$HOST_LOG"
    "$HOST_BIN" "$@" >"$HOST_LOG" 2>&1 &
    HOST_PID=$!
    victory_hygiene_track "$HOST_PID"
    HOST_STARTED=1
}

if [ "$BACKEND" = metal ]; then
    echo "run-title-metal.sh: starting the ARM64 victory-metal-host daemon..."
    prepare_converter_env
    start_host

    ready=0
    waited=0
    while [ "$waited" -lt 600 ]; do
        if grep -q '^victory-metal-host: ready port=' "$HOST_LOG" 2>/dev/null; then
            ready=1
            break
        fi
        if ! kill -0 "$HOST_PID" 2>/dev/null; then
            break
        fi
        sleep 0.1
        waited=$((waited + 1))
    done
    if [ "$ready" -ne 1 ]; then
        echo "run-title-metal.sh: FAIL: the host daemon did not become ready (pid $HOST_PID)" >&2
        cat "$HOST_LOG" >&2 || true
        exit 3
    fi
    HOST_READY_LINE="$(grep '^victory-metal-host: ready port=' "$HOST_LOG" | tail -1)"
    PORT="$(printf '%s\n' "$HOST_READY_LINE" | sed -n 's/^victory-metal-host: ready port=\([0-9][0-9]*\).*$/\1/p')"
    [ -n "$PORT" ] || fail_setup "the host did not publish its port"
    WINDOW_SIZE="$(printf '%s\n' "$HOST_READY_LINE" | sed -n 's/.* window=\([0-9][0-9]*x[0-9][0-9]*\).*/\1/p')"
    echo "run-title-metal.sh: host ready: $HOST_READY_LINE"
else
    echo "run-title-metal.sh: VICTORY_BACKEND=d3d12: reference mode, no native host daemon"
    : >"$HOST_LOG"
fi

compute_id="$(sed -n 's/^id=\([0-9][0-9]*\)$/\1/p' "$SHARE/victory-metal-host.compute.id" 2>/dev/null | tail -1)"
graphics_id="$(sed -n 's/^id=\([0-9][0-9]*\)$/\1/p' "$SHARE/victory-metal-host.graphics.id" 2>/dev/null | tail -1)"

# --- Host-only converter environment (ADR-038) -----------------------------
# `VICTORY_IRCONVERTER_WORKER` and `VICTORY_METAL_IRCONVERTER` name macOS
# builds that only `victory_metal_host` can run: the host reads them when it
# creates the ADR-038 translation pool it sandboxes behind Rosetta.
# `prepare_converter_env` exported them before `start_host`, so the daemon (and
# only the daemon) inherited them. The Win64 guest must not: a guest that sees
# a macOS worker path builds a pool whose child dies at once, and the refusal is
# reported as `Translation` instead of the `ConverterUnavailable` that selects
# the VP3 host-translation path. `CONV` (the dylib the gate's own pool stage
# used above) is already resolved and stays a shell variable only. The share
# dir, fence page, endpoint and secret below stay in the guest environment.
unset VICTORY_IRCONVERTER_WORKER VICTORY_METAL_IRCONVERTER

# --- Guest environment -----------------------------------------------------
export WINEPREFIX="$WORK/wineprefix"
export WINEDEBUG="${WINEDEBUG:--all}"
if [ "$BACKEND" = metal ]; then
    export WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d${WINEDLLOVERRIDES:+;$WINEDLLOVERRIDES}"
else
    # The reference run needs Apple's translation layer, exactly like
    # tools/macos/victory.sh, instead of Wine's builtin D3D12.
    export WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d;d3d12,d3d12core,dxgi=b${WINEDLLOVERRIDES:+;$WINEDLLOVERRIDES}"
fi

if [ "$BACKEND" = metal ] && [ "${VICTORY_SHADER_CACHE_DIR+x}" != x ]; then
    shader_cache="${VICTORY_METAL_CACHE_ROOT:-$HOME/Library/Caches/victory-macos/cache}/shaders-metal"
    if mkdir -p "$shader_cache" && shader_cache="$(cd "$shader_cache" && pwd -P)"; then
        export VICTORY_SHADER_CACHE_DIR="$(winpath "$shader_cache")"
    else
        echo "warning: persistent guest shader cache is unavailable" >&2
    fi
fi

# Host-owned connection values always win: they describe this exact daemon.
# The d3d12 reference has no daemon, so it exports no endpoint/secret at all.
export VICTORY_BACKEND="$BACKEND"
if [ "$BACKEND" = metal ]; then
    export VICTORY_METAL_PORT="$PORT"
    export VICTORY_METAL_ENDPOINT="127.0.0.1:$PORT"
    export VICTORY_METAL_SECRET="$SECRET_HEX"
fi
export VICTORY_METAL_SHARE_DIR="$(winpath "$SHARE")"
export VICTORY_METAL_FENCE_PAGE="$(winpath "$FENCE_PAGE")"
export VICTORY_FRAME_MEASURED="${FRAMES:-${VICTORY_FRAME_MEASURED:-120}}"
export VICTORY_FRAME_WARMUP="${VICTORY_FRAME_WARMUP:-20}"

# ADR-031's wrapper reads these resolved values for its own summary. The
# session secret is deliberately not part of this block.
if [ "$PRINT_ENV" = 1 ]; then
    echo "LAUNCH_ENV backend=$BACKEND"
    if [ "$BACKEND" = metal ]; then
        echo "LAUNCH_ENV endpoint=127.0.0.1:$PORT"
    else
        echo "LAUNCH_ENV endpoint=none"
    fi
    echo "LAUNCH_ENV share_dir=$SHARE"
    echo "LAUNCH_ENV fence_page=$FENCE_PAGE"
fi

if [ "$GATE_MODE" = 1 ]; then
    export VICTORY_LIVE_GATE=1
    export VICTORY_LIVE_GATE_OUT="$(winpath "$GUEST_REPORT")"
    export VICTORY_LIVE_GATE_CSV="$(winpath "$FRAMES_CSV")"
    export VICTORY_LIVE_GATE_GRAPHICS_ID="${graphics_id:-0}"
    export VICTORY_LIVE_GATE_COMPUTE_ID="${compute_id:-0}"
    export VICTORY_LIVE_GATE_METALLIB_VS="$(winpath "$SHARE_PIPE/vs.metallib")"
    export VICTORY_LIVE_GATE_METALLIB_PS="$(winpath "$SHARE_PIPE/ps.metallib")"
    export VICTORY_LIVE_GATE_METALLIB_MS="$(winpath "$SHARE_PIPE/ms.metallib")"
    export VICTORY_LIVE_GATE_METALLIB_PSM="$(winpath "$SHARE_PIPE/psm.metallib")"
    export VICTORY_LIVE_GATE_METALLIB_CS="$(winpath "$SHARE_PIPE/cs.metallib")"
    export VICTORY_LIVE_GATE_ABI_GRAPHICS="$(winpath "$SHARE_PIPE/graphics.vab1")"
    export VICTORY_LIVE_GATE_ABI_MESH="$(winpath "$SHARE_PIPE/mesh.vab1")"
    export VICTORY_LIVE_GATE_ABI_COMPUTE="$(winpath "$SHARE_PIPE/compute.vab1")"
    export VICTORY_LIVE_GATE_REFLECTION_GRAPHICS="$(winpath "$SHARE_PIPE/vs.reflection.json")"
    export VICTORY_LIVE_GATE_REFLECTION_MESH="$(winpath "$SHARE_PIPE/ms.reflection.json")"
    export VICTORY_LIVE_GATE_REFLECTION_COMPUTE="$(winpath "$SHARE_PIPE/cs.reflection.json")"
    # The gate expects the 1280x720 present surface it records in its report.
    export VICTORY_METAL_SURFACE="${VICTORY_METAL_SURFACE:-1}"
    export VICTORY_METAL_PRESENT_TEXTURE="${VICTORY_METAL_PRESENT_TEXTURE:-4096}"
    export VICTORY_METAL_SURFACE_WIDTH="${VICTORY_METAL_SURFACE_WIDTH:-1280}"
    export VICTORY_METAL_SURFACE_HEIGHT="${VICTORY_METAL_SURFACE_HEIGHT:-720}"
fi

# --- Run the Win64 guest under Wine ----------------------------------------
echo "run-title-metal.sh: running the Win64 guest under Wine (backend=$BACKEND, mode=$MODE, frames=$VICTORY_FRAME_MEASURED, warmup=$VICTORY_FRAME_WARMUP)..."
GUEST_TIMEOUT="${GUEST_TIMEOUT:-900}"
# Capture the guest output to guest.log and echo it afterwards: POSIX sh has no
# pipefail, so a `| tee` pipeline would hide the guest exit status.
"$WINE" "$GUEST_EXE" "$@" >"$GUEST_LOG" 2>&1 &
GUEST_PID=$!
victory_hygiene_track "$GUEST_PID"
guest_deadline=$(( $(date +%s) + GUEST_TIMEOUT ))
post_consent_started=0
while kill -0 "$GUEST_PID" 2>/dev/null; do
    if [ "${C91_POST_CONSENT_TIMEOUT:-0}" = 1 ] && [ "$post_consent_started" = 0 ] \
        && grep -q 'CROSSED consent at frame' "$OUT.driver.log" 2>/dev/null; then
        post_consent_started=1
        guest_deadline=$(( $(date +%s) + GUEST_TIMEOUT ))
    fi
    if [ "$(date +%s)" -ge "$guest_deadline" ]; then
        echo "run-title-metal.sh: WARN: the Wine guest did not finish within ${GUEST_TIMEOUT}s; stopping it" >&2
        kill "$GUEST_PID" 2>/dev/null || true
        GUEST_TIMED_OUT=1
        break
    fi
    sleep 0.2
done
GUEST_RC=0
victory_hygiene_wait_pid "$GUEST_PID" 10 || GUEST_RC=$?
if [ "$GUEST_RC" -eq 124 ]; then
    # TERM was ignored; wait_pid escalated to KILL and reaped it.
    GUEST_RC=143
    GUEST_TIMED_OUT=1
fi
victory_hygiene_untrack "$GUEST_PID"
GUEST_PID=""
: # Cycle 91 capture leaves guest log private.

# --- Let the daemon finish its `--once` session, then stop it --------------
if [ "$HOST_STARTED" = 1 ]; then
    host_deadline=$(( $(date +%s) + 20 ))
    while kill -0 "$HOST_PID" 2>/dev/null; do
        if [ "$(date +%s)" -ge "$host_deadline" ]; then
            echo "run-title-metal.sh: WARN: the host did not exit after the guest; stopping it" >&2
            kill "$HOST_PID" 2>/dev/null || true
            HOST_TERMINATED=1
            break
        fi
        sleep 0.1
    done
    HOST_RC=0
    victory_hygiene_wait_pid "$HOST_PID" 10 || HOST_RC=$?
    if [ "$HOST_RC" -eq 124 ]; then
        HOST_RC=143
        HOST_TERMINATED=1
    fi
    victory_hygiene_untrack "$HOST_PID"
    HOST_PID=""
fi

# --- Structured summary ----------------------------------------------------
# A tracked child still alive at summary time is not a clean boot. Normally the
# host and the guest were untracked after their bounded wait, so this is 0. An
# owned marker match that is still running is also a survivor by definition:
# cleanup will stop it, but the summary must not call the boot clean first.
# (The scan is name-only and sends no signal; the cleanup reaper does the kill.)
PENDING_SURVIVORS=0
for _ps_pid in ${VICTORY_HYGIENE_PIDS:-}; do
    if victory_hygiene_alive "$_ps_pid"; then
        PENDING_SURVIVORS=$((PENDING_SURVIVORS + 1))
    fi
done
for _ps_pid in $(_vhr_owned_marker_pids "${WORK:-}"); do
    PENDING_SURVIVORS=$((PENDING_SURVIVORS + 1))
done

SUMMARY_RC=0
python3 - "$FRAMES_CSV" "$GUEST_REPORT" "$TELEMETRY" "$GUEST_RC" "$HOST_RC" \
    "$MODE" "$WINDOW" "$WINDOW_SIZE" "$FRAMES" "$SUMMARY" "$HOST_TERMINATED" \
    "$GUEST_TIMED_OUT" "$HOST_READY_LINE" "$GUEST_LOG" "$POOL_STATUS" \
    "$ABI_STATUS" "$graphics_id" "$compute_id" "$BACKEND" \
    "$PENDING_SURVIVORS" <<'PY' || SUMMARY_RC=$?
import json
import math
import os
import sys

(csv_path, report_path, telemetry_path, guest_rc, host_rc, mode, window,
 window_size, frames_cli, summary_path, host_terminated, guest_timed_out,
 ready_line, guest_log, pool_status, abi_status, graphics_id,
 compute_id, backend, pending_survivors) = sys.argv[1:21]
guest_rc = int(guest_rc)
host_rc = int(host_rc)
host_terminated = host_terminated == "1"
guest_timed_out = guest_timed_out == "1"
pending_survivors = int(pending_survivors)
# The daemon, its telemetry and the D3DMetal fallback assertions describe the
# native metal path only. A d3d12 run is D3DMetal by design and has no host.
check_host = backend == "metal"

values = []
if os.path.exists(csv_path):
    with open(csv_path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                values.append(float(line))

report = {}
if os.path.exists(report_path):
    with open(report_path) as handle:
        for line in handle:
            line = line.strip()
            if "=" in line:
                key, value = line.split("=", 1)
                report[key] = value

telemetry = {}
telemetry_ok = False
if os.path.exists(telemetry_path):
    try:
        with open(telemetry_path) as handle:
            telemetry = json.load(handle)
        telemetry_ok = True
    except (OSError, json.JSONDecodeError):
        telemetry = {}

def percentile(sorted_values, percent):
    if not sorted_values:
        return 0.0
    rank = max(1, math.ceil(percent / 100.0 * len(sorted_values)))
    return sorted_values[rank - 1]

values.sort()
count = len(values)
p50 = percentile(values, 50)
p95 = percentile(values, 95)
p99 = percentile(values, 99)
mean = sum(values) / count if count else 0.0
fps = 1000.0 / mean if mean > 0 else 0.0

try:
    expected = int(frames_cli) if frames_cli else int(report.get("measured_expected", 0))
except ValueError:
    expected = 0

host_fallback = telemetry.get("d3dmetal_fallback_count", None)
guest_fallback = report.get("d3dmetal_fallback_count", None)
guest_module = report.get("guest_d3dmetal_module", None)
host_loaded = telemetry.get("d3dmetal_loaded", None)
host_images = telemetry.get("d3dmetal_images", []) or []
unsupported_host = telemetry.get("unsupported_opcodes", {}) or {}
unsupported_guest = report.get("unsupported_opcodes", "") or ""
log_mentions = "unscanned"

def one_line(value):
    return str(value).replace("\n", " ").replace("\r", " ").strip()

def as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0

# A title boot writes no guest frames CSV (only the gate does), so a windowed
# run proves presentation with the daemon's own counters. The window counters
# are the presenting evidence; generic host frames only stand in when nothing
# better exists and never on their own establish a presenting boot.
host_frames_value = as_int(telemetry.get("frames")) if telemetry_ok else 0
host_window_presented = as_int(telemetry.get("window_presented")) if telemetry_ok else 0
host_window_drawables = as_int(telemetry.get("window_drawables")) if telemetry_ok else 0
if count > 0:
    presenting_frames = count
elif host_window_presented > 0:
    presenting_frames = host_window_presented
elif host_window_drawables > 0:
    presenting_frames = host_window_drawables
elif host_frames_value > 0:
    presenting_frames = host_frames_value
else:
    presenting_frames = 0
presenting_evidence = count > 0 or host_window_presented > 0 or host_window_drawables > 0

presenting_mode = check_host and window == "1" and mode != "gate"
expected_positive = expected > 0
frames_complete = expected_positive and presenting_frames >= expected
host_bad_exit = host_rc != 0 and not host_terminated

def d3dmetal_problem():
    """(exit, reason) for an observed D3DMetal fallback/module/image, or None."""
    if not check_host:
        return None
    if host_fallback not in (0, "0"):
        return (11, f"host d3dmetal_fallback_count={host_fallback}")
    if guest_fallback is not None and guest_fallback not in (0, "0"):
        return (11, f"guest d3dmetal_fallback_count={guest_fallback}")
    if guest_module is not None and guest_module not in (0, "0"):
        return (11, f"guest_d3dmetal_module={guest_module}")
    if host_loaded not in (False, 0):
        return (11, f"host d3dmetal_loaded={host_loaded}")
    if host_images:
        return (11, "host d3dmetal_images=" + ",".join(map(str, host_images)))
    return None

evidence = d3dmetal_problem()
problem = None
if mode == "gate":
    # Gate mode keeps its strict report/measurement verdict; only the label is
    # added, so a gate run can never be relabelled as a clean presenting boot.
    boot_class = "gate"
    problem = None
    if guest_timed_out:
        problem = (10, "guest exceeded the launcher timeout")
    elif guest_rc != 0:
        problem = (10, f"guest exited {guest_rc}")
    elif check_host and not telemetry_ok:
        problem = (15, "host telemetry missing; cannot prove d3dmetal_fallback_count=0")
    elif evidence is not None:
        problem = evidence
    elif host_bad_exit:
        problem = (14, f"host exited {host_rc}")
    elif report.get("ok") != "1":
        gate_reason = report.get("reason", "report missing or incomplete")
        problem = (12, "gate report ok=" + str(report.get("ok", "missing")) + " " + one_line(gate_reason))
    elif count != expected:
        problem = (12, f"gate measured {count} of {expected} frames")
elif pending_survivors > 0:
    boot_class = "orphan"
    problem = (13, f"{pending_survivors} child(ren) this run started are still alive")
elif guest_timed_out:
    # A window keeps presenting past the measured frame count; the launcher
    # stops the guest at GUEST_TIMEOUT. That is a clean presenting boot only
    # when presentation reached the expected frames and no GPU verdict failed.
    if not check_host:
        boot_class = "reference"
        problem = (10, "guest exceeded the launcher timeout")
    elif not presenting_mode:
        boot_class = "stalled"
        problem = (10, "guest exceeded the launcher timeout at "
                      f"{presenting_frames} of {expected} expected frames")
    elif evidence is not None:
        boot_class = "d3dmetal"
        problem = evidence
    elif not telemetry_ok:
        boot_class = "telemetry-missing"
        problem = (15, "host telemetry missing; cannot prove d3dmetal_fallback_count=0")
    elif not frames_complete or not presenting_evidence:
        boot_class = "stalled"
        problem = (10, "guest exceeded the launcher timeout at "
                      f"{presenting_frames} of {expected} expected presenting frames")
    else:
        # A daemon exit after our own guest stop is not a host failure: the
        # `--once` session sees its only client disappear (boot #43 exited 1
        # with "connection reset by peer"). host_exit is still reported.
        boot_class = "presenting-timeout"
        problem = None
elif guest_rc != 0:
    boot_class = "crash"
    problem = (10, f"guest exited {guest_rc}")
elif check_host and not telemetry_ok:
    boot_class = "telemetry-missing"
    problem = (15, "host telemetry missing; cannot prove d3dmetal_fallback_count=0")
elif evidence is not None:
    boot_class = "d3dmetal"
    problem = evidence
elif host_bad_exit:
    boot_class = "host-exit"
    problem = (14, f"host exited {host_rc}")
elif presenting_mode and not (frames_complete and presenting_evidence):
    boot_class = "stalled"
    problem = (10, "windowed guest presented "
                  f"{presenting_frames} of {expected} expected frames")
elif presenting_mode:
    boot_class = "presenting-exit"
else:
    boot_class = "headless" if check_host else "reference"

status = "PASS" if problem is None else "FAIL"
exit_code = 0 if problem is None else problem[0]
if problem is not None:
    reason = one_line(problem[1])
elif boot_class == "presenting-timeout":
    reason = ("clean presenting boot: "
              f"{presenting_frames} presenting frames (>= {expected} expected), "
              "0 crashes, 0 D3DMetal fallback/module, 0 survivors; the launcher "
              "stopped the still-presenting window at its guest timeout")
elif boot_class == "presenting-exit":
    reason = ("windowed guest presented "
              f"{presenting_frames} frames (>= {expected} expected) and exited 0")
else:
    reason = "clean"

window_value = window_size if (window == "1" and window_size) else ("none" if window != "1" else "unknown")

lines = [
    "launcher=run-title-metal",
    f"backend={backend}",
    f"status={status}",
    f"exit_code={exit_code}",
    f"reason={reason}",
    f"mode={mode}",
    f"boot_class={boot_class}",
    f"headless={0 if window == '1' else 1}",
    f"window={window_value}",
    f"host_ready_line={one_line(ready_line)}",
    f"graphics_pipeline_id={graphics_id or 'none'}",
    f"compute_pipeline_id={compute_id or 'none'}",
    f"guest_exit={guest_rc}",
    f"guest_timed_out={1 if guest_timed_out else 0}",
    f"host_exit={host_rc}",
    f"host_terminated_by_launcher={1 if host_terminated else 0}",
    f"frames={count}",
    f"frames_expected={expected}",
    f"presenting_frames={presenting_frames}",
    f"survivors_before_cleanup={pending_survivors}",
    f"p50_ms={p50:.3f}",
    f"p95_ms={p95:.3f}",
    f"p99_ms={p99:.3f}",
    f"fps={fps:.2f}",
    f"guest_frames_ok={report.get('frames_ok', 'n/a')}",
    f"guest_fence_waits={report.get('fence_waits', 'n/a')}",
    f"guest_fence_timeouts={report.get('fence_timeouts', 'n/a')}",
    f"guest_shader_psos_registered={report.get('psos_registered', 'n/a')}",
    f"guest_submits_ok={report.get('submits_ok', 'n/a')}",
    f"guest_submits_refused={report.get('submits_refused', 'n/a')}",
    f"guest_presents_ok={report.get('presents_ok', 'n/a')}",
    f"guest_presents_refused={report.get('presents_refused', 'n/a')}",
    f"guest_registration_failures={report.get('registration_failures', 'n/a')}",
    f"guest_graphics_pipeline={one_line(report.get('graphics_pipeline', 'n/a'))}",
    f"guest_mesh_pipeline={one_line(report.get('mesh_pipeline', 'n/a'))}",
    f"guest_compute_pipeline={one_line(report.get('compute_pipeline', 'n/a'))}",
    f"guest_pipeline_ids_used={one_line(report.get('pipeline_ids_used', 'n/a'))}",
    f"host_refused_submissions={telemetry.get('refused_submissions', 'n/a')}",
    f"d3dmetal_fallback_count={host_fallback if host_fallback is not None else 'n/a'}",
    f"guest_d3dmetal_fallback_count={guest_fallback if guest_fallback is not None else 'n/a'}",
    f"guest_d3dmetal_module={guest_module if guest_module is not None else 'n/a'}",
    f"d3dmetal_loaded={host_loaded if host_loaded is not None else 'n/a'}",
    f"d3dmetal_images={','.join(map(str, host_images)) if host_images else 'none'}",
    f"guest_log_d3dmetal_mentions={log_mentions}",
    f"unsupported_opcodes={unsupported_guest or 'none'}",
    f"host_unsupported_opcodes={json.dumps(unsupported_host, sort_keys=True)}",
    f"host_frames={telemetry.get('frames', 'n/a')}",
    f"host_p50_ms={telemetry.get('p50_ms', 'n/a')}",
    f"host_p95_ms={telemetry.get('p95_ms', 'n/a')}",
    f"host_p99_ms={telemetry.get('p99_ms', 'n/a')}",
    f"host_fps={telemetry.get('fps', 'n/a')}",
    f"present_checksum={telemetry.get('present_checksum', 'n/a')}",
    f"host_window_presented={telemetry.get('window_presented', 'n/a')}",
    f"host_window_drawables={telemetry.get('window_drawables', 'n/a')}",
    f"host_window_error={one_line(telemetry.get('window_error') or 'none')}",
    f"pool_status={pool_status}",
    f"abi_status={abi_status}",
    f"telemetry={telemetry_path}",
    f"guest_log={guest_log}",
]
text = "\n".join(lines) + "\n"
try:
    with open(summary_path, "w") as handle:
        handle.write(text)
except OSError as error:
    print(f"run-title-metal.sh: FAIL: cannot write summary: {error}", file=sys.stderr)
    sys.exit(15)
sys.stdout.write(text)
sys.exit(exit_code)
PY

if [ "$SUMMARY_RC" -ne 0 ]; then
    echo "run-title-metal.sh: FAIL (exit $SUMMARY_RC); summary: $SUMMARY"
    exit "$SUMMARY_RC"
fi
echo "run-title-metal.sh: PASS; summary: $SUMMARY"
exit 0
