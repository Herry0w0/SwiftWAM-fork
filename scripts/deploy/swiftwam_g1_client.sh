#!/usr/bin/env bash
# One-click Galbot G1 real-robot inference client launcher for SwiftWAM (deploy.galbot_g1.client).
#
# Automatically injects GalbotSDK (/data/galbot/lib), selects the robot Python environment,
# and optionally manages an SSH port-forwarding tunnel (reusing scripts/deploy/.env or
# fallback /home/galbot/jiangxirui/Sana-fork/scripts/deploy/.env; accepts both SWIFTWAM_SSH_*
# and SANA_SSH_* variables).
#
# Usage (on the Galbot G1 robot host):
#   # 1. Dry-run verification (real cameras/joints/TF/F/T -> remote SwiftWAM server; zero actuation):
#   bash scripts/deploy/swiftwam_g1_client.sh --dry-run
#
#   # 2. Live execution (default: move_the_packages_apart):
#   bash scripts/deploy/swiftwam_g1_client.sh
#
#   # 3. Direct LAN mode (without SSH tunnel):
#   bash scripts/deploy/swiftwam_g1_client.sh --host <GPU_IP> --port 8000 --dry-run

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Load private SSH settings without overriding caller env vars.
# Priority: SWIFTWAM_ENV_FILE -> local scripts/deploy/.env -> existing Sana-fork scripts/deploy/.env
ENV_FILE=""
if [ -n "${SWIFTWAM_ENV_FILE:-}" ] && [ -f "${SWIFTWAM_ENV_FILE}" ]; then
    ENV_FILE="${SWIFTWAM_ENV_FILE}"
elif [ -f "${SCRIPT_DIR}/.env" ]; then
    ENV_FILE="${SCRIPT_DIR}/.env"
elif [ -f "/home/galbot/jiangxirui/Sana-fork/scripts/deploy/.env" ]; then
    ENV_FILE="/home/galbot/jiangxirui/Sana-fork/scripts/deploy/.env"
fi

if [ -n "${ENV_FILE}" ]; then
    while IFS= read -r line || [ -n "${line}" ]; do
        line="${line%$'\r'}"
        case "${line}" in
            ''|\#*) continue ;;
        esac
        line="${line#export }"
        key="${line%%=*}"
        val="${line#*=}"
        key="${key#"${key%%[![:space:]]*}"}"
        key="${key%"${key##*[![:space:]]}"}"
        if [ -z "${key}" ] || [ "${key}" = "${line}" ]; then
            continue
        fi
        if [[ "${val}" =~ ^\'(.*)\'$ ]] || [[ "${val}" =~ ^\"(.*)\"$ ]]; then
            val="${BASH_REMATCH[1]}"
        fi
        if [ -z "${!key+x}" ]; then
            export "${key}=${val}"
        fi
    done < "${ENV_FILE}"
fi

# Allow either SWIFTWAM_SSH_* or SANA_SSH_* variable names.
SSH_TUNNEL="${SWIFTWAM_SSH_TUNNEL:-${SANA_SSH_TUNNEL:-auto}}"
SSH_HOST="${SWIFTWAM_SSH_HOST:-${SANA_SSH_HOST:-}}"
SSH_PORT="${SWIFTWAM_SSH_PORT:-${SANA_SSH_PORT:-22}}"
SSH_USER="${SWIFTWAM_SSH_USER:-${SANA_SSH_USER:-${USER:-}}}"
SSH_PASSWORD="${SWIFTWAM_SSH_PASSWORD:-${SANA_SSH_PASSWORD:-}}"
SSH_KEY="${SWIFTWAM_SSH_KEY:-${SANA_SSH_KEY:-}}"
SSH_CONNECT_TIMEOUT="${SWIFTWAM_SSH_CONNECT_TIMEOUT:-${SANA_SSH_CONNECT_TIMEOUT:-15}}"
SSH_CIPHER="${SWIFTWAM_SSH_CIPHER:-${SANA_SSH_CIPHER:-aes128-gcm@openssh.com}}"
SHUTDOWN_TIMEOUT="${SWIFTWAM_SHUTDOWN_TIMEOUT:-${SANA_SHUTDOWN_TIMEOUT:-10}}"

GALBOT_LIB="${GALBOT_LIB:-/data/galbot/lib}"
PYTHON_BIN="${GALBOT_PYTHON:-/home/galbot/miniforge3/envs/flash_pyrt311/bin/python}"
if [ ! -x "${PYTHON_BIN}" ]; then
    PYTHON_BIN="$(command -v python3)"
fi

IS_HELP=0
HAS_HOST_ARG=0
HAS_PORT_ARG=0
CLI_HOST=""
CLI_PORT=""
PREV_FLAG=""
for arg in "$@"; do
    case "${arg}" in
        -h|--help) IS_HELP=1 ;;
        --host) HAS_HOST_ARG=1 ;;
        --host=*)
            HAS_HOST_ARG=1
            CLI_HOST="${arg#--host=}"
            ;;
        --port) HAS_PORT_ARG=1 ;;
        --port=*)
            HAS_PORT_ARG=1
            CLI_PORT="${arg#--port=}"
            ;;
    esac
    if [ "${PREV_FLAG}" = "--host" ]; then
        CLI_HOST="${arg}"
    elif [ "${PREV_FLAG}" = "--port" ]; then
        CLI_PORT="${arg}"
    fi
    PREV_FLAG="${arg}"
done

ENABLE_TUNNEL=0
if [ "${IS_HELP}" -eq 0 ]; then
    case "${SSH_TUNNEL}" in
        1|true|yes|on|TRUE|YES|ON) ENABLE_TUNNEL=1 ;;
        0|false|no|off|FALSE|NO|OFF) ENABLE_TUNNEL=0 ;;
        auto|AUTO)
            if [ "${HAS_HOST_ARG}" -eq 1 ] && [ "${CLI_HOST}" != "127.0.0.1" ] && [ "${CLI_HOST}" != "localhost" ]; then
                ENABLE_TUNNEL=0
            elif [ -n "${SSH_PASSWORD}" ] || [ -n "${SSH_KEY}" ] || [ -n "${SSH_HOST}" ]; then
                ENABLE_TUNNEL=1
            fi
            ;;
        *)
            echo "[ERROR] Invalid SSH_TUNNEL=${SSH_TUNNEL} (expected auto, 1, or 0)" >&2
            exit 2
            ;;
    esac
fi

if [ "${ENABLE_TUNNEL}" -eq 0 ]; then
    exec env \
        LD_LIBRARY_PATH="${GALBOT_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
        PYTHONPATH="${REPO_ROOT}:${GALBOT_LIB}${PYTHONPATH:+:${PYTHONPATH}}" \
        "${PYTHON_BIN}" -m deploy.galbot_g1.client "$@"
fi

LOCAL_PORT="${SWIFTWAM_LOCAL_PORT:-${SANA_LOCAL_PORT:-${CLI_PORT:-8000}}}"
REMOTE_PORT="${SWIFTWAM_REMOTE_PORT:-${SANA_REMOTE_PORT:-8000}}"

if [ -z "${SSH_HOST}" ] || [ -z "${SSH_USER}" ]; then
    echo "[ERROR] SSH tunnel enabled, but SSH_HOST or SSH_USER is empty. Configure scripts/deploy/.env or pass --host <IP>." >&2
    exit 2
fi

TUNNEL_PID=""
CLIENT_PID=""
ASKPASS_SCRIPT=""
SSH_LOG_FILE=""
CLEANED_UP=0
SIGNAL_COUNT=0

cleanup() {
    if [ "${CLEANED_UP}" -eq 1 ]; then
        return 0
    fi
    CLEANED_UP=1
    [ -n "${ASKPASS_SCRIPT}" ] && [ -f "${ASKPASS_SCRIPT}" ] && rm -f "${ASKPASS_SCRIPT}"
    [ -n "${SSH_LOG_FILE}" ] && [ -f "${SSH_LOG_FILE}" ] && rm -f "${SSH_LOG_FILE}"

    if [ -n "${TUNNEL_PID}" ] && kill -0 "${TUNNEL_PID}" 2>/dev/null; then
        echo "[SSH Tunnel] Closing tunnel (pid=${TUNNEL_PID}, 127.0.0.1:${LOCAL_PORT} -> ${SSH_HOST}:${REMOTE_PORT})..." >&2
        kill -TERM -- "-${TUNNEL_PID}" 2>/dev/null || kill -TERM "${TUNNEL_PID}" 2>/dev/null || true
        for _ in $(seq 1 20); do
            kill -0 "${TUNNEL_PID}" 2>/dev/null || break
            sleep 0.1
        done
        if kill -0 "${TUNNEL_PID}" 2>/dev/null; then
            kill -KILL -- "-${TUNNEL_PID}" 2>/dev/null || kill -KILL "${TUNNEL_PID}" 2>/dev/null || true
        fi
        wait "${TUNNEL_PID}" 2>/dev/null || true
        echo "[SSH Tunnel] Tunnel closed." >&2
    fi
}

on_signal() {
    local sig="$1"
    local code="$2"
    SIGNAL_COUNT=$((SIGNAL_COUNT + 1))
    if [ -n "${CLIENT_PID}" ] && kill -0 "${CLIENT_PID}" 2>/dev/null; then
        if [ "${SIGNAL_COUNT}" -ge 2 ]; then
            echo "[Launcher] Second interrupt received; force-stopping client (pid=${CLIENT_PID})..." >&2
            kill -KILL "${CLIENT_PID}" 2>/dev/null || true
            wait "${CLIENT_PID}" 2>/dev/null || true
        else
            kill "-${sig}" "${CLIENT_PID}" 2>/dev/null || true
            local ticks=$(( SHUTDOWN_TIMEOUT * 10 ))
            local i=0
            while [ "${i}" -lt "${ticks}" ] && kill -0 "${CLIENT_PID}" 2>/dev/null; do
                sleep 0.1
                i=$((i + 1))
            done
            if kill -0 "${CLIENT_PID}" 2>/dev/null; then
                kill -TERM "${CLIENT_PID}" 2>/dev/null || true
                for _ in $(seq 1 20); do
                    kill -0 "${CLIENT_PID}" 2>/dev/null || break
                    sleep 0.1
                done
            fi
            kill -0 "${CLIENT_PID}" 2>/dev/null && kill -KILL "${CLIENT_PID}" 2>/dev/null || true
            wait "${CLIENT_PID}" 2>/dev/null || true
        fi
    fi
    cleanup
    exit "${code}"
}

trap cleanup EXIT
trap 'on_signal INT 130' INT
trap 'on_signal TERM 143' TERM
trap 'on_signal HUP 129' HUP

port_is_listening() {
    local port="$1"
    if command -v ss >/dev/null 2>&1; then
        ss -H -tln "sport = :${port}" 2>/dev/null | grep -qE "(127\.0\.0\.1|0\.0\.0\.0|\*|\[::1?\]):${port}\b"
    else
        "${PYTHON_BIN}" -c "import socket, sys; s = socket.socket(); s.settimeout(0.2); rc = s.connect_ex(('127.0.0.1', int(sys.argv[1]))); s.close(); sys.exit(0 if rc == 0 else 1)" "${port}"
    fi
}

if port_is_listening "${LOCAL_PORT}"; then
    echo "[ERROR] Local port 127.0.0.1:${LOCAL_PORT} is already in use. Stop the existing process or set SWIFTWAM_LOCAL_PORT=<free_port>." >&2
    exit 1
fi

SSH_OPTS=(
    -N -4
    -p "${SSH_PORT}"
    -c "${SSH_CIPHER}"
    -o Compression=no
    -o IPQoS=lowdelay
    -o ExitOnForwardFailure=yes
    -o ServerAliveInterval=15
    -o ServerAliveCountMax=3
    -o TCPKeepAlive=yes
    -o StrictHostKeyChecking=accept-new
    -o ConnectTimeout="${SSH_CONNECT_TIMEOUT}"
    -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}"
)

if [ -n "${SSH_KEY}" ]; then
    if [ ! -f "${SSH_KEY}" ]; then
        echo "[ERROR] SSH key file not found: ${SSH_KEY}" >&2
        exit 1
    fi
    SSH_OPTS+=(-i "${SSH_KEY}" -o IdentitiesOnly=yes)
    [ -z "${SSH_PASSWORD}" ] && SSH_OPTS+=(-o BatchMode=yes)
elif [ -n "${SSH_PASSWORD}" ]; then
    SSH_OPTS+=(
        -o PubkeyAuthentication=no
        -o PreferredAuthentications=password,keyboard-interactive
        -o NumberOfPasswordPrompts=1
    )
else
    SSH_OPTS+=(-o BatchMode=yes)
fi

SSH_LOG_FILE="$(mktemp /tmp/swiftwam_ssh_tunnel.XXXXXX.log)"
chmod 600 "${SSH_LOG_FILE}"

echo "[SSH Tunnel] Connecting ${SSH_USER}@${SSH_HOST}:${SSH_PORT} (127.0.0.1:${LOCAL_PORT} -> 127.0.0.1:${REMOTE_PORT})..." >&2

if [ -n "${SSH_PASSWORD}" ]; then
    ASKPASS_SCRIPT="$(mktemp /tmp/swiftwam_ssh_askpass.XXXXXX)"
    chmod 700 "${ASKPASS_SCRIPT}"
    cat > "${ASKPASS_SCRIPT}" <<'EOF'
#!/bin/sh
printf '%s\n' "${SWIFTWAM_ASKPASS_SECRET}"
EOF
    setsid env \
        DISPLAY="none:0" \
        SSH_ASKPASS="${ASKPASS_SCRIPT}" \
        SSH_ASKPASS_REQUIRE="force" \
        SWIFTWAM_ASKPASS_SECRET="${SSH_PASSWORD}" \
        ssh "${SSH_OPTS[@]}" "${SSH_USER}@${SSH_HOST}" \
        </dev/null >"${SSH_LOG_FILE}" 2>&1 &
    TUNNEL_PID=$!
else
    setsid ssh "${SSH_OPTS[@]}" "${SSH_USER}@${SSH_HOST}" \
        </dev/null >"${SSH_LOG_FILE}" 2>&1 &
    TUNNEL_PID=$!
fi

DEADLINE=$(( $(date +%s) + SSH_CONNECT_TIMEOUT ))
READY=0
while [ "$(date +%s)" -le "${DEADLINE}" ]; do
    if ! kill -0 "${TUNNEL_PID}" 2>/dev/null; then
        echo "[ERROR] SSH tunnel exited unexpectedly during startup:" >&2
        cat "${SSH_LOG_FILE}" >&2 || true
        TUNNEL_PID=""
        exit 1
    fi
    if port_is_listening "${LOCAL_PORT}"; then
        READY=1
        break
    fi
    sleep 0.1
done

[ -n "${ASKPASS_SCRIPT}" ] && [ -f "${ASKPASS_SCRIPT}" ] && rm -f "${ASKPASS_SCRIPT}" && ASKPASS_SCRIPT=""

if [ "${READY}" -ne 1 ]; then
    echo "[ERROR] Timed out waiting ${SSH_CONNECT_TIMEOUT}s for SSH tunnel on 127.0.0.1:${LOCAL_PORT}." >&2
    cat "${SSH_LOG_FILE}" >&2 || true
    exit 1
fi

echo "[SSH Tunnel] Ready on 127.0.0.1:${LOCAL_PORT} (pid=${TUNNEL_PID})." >&2

EXTRA_ARGS=()
[ "${HAS_HOST_ARG}" -eq 0 ] && EXTRA_ARGS+=(--host 127.0.0.1)
[ "${HAS_PORT_ARG}" -eq 0 ] && EXTRA_ARGS+=(--port "${LOCAL_PORT}")

env \
    LD_LIBRARY_PATH="${GALBOT_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    PYTHONPATH="${REPO_ROOT}:${GALBOT_LIB}${PYTHONPATH:+:${PYTHONPATH}}" \
    "${PYTHON_BIN}" -m deploy.galbot_g1.client "${EXTRA_ARGS[@]}" "$@" <&0 &
CLIENT_PID=$!

CLIENT_RC=0
wait "${CLIENT_PID}" || CLIENT_RC=$?
CLIENT_PID=""
exit "${CLIENT_RC}"
