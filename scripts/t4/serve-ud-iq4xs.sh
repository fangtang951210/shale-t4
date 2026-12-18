#!/usr/bin/env bash
# shale-t4 | UD-IQ4_XS one-shot launcher for NVIDIA Tesla T4 / T4G 16 GiB (sm_75).
#
# Starts the upstream Web UI / OpenAI-compatible HTTP server (terminal/serve/server.py) on top of the
# sm_75 build of strata-poly with the production flags measured in the shale-t4 reports:
#   --kv-resident 65536        (no KV ring wrap-around up to 32K context: 16K prefill 400 -> 1780 tok/s)
#   --stage-ring 1
#
# Usage:
#   ./serve-ud-iq4xs.sh                 run in the foreground (Ctrl-C stops, VRAM is released)
#   DAEMON=1 ./serve-ud-iq4xs.sh start  run as a background daemon; also: stop | status | restart | logs
#
# Required environment (no defaults on purpose -- nothing private ships in this file):
#   SHALE_BIN      path to the sm_75 build of strata-poly      e.g. /path/to/shale/build-sm75/strata-poly
#   SHALE_DIR      checkout of this repo (contains terminal/)  e.g. /path/to/shale
#   PYTHON         python that has the terminal deps (jinja2 regex psutil numpy), e.g. a venv
#   MODEL_PATH     UD-IQ4_XS trunk GGUF
#   PLE_GGUF       engram-Q8_0 PLE GGUF (required on this line)
#   DRAFT_VOCAB    bilingual draft vocab for the MTP head (Qwen4-35B-A3B draft vocab, 80512 entries)
#   TOKENIZER      tokenizer directory
#   STATE_DIR      writable dir for run config / pid / logs
# Optional environment:
#   PORT=8080 HOST=0.0.0.0   CTX=131072   KV_RESIDENT=65536 (131072: faster 32K decode, ~25% slower 2K decode)
#   CVEC=0         1 = add a control vector: CVEC_PATH=<cvec.gguf> CVEC_SCALE=1.0 CVEC_LAYERS=8,33 (projected, ~1% cost)
#   PROFILE=0      1 = pick resident experts from an expert profile: PROFILE_PATH=<file> PROFILE_RW=0
#   EAGER=0        1 = CUDA_MODULE_LOADING=EAGER (+6-7% 2K prefill; not bit-identical)
#   DFLASH2=0      1 = use the RadixArk Qwen4-35B-A3B-Dflash2 draft model instead of the built-in MTP head;
#                  DFLASH2_DIR=<dir with model.safetensors + config.json> (or a path to the .safetensors);
#                  +13% median decode on Chinese code / JSON / tables, costs 660 MiB VRAM (-500 resident experts)
#   STAGE_RING=1   0 = drop --stage-ring 1
#   API_KEY=       set to require "Authorization: Bearer <key>" (recommended when HOST is 0.0.0.0)
#   SANDBOX=0      1 = start server.py in a mount namespace with $HOME read-only (needs unshare)
set -u
NAME=ud-iq4xs

need() { eval "v=\${$1:-}"; [ -n "$v" ] || { echo "missing env: $1 ($2)" >&2; exit 2; }; }
need SHALE_BIN    "sm_75 strata-poly binary"
need SHALE_DIR    "repo checkout containing terminal/"
need PYTHON       "python with terminal deps"
need MODEL_PATH   "UD-IQ4_XS trunk GGUF"
need PLE_GGUF     "engram-Q8_0 PLE GGUF"
need DRAFT_VOCAB  "draft vocab .bin"
need TOKENIZER    "tokenizer dir"
need STATE_DIR    "writable state dir"
[ -x "$SHALE_BIN" ] || { echo "SHALE_BIN is not executable: $SHALE_BIN" >&2; exit 2; }
[ -f "$SHALE_DIR/terminal/serve/server.py" ] || { echo "no terminal/serve/server.py under SHALE_DIR: $SHALE_DIR" >&2; exit 2; }

port=${PORT:-8081}
host=${HOST:-0.0.0.0}
CTX=${CTX:-131072}
KV_RESIDENT=${KV_RESIDENT:-65536}
mkdir -p "$STATE_DIR/logs" "$STATE_DIR/runconfig/$NAME"
CFG=$STATE_DIR/runconfig/$NAME/strata-$NAME.json
PIDF=$STATE_DIR/logs/serve-$NAME.pid
OUTF=$STATE_DIR/logs/serve-$NAME.out

cmd=${1:-start}
case "$cmd" in start|stop|status|restart|logs|__fg__) ;; *) sed -n '2,30p' "$0" | cut -c1-200; exit 2 ;; esac

alive() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF" 2>/dev/null)" 2>/dev/null; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }

build_cfg() {   # writes the run config that server.py --config reads; prints its path
  DFLASH2=${DFLASH2:-0} DFLASH2_DIR=${DFLASH2_DIR:-} STATE_DIR=$STATE_DIR \
  CTX=$CTX KV_RESIDENT=$KV_RESIDENT CVEC=${CVEC:-0} PROFILE=${PROFILE:-0} STAGE_RING=${STAGE_RING:-1} \
  CVEC_PATH=${CVEC_PATH:-} CVEC_SCALE=${CVEC_SCALE:-1.0} CVEC_LAYERS=${CVEC_LAYERS:-8,33} \
  PROFILE_PATH=${PROFILE_PATH:-} PROFILE_RW=${PROFILE_RW:-0} EAGER=${EAGER:-0} \
  SHALE_DIR=$SHALE_DIR TOKENIZER=$TOKENIZER \
  BINP=$SHALE_BIN NAME=$NAME CFG=$CFG PORTCFG=$port HOSTCFG=$host \
  MODEL_PATH=$MODEL_PATH PLE_GGUF=${PLE_GGUF:-} DRAFT_VOCAB=$DRAFT_VOCAB \
  python3 -B - <<'PYEOF'
import json, os
E = os.environ
args = ["--model", E["MODEL_PATH"], "--ple-gguf", E["PLE_GGUF"], "--draft-vocab-file", E["DRAFT_VOCAB"]]
common = ["--kv", "q8_0", "--kv-resident", E["KV_RESIDENT"], "--max-context", E["CTX"], "--lookup", "3", "--window", "6",
          "--vram-pool", "--prompt-batch", "2048", "--max-new", "2048"]
user = ["--kv-resident", E["KV_RESIDENT"], "--prompt-batch", "2048", "--max-context", E["CTX"]]   # treated as user-set: server.py will not rewrite
if E["STAGE_RING"] != "0":
    args += ["--stage-ring", "1"]
    user += ["--stage-ring", "1"]
if E["CVEC"] == "1":
    if not E["CVEC_PATH"]:
        raise SystemExit("CVEC=1 needs CVEC_PATH=<cvec.gguf>")
    lo, hi = E["CVEC_LAYERS"].split(",")
    args += ["--control-vector-scaled", E["CVEC_PATH"] + ":" + E["CVEC_SCALE"],
             "--control-vector-layer-range", lo.strip(), hi.strip(), "--cvec-mode", "project", "--cvec-dir", "per-layer"]
if E["PROFILE"] == "1":
    if not E["PROFILE_PATH"]:
        raise SystemExit("PROFILE=1 needs PROFILE_PATH=<expert-profile.bin>")
    args += ["--expert-profile", E["PROFILE_PATH"]]
    if E["PROFILE_RW"] != "1":
        args += ["--expert-profile-read-only"]
# Tuning measured on a T4G 16 GiB at 70 W (see README-T4.md).
env = {"STRATA_PF_I8MMA_TURING": "1", "STRATA_Q8_V70": "1", "STRATA_GDN_MMA_TURING": "1", "STRATA_DECODE_GRAPH_SM75": "1",
       "STRATA_DECODE_KERNELS_SM75": "1", "STRATA_DECODE_P3_SM75": "1", "STRATA_LMHEAD_PRUNE_SM75": "0", "STRATA_PF_SM75_COMPACT": "1",
       "STRATA_DECODE_V02_SM75": "1", "STRATA_UVA_QSA": "1", "STRATA_SPEC_REJECT": "1", "STRATA_TAIL_GRAPH": "1", "STRATA_Q6K_IMMA_ALLM": "1",
       "STRATA_DENSE_SPLITK4": "1", "STRATA_QSA_INDEX_OPT": "1", "STRATA_DENSE_V05": "1", "STRATA_GR_V05": "15", "STRATA_GDN_V05": "1",
       "STRATA_D4_V05": "15", "STRATA_MOE_V05": "1", "STRATA_D6B_V05": "7", "STRATA_GPU_PENALTY_V05": "1", "STRATA_PF_LONGCTX_V06": "3",
       "STRATA_MOE_CTA_V06": "1", "STRATA_PF_512K_V06": "1", "STRATA_DHQ4_FINALIZE_FAST": "1", "STRATA_DECODE_BUBBLE_V06": "15",
       "STRATA_DEC_512K_V06": "3", "STRATA_BF16_GEMV_V06": "3"}
if os.environ.get("EAGER") == "1":
    env["CUDA_MODULE_LOADING"] = "EAGER"
drafting = None
if E["DFLASH2"] not in ("0", "", "no"):
    d = E["DFLASH2_DIR"] if E["DFLASH2"] in ("1", "yes") else E["DFLASH2"]
    draft_file = d if d.endswith(".safetensors") else os.path.join(d, "model.safetensors")
    if not (os.path.isfile(draft_file) and os.path.isfile(os.path.join(os.path.dirname(draft_file), "config.json"))):
        raise SystemExit(f"DFLASH2: {draft_file} or config.json next to it not found")
    args += ["--draft-model", draft_file]
    drafting = "dflash2"
cfg = {"exe": E["BINP"], "args": args + common, "cwd": E["SHALE_DIR"],
       "tokenizer": E["TOKENIZER"],
       "model_name": "qwen4-35b-a3b-ud-iq4xs-t4", "display_name": "Qwen4-35B-A3B UD-IQ4_XS (shale-t4, T4/T4G 16 GiB)",
       "arch": "qwen4exp", "log": os.path.join(E["STATE_DIR"], "logs", "serve-" + E["NAME"] + "-engine.log"),
       "env": env, "host": E["HOSTCFG"], "port": int(E["PORTCFG"]), "user_args": user, "draft_costs": False,
       "fit_max_tokens": True}
if drafting:
    cfg["drafting"] = drafting
else:
    cfg["mtp"] = True
tmp = E["CFG"] + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=1)
os.replace(tmp, E["CFG"])
print(E["CFG"])
PYEOF
}

launch() {
  local cfg home
  cfg=$(build_cfg) || return 1
  cd "$SHALE_DIR/terminal" || return 1
  home=$STATE_DIR/home
  mkdir -p "$home"
  local sb=()
  if [ "${SANDBOX:-0}" = "1" ]; then
    # mount namespace: the real home read-only, all state under $STATE_DIR/home
    # (a Landlock sandbox does not work: CUDA cannot create a context under it)
    sb=(unshare -Urm bash -c 'chown -R 0:0 "$1" "$2" 2>/dev/null; mount --make-rprivate /; mount --rbind "$3" "$3";
        mount -o remount,bind,ro "$3"; shift 3; exec "$@"' bash "$home" "$STATE_DIR/logs" "$HOME" --)
  fi
  local keyargs=(--no-api-key)
  [ -z "${API_KEY:-}" ] || keyargs=(--api-key "$API_KEY")
  "${sb[@]}" env HOME="$home" XDG_STATE_HOME="$home/.local/state" XDG_CACHE_HOME="$home/.cache" \
      XDG_CONFIG_HOME="$home/.config" XDG_DATA_HOME="$home/.local/share" XDG_RUNTIME_DIR=/tmp \
      STRATA_NO_PRESET=1 PYTHONDONTWRITEBYTECODE=1 \
      "$PYTHON" -B serve/server.py --engine strata --config "$cfg" --host "$host" --port "$port" --offline "${keyargs[@]}"
}

do_start() {
  if alive; then echo "already running (PID $(cat "$PIDF")): $NAME; run stop first"; exit 3; fi
  if [ "$(gpu_used)" -gt 64 ]; then
    echo "another process holds VRAM ($(gpu_used) MiB); stop it first:" >&2
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >&2
    exit 3
  fi
  if [ -z "${DAEMON:-}" ]; then
    echo "== $NAME in the foreground: http://${host}:${port}/ (Ctrl-C stops)"
    launch
    rc=$?
    echo "== stopped (rc=$rc), VRAM $(gpu_used) MiB"
    exit $rc
  fi
  echo "== $NAME daemon -> $OUTF"
  setsid nohup "$0" __fg__ > "$OUTF" 2>&1 &   # own process group so stop reaches the whole tree
  echo $! > "$PIDF"
  local t0=$(date +%s) ok=""
  while [ $(( $(date +%s) - t0 )) -lt ${READY_TIMEOUT:-600} ]; do
    if ! kill -0 "$(cat "$PIDF")" 2>/dev/null; then
      echo "start failed: process exited. last output:" >&2; tail -15 "$OUTF" >&2; rm -f "$PIDF"; exit 1
    fi
    if curl -s -m 3 "http://127.0.0.1:${port}/health" 2>/dev/null | grep -q '"loaded": *true'; then ok=1; break; fi
    sleep 2
  done
  [ -n "$ok" ] || { echo "not ready after ${READY_TIMEOUT:-600} s, still running; see: $0 logs"; exit 1; }
  echo "ready ($(( $(date +%s) - t0 )) s). Web UI: http://<YOUR_HOST_IP>:${port}/   stop: $0 stop   logs: $0 logs"
}

do_stop() {
  if ! alive; then rm -f "$PIDF"; echo "$NAME is not running; VRAM $(gpu_used) MiB"; return 0; fi
  local pid; pid=$(cat "$PIDF")
  echo "stopping $NAME (PID $pid)..."
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
  local t0=$(date +%s)
  while kill -0 "$pid" 2>/dev/null && [ $(( $(date +%s) - t0 )) -lt 150 ]; do sleep 1; done
  if kill -0 "$pid" 2>/dev/null; then echo "still alive after 150 s: kill -9 $pid"; kill -9 "$pid" 2>/dev/null; sleep 3; fi
  rm -f "$PIDF"
  local t1=$(date +%s)
  while [ "$(gpu_used)" -gt 0 ] && [ $(( $(date +%s) - t1 )) -lt 60 ]; do sleep 2; done
  echo "stopped: VRAM $(gpu_used) MiB"
}

do_status() {
  if alive; then echo "$NAME running (PID $(cat "$PIDF"))"; else echo "$NAME not running"; fi
  echo "VRAM: $(gpu_used) MiB"
  curl -s -m 5 "http://127.0.0.1:${port}/health" 2>/dev/null | cut -c1-400
  echo
}

case "$cmd" in
  __fg__) launch ;;
  start) do_start ;;
  stop) do_stop ;;
  restart) do_stop; do_start ;;
  status) do_status ;;
  logs) exec tail -n 40 -f "$OUTF" ;;
esac
