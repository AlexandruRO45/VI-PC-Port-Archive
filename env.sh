root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "$root/run.conf" ] && source "$root/run.conf"
state=$root/local
export WINEPREFIX=$state/prefix
export WINEDEBUG=${WINEDEBUG:--all}
export WINEFSYNC=${WINEFSYNC:-1}
export GLIBC_TUNABLES=${GLIBC_TUNABLES:-glibc.pthread.rseq=0}
export VK_DRIVER_FILES=$root/deps/mesa-inst/share/vulkan/icd.d/radeon_icd.x86_64.json
export MESA_SHADER_CACHE_DIR=$state/mesa-cache
export VKD3D_SHADER_CACHE_PATH=$state/vkd3d-cache

# Auto-detect Proton (matches the tested Proton-CachyOS / GE-Proton setup) unless
# USE_SYSTEM_WINE=1 is set. Users can also set PROTON=/path/to/proton in run.conf.
PROTON_DIR=""
if [ -n "${PROTON:-}" ]; then
  if [ ! -x "$PROTON/files/bin/wine" ]; then echo "no proton at $PROTON"; exit 1; fi
  PROTON_DIR="$PROTON"
  if [ "${USE_SYSTEM_WINE:-0}" = 1 ]; then export WINEPREFIX=$state/prefix-proton; fi
elif [ "${USE_SYSTEM_WINE:-0}" != 1 ]; then
  for cand in \
    /usr/share/steam/compatibilitytools.d/proton-cachyos-slr \
    "$HOME/.local/share/Steam/compatibilitytools.d"/GE-Proton* \
    "$HOME/.local/share/Steam/steamapps/common/Proton - Experimental" \
    "$HOME/.local/share/Steam/steamapps/common"/Proton*; do
    if [ -x "$cand/files/bin/wine" ]; then
      PROTON_DIR="$cand"
      break
    fi
  done
fi

if [ -n "$PROTON_DIR" ]; then
  export PROTON_DIR
  export WINE_BIN="$PROTON_DIR/files/bin/wine"
  export WINESERVER_BIN="${PATCHED_WINESERVER:-$PROTON_DIR/files/bin/wineserver}"
  export WINE_LIB_DIR="$PROTON_DIR/files/lib/x86_64-linux-gnu"
  if [ -d "$WINE_LIB_DIR" ]; then
    export LD_LIBRARY_PATH="$WINE_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
else
  export WINE_BIN="$(command -v wine 2>/dev/null || echo wine)"
  export WINESERVER_BIN="${PATCHED_WINESERVER:-$(command -v wineserver 2>/dev/null || echo wineserver)}"
fi

win() { printf 'Z:%s' "${1//\//\\}"; }

patched() {
  git -C "$1" diff --ignore-submodules=dirty HEAD
  git -C "$1" submodule -q foreach --recursive 'git diff --ignore-submodules=dirty HEAD'
}

submodule_of() {
  local name=${2##*/}
  name=${name#*.}
  git -C "$1" submodule -q foreach --recursive 'echo "$displaypath"' | awk -F/ -v name="${name%.patch}" '$NF == name && !found { print; found = 1 }'
}

_mem_bytes() {
  local v=$1 n mult=1
  case "$v" in
    infinity|max) printf 'max'; return ;;
    *[Kk]|*[Kk][Bb]|*[Kk][Ii][Bb]) n=${v%%[Kk]*}; mult=1024 ;;
    *[Mm]|*[Mm][Bb]|*[Mm][Ii][Bb]) n=${v%%[Mm]*}; mult=$((1024*1024)) ;;
    *[Gg]|*[Gg][Bb]|*[Gg][Ii][Bb]) n=${v%%[Gg]*}; mult=$((1024*1024*1024)) ;;
    *[Tt]|*[Tt][Bb]|*[Tt][Ii][Bb]) n=${v%%[Tt]*}; mult=$((1024*1024*1024*1024)) ;;
    *) printf '%s' "$v"; return ;;
  esac
  if [[ "$n" =~ ^[0-9]+$ ]]; then
    printf '%d' $(( n * mult ))
  else
    printf '%s' "$v"
  fi
}

run_scoped() {
  local unit="" mem_high="" mem_max="" swap_max=""
  while (( $# )); do
    case "$1" in
      --unit) unit=$2; shift 2 ;;
      --mem-high) mem_high=$2; shift 2 ;;
      --mem-max) mem_max=$2; shift 2 ;;
      --swap-max) swap_max=$2; shift 2 ;;
      --) shift; break ;;
      *) break ;;
    esac
  done

  if [ -d /run/systemd/system ] && command -v systemd-run >/dev/null 2>&1 &&
     systemd-run --user --scope --collect -q -- true 2>/dev/null; then
    local sd=(systemd-run --user --scope --collect -q)
    if [ -n "$unit" ]; then sd+=(--unit "$unit"); fi
    if [ -n "$mem_high" ]; then sd+=(-p "MemoryHigh=$mem_high"); fi
    if [ -n "$mem_max" ]; then sd+=(-p "MemoryMax=$mem_max"); fi
    if [ -n "$swap_max" ]; then sd+=(-p "MemorySwapMax=$swap_max"); fi
    exec "${sd[@]}" -- "$@"
  fi

  local cg_parent=${VICTORY_CGROUP_DIR:-}
  if [ -z "$cg_parent" ] && [ -r /proc/self/cgroup ]; then
    local rel cur cand next
    rel=$(awk -F: '$1 == "0" { print $3; exit }' /proc/self/cgroup)
    cur=$rel
    while [ -n "$cur" ] && [ "$cur" != "/" ]; do
      cand="/sys/fs/cgroup$cur"
      if [ -d "$cand" ] && [ -w "$cand" ] && [ -w "$cand/cgroup.procs" ]; then
        if grep -qw memory "$cand/cgroup.subtree_control" 2>/dev/null ||
           ( [ -w "$cand/cgroup.subtree_control" ] && echo "+memory" > "$cand/cgroup.subtree_control" 2>/dev/null ); then
          cg_parent=$cand
          break
        fi
      fi
      next=${cur%/*}
      [ "$next" = "$cur" ] && break
      cur=$next
    done
  fi

  if [ -n "$cg_parent" ] && [ -d "$cg_parent" ] && [ -w "$cg_parent" ]; then
    if ! grep -qw memory "$cg_parent/cgroup.subtree_control" 2>/dev/null; then
      [ -w "$cg_parent/cgroup.subtree_control" ] && echo "+memory" > "$cg_parent/cgroup.subtree_control" 2>/dev/null || true
    fi
    if grep -qw memory "$cg_parent/cgroup.subtree_control" 2>/dev/null; then
      local cg_dir="$cg_parent/${unit:-victory-$$}"
      if mkdir "$cg_dir" 2>/dev/null; then
        if [ -w "$cg_dir/cgroup.procs" ] &&
           ( echo "$BASHPID" > "$cg_dir/cgroup.procs" ) 2>/dev/null; then
          if [ -n "$mem_high" ] && [ -w "$cg_dir/memory.high" ]; then
            _mem_bytes "$mem_high" > "$cg_dir/memory.high" 2>/dev/null || true
          fi
          if [ -n "$mem_max" ] && [ -w "$cg_dir/memory.max" ]; then
            _mem_bytes "$mem_max" > "$cg_dir/memory.max" 2>/dev/null || true
          fi
          if [ -n "$swap_max" ] && [ -w "$cg_dir/memory.swap.max" ]; then
            _mem_bytes "$swap_max" > "$cg_dir/memory.swap.max" 2>/dev/null || true
          fi
          local rc=0 child
          (
            echo "$BASHPID" > "$cg_dir/cgroup.procs"
            exec "$@"
          ) <&0 &
          child=$!
          trap 'kill -TERM "$child" 2>/dev/null || true' TERM
          trap 'kill -INT "$child" 2>/dev/null || true' INT
          while :; do
            if wait "$child"; then
              rc=0
              break
            else
              rc=$?
            fi
            kill -0 "$child" 2>/dev/null || break
          done
          rmdir "$cg_dir" 2>/dev/null || true
          exit "$rc"
        fi
        rmdir "$cg_dir" 2>/dev/null || true
      fi
    fi
  fi

  local helper=/usr/local/libexec/victory-cgroup-scope
  if [ -x "$helper" ] && command -v sudo >/dev/null 2>&1 &&
     sudo -n "$helper" check >/dev/null 2>&1; then
    local cg_unit="${unit:-victory-$$}"
    local b_high="" b_max="" b_swap=""
    [ -n "$mem_high" ] && b_high=$(_mem_bytes "$mem_high")
    [ -n "$mem_max" ] && b_max=$(_mem_bytes "$mem_max")
    [ -n "$swap_max" ] && b_swap=$(_mem_bytes "$swap_max")
    local fifo cg_fd
    fifo=$(mktemp -u "${TMPDIR:-/tmp}/victory-cg.XXXXXX")
    if mkfifo -m 600 "$fifo" 2>/dev/null; then
      exec {cg_fd}<>"$fifo"
      rm -f "$fifo"
      local rc=0 child
      (
        read -r go <&"$cg_fd" || exit 1
        exec {cg_fd}<&-
        [ "$go" = go ] || exit 1
        exec "$@"
      ) <&0 &
      child=$!
      if sudo -n "$helper" attach "$cg_unit" "$child" "$b_high" "$b_max" "$b_swap" 2>/dev/null; then
        printf 'go\n' >&"$cg_fd"
        exec {cg_fd}>&-
        trap 'kill -TERM "$child" 2>/dev/null || true' TERM
        trap 'kill -INT "$child" 2>/dev/null || true' INT
        while :; do
          if wait "$child"; then
            rc=0
            break
          else
            rc=$?
          fi
          kill -0 "$child" 2>/dev/null || break
        done
        sudo -n "$helper" cleanup "$cg_unit" >/dev/null 2>&1 || true
        exit "$rc"
      else
        printf 'stop\n' >&"$cg_fd"
        exec {cg_fd}>&-
        wait "$child" 2>/dev/null || true
      fi
    fi
  fi

  echo "note: cgroup v2 memory cap unavailable (no systemd-run, delegated cgroup, or $helper); run 'sudo $root/tools/install-cgroup-scope.sh' to enable" >&2
  exec "$@"
}
