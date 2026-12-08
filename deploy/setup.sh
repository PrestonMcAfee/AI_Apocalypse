#!/usr/bin/env bash
# One-time (and re-runnable) setup on Ubuntu. Run from anywhere as the user
# who will own the job (not root); it calls sudo only to install the
# systemd units.
#
#   bash deploy/setup.sh               Python env + first render + install timers
#   bash deploy/setup.sh --no-timers   same, but don't install/enable systemd units
#
# Do not "source" this script: it would run inside your terminal session.

# Refuse to be sourced (an error would otherwise close the terminal)
if [ -n "${BASH_SOURCE[0]:-}" ] && [ "${BASH_SOURCE[0]}" != "$0" ]; then
    echo "Run this with:  bash deploy/setup.sh   (not 'source')" >&2
    return 1
fi
set -euo pipefail
trap 'echo; echo "setup.sh stopped at line $LINENO: $BASH_COMMAND" >&2' ERR

PY_SERIES="${PY_SERIES:-3.11}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$DIR/build_site.py" ] || { echo "Can't find build_site.py in $DIR" >&2; exit 1; }
RUN_USER="$(id -un)"
cd "$DIR"

if [ "$RUN_USER" = "root" ]; then
    echo "Run this as the regular user who should own the job, not root." >&2
    exit 1
fi

# --- Python via pyenv ---------------------------------------------------------
if ! command -v pyenv >/dev/null 2>&1; then
    export PYENV_ROOT="${PYENV_ROOT:-$HOME/.pyenv}"
    export PATH="$PYENV_ROOT/bin:$PATH"
fi
command -v pyenv >/dev/null 2>&1 || { echo "pyenv not found on PATH" >&2; exit 1; }

# Libraries pyenv needs to compile a complete Python
BUILD_DEPS="build-essential libssl-dev zlib1g-dev libbz2-dev libreadline-dev
libsqlite3-dev libncursesw5-dev xz-utils tk-dev libxml2-dev libxmlsec1-dev
libffi-dev liblzma-dev"
MISSING=""
for pkg in $BUILD_DEPS; do
    dpkg -s "$pkg" >/dev/null 2>&1 || MISSING="$MISSING $pkg"
done

PY_VERSION="$(pyenv latest "$PY_SERIES" 2>/dev/null || true)"
if [ -z "$PY_VERSION" ]; then
    if [ -n "$MISSING" ]; then
        echo "Installing build libraries Python needs:$MISSING"
        # shellcheck disable=SC2086
        sudo apt-get install -y $MISSING
    fi
    echo "Installing Python $PY_SERIES with pyenv (several minutes)..."
    pyenv install "$PY_SERIES"
    PY_VERSION="$(pyenv latest "$PY_SERIES")"
fi
PYTHON="$(pyenv root)/versions/$PY_VERSION/bin/python"
echo "Using Python $PY_VERSION"

# A Python compiled without these libraries installs "successfully" but breaks later
if ! "$PYTHON" -c "import ssl, sqlite3, ctypes, bz2, lzma, zlib" 2>/dev/null; then
    echo >&2
    echo "Python $PY_VERSION was built without some standard modules (missing libraries:${MISSING:- unknown})." >&2
    echo "Fix with:" >&2
    [ -n "$MISSING" ] && echo "  sudo apt-get install -y$MISSING" >&2
    echo "  pyenv uninstall -f $PY_VERSION" >&2
    echo "  rm -rf $DIR/.venv" >&2
    echo "  bash deploy/setup.sh" >&2
    exit 1
fi

if [ ! -x .venv/bin/python ]; then
    "$PYTHON" -m venv .venv
fi
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -r requirements.txt
echo "Virtual environment ready: $DIR/.venv"

# --- First render from the saved data (no network needed) ---------------------
# site/ must exist and belong to this user before nginx mounts it (if Docker
# creates it first, it is owned by root and the job can't write to it)
mkdir -p site
if [ ! -w site ] || [ -n "$(find site -maxdepth 1 ! -user "$RUN_USER" -print -quit)" ]; then
    echo "$DIR/site is not writable by $RUN_USER (probably created by Docker or sudo)." >&2
    echo "Fix with:  sudo chown -R $RUN_USER:$RUN_USER $DIR/site   then rerun this script." >&2
    exit 1
fi
.venv/bin/python build_site.py --render-only
echo "Site files are in $DIR/site/"

# --- systemd timers -----------------------------------------------------------
if [ "${1:-}" = "--no-timers" ]; then
    echo "Skipping systemd setup (--no-timers)."
    exit 0
fi

for unit in ai-apocalypse.service ai-apocalypse.timer \
            ai-apocalypse-backfill.service ai-apocalypse-backfill.timer; do
    sed -e "s|@DIR@|$DIR|g" -e "s|@USER@|$RUN_USER|g" "deploy/$unit" \
        | sudo tee "/etc/systemd/system/$unit" >/dev/null
done
sudo systemctl daemon-reload
sudo systemctl enable --now ai-apocalypse.timer
# The recalibration timer only matters if its dates are still ahead
if [ "$(date -u +%Y%m%d)" -le 20261208 ]; then
    sudo systemctl enable --now ai-apocalypse-backfill.timer
fi

echo
systemctl list-timers 'ai-apocalypse*' --no-pager
echo
echo "Done. Next: docker compose -f deploy/docker-compose.yml up -d"
