#!/usr/bin/env bash
# SAGA 2.0.1 · per-user Linux installation
set -euo pipefail
umask 077

source_sum=15e1f121045975b603942ed586220bbd41cf5561461d7eb0476969fbd64f00b3

usage() {
    cat <<'HELP'
Install SAGA for the current Linux user and open guided setup.
Usage: bash install.sh [--no-launch] [--source DIR] [--external-neo4j]
       bash install.sh --uninstall
       bash install.sh --check-source DIR

Re-run the latest installer to update. Close SAGA first.
  --no-launch        Install without opening the desktop
  --external-neo4j   Skip the private Java and Neo4j installation
  --source DIR       Use a matching local checkout for SAGA
  --check-source DIR Check the source checksum without installing
  --uninstall        Remove the application and keep books, graphs and settings
HELP
}

fail() {
    printf 'SAGA · %s\n' "$*" >&2
    exit 1
}

# Use the same file list for a checkout, a source distribution and GitHub's tarball.
sources=(.python-version LICENSE README.md pyproject.toml uv.lock saga)
verify_source() (
    cd -- "$1"
    [[ -d saga && -z $(find "${sources[@]}" -type l -print -quit) ]] ||
        fail "Expected an ordinary source tree without symbolic links."
    local actual
    actual=$(find "${sources[@]}" -type d -name __pycache__ -prune -o -type f -print0 |
        LC_ALL=C sort -z | xargs -0 -r sha256sum -- | sha256sum | cut -d ' ' -f1)
    [[ $actual == "$source_sum" ]] ||
        fail "Source checksum mismatch ($actual). Download the matching installer and project together."
    echo 'SAGA source verified.'
)

download() {
    local url=$1 file=$2 sum=$3
    curl -q --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
        --connect-timeout 25 --retry 3 --output "$file" "$url"
    printf '%s  %s\n' "$sum" "$file" | sha256sum --check --status ||
        fail "Download checksum mismatch for $file."
}

platform() {
    case $(uname -m) in
        x86_64)
            java_arch=x64
            glibc=2.34
            uv_sum=f68d291c75783122dad58ab77def0e13f3233f358731db5d6d7e8715603b928f
            java_sum=18f44fab9065217f3ba61d0eef8a7b5f3c3713aa7293001b0d4ac10ede3850f0 ;;
        aarch64)
            java_arch=aarch64
            glibc=2.39
            uv_sum=4bb69cf95ed13f23713bb7bc09f241896ea0c75b7c557e615a20604b82f9c403
            java_sum=52bc58323d9266538a6361a3cf8365fc1186dd9510d7f33f623681c4aabb7e72 ;;
        *) fail 'SAGA desktop needs x86-64 or ARM64 Linux.' ;;
    esac
    local version
    version=$(getconf GNU_LIBC_VERSION)
    printf '%s\n%s\n' "$glibc" "${version#glibc }" | sort -VC ||
        fail "SAGA desktop requires glibc $glibc or newer."
    for tool in curl tar sha256sum ldd; do
        command -v "$tool" >/dev/null || fail "Install $tool first."
    done
    if ((managed)); then
        command -v dpkg-deb >/dev/null || fail 'Install dpkg first, or use --external-neo4j.'
    fi
}

get_source() {
    mkdir "$stage/source"
    if [[ -n $source_path ]]; then
        tar -C "$source_path" --exclude='__pycache__' -cf - "${sources[@]}" |
            tar -xf - -C "$stage/source"
    else
        curl -q -fsSL --proto '=https' --proto-redir '=https' --retry 3 --connect-timeout 25 \
            https://codeload.github.com/Lanerra/saga/tar.gz/refs/heads/master -o "$stage/saga.tar.gz"
        tar -xzf "$stage/saga.tar.gz" -C "$stage/source" --strip-components=1 --no-same-owner
        rm -- "$stage/saga.tar.gz"
    fi
    verify_source "$stage/source"
}

install_runtime() {
    echo 'Preparing Python 3.12 and the desktop…'
    download "https://github.com/astral-sh/uv/releases/download/0.13.5/uv-$(uname -m)-unknown-linux-gnu.tar.gz" uv.tar.gz "$uv_sum"
    tar -xzf uv.tar.gz --strip-components=1 --wildcards '*/uv'
    unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
    UV_PYTHON_INSTALL_DIR="$stage/python" UV_PROJECT_ENVIRONMENT="$stage/venv" \
        ./uv sync --no-config --project "$stage/source" --managed-python --python 3.12 \
        --frozen --no-editable --no-dev --extra desktop --quiet
    rm -- uv uv.tar.gz
    mkdir runtime
    if ((managed)); then
        echo 'Preparing private story storage with Neo4j Community and Java 21…'
        download "https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.13.1%2B2/OpenJDK21U-jre_${java_arch}_linux_hotspot_21.0.13.1_2.tar.gz" java.tar.gz "$java_sum"
        mkdir runtime/java
        tar -xzf java.tar.gz --strip-components=1 -C runtime/java
        download https://debian.neo4j.com/pool/latest/n/neo4j/neo4j_2026.10.2_all.deb \
            neo4j.deb 328d02b77d8d4492caea63b48c7e5c4d176ab9a83a94894cb70ff176947015f6
        dpkg-deb -x neo4j.deb runtime/neo4j
        rm -- java.tar.gz neo4j.deb
    fi
}

check_application() {
    local dependencies
    dependencies=$(ldd venv/lib/python3.12/site-packages/PySide6/Qt/plugins/platforms/libqxcb.so)
    if [[ $dependencies == *'not found'* ]]; then
        printf '%s\n' "$dependencies" | awk '/not found/{print "Missing " $1}' >&2
        fail 'Install the missing desktop libraries and retry. See Linux prerequisites in README.md.'
    fi
    QT_QPA_PLATFORM=offscreen venv/bin/python -I - "$managed" <<'PY'
from sys import argv
from PySide6.QtWidgets import QApplication
from saga.desktop.managed import ManagedGraph, programs
from saga.desktop.profiles import Shelf
from saga.desktop.setup import Setup
from saga.desktop.theme import ICON
from saga.desktop.window import Window

app = QApplication([])
if not ICON.is_file() or not ICON.with_name("coast.svg").is_file():
    raise SystemExit("Missing desktop artwork")
if argv[1] == "1":
    programs(ManagedGraph(Shelf.local()).runtime)
PY
    venv/bin/saga --help >/dev/null
}

prepare_launcher() {
    cat >"$desktop" <<ENTRY
[Desktop Entry]
Type=Application
Name=SAGA
Comment=Plan, write and review fiction
Exec="$bin/saga-desktop"
Icon=$current/source/saga/desktop/saga.svg
Terminal=false
Categories=Office;WordProcessor;
StartupNotify=false
ENTRY
    if command -v desktop-file-validate >/dev/null; then
        desktop-file-validate "$desktop"
    fi
}

# Each public link has a fixed target. Only replace the single private 'current' link.
links() {
    local mode=$1 link target i
    for i in 0 1 2; do
        link=${launchers[i]}
        target=${targets[i]}
        if [[ -L $link && $(readlink "$link") == "$target" ]]; then
            if [[ $mode == remove ]]; then rm -- "$link"; fi
        elif [[ $mode != remove ]]; then
            [[ ! -e $link && ! -L $link ]] || fail "Keeping existing $link. Move it aside before installing."
            if [[ $mode == create ]]; then ln -s "$target" "$link"; fi
        fi
    done
}

cleanup() {
    if [[ -n $stage && ! $stage -ef $current ]]; then rm -rf -- "$stage"; fi
}

main() {
    [[ $(uname -s) == Linux ]] || fail "This installer supports Linux. On macOS, see start-mac.sh in the SAGA checkout."
    local launch=1 uninstall=0 managed=1 source_path='' old='' name
    while (( $# )); do
        case $1 in
            --no-launch) launch=0 ;;
            --external-neo4j) managed=0 ;;
            --uninstall) uninstall=1 ;;
            --source) [[ -d ${2:-} ]] || fail 'Specify a checkout directory.'; source_path=$2; shift ;;
            --check-source) [[ $# == 2 ]] || fail 'Specify a checkout directory.'; verify_source "$2"; return ;;
            -h|--help) usage; return ;;
            *) fail "Unknown option $1. See --help." ;;
        esac
        shift
    done
    local data_home=$HOME/.local/share
    if [[ ${XDG_DATA_HOME:-} == /* ]]; then data_home=$XDG_DATA_HOME; fi
    [[ $HOME == /* && $HOME != / ]] || fail 'Use an absolute home directory.'
    [[ $HOME$data_home != *['\"$%`']* && $HOME$data_home != *[[:cntrl:]]* ]] ||
        fail 'Unsupported special characters in the home or data directory.'
    local bin=$HOME/.local/bin applications=$data_home/applications data=$data_home/saga
    local app=$data/app desktop=io.github.Lanerra.SAGA.desktop
    current=$app/current
    local launchers=("$bin/saga" "$bin/saga-desktop" "$applications/$desktop")
    local targets=("$current/venv/bin/saga" "$current/venv/bin/saga-desktop" "$current/$desktop")

    mkdir -p "$data"
    [[ $(realpath "$data") == "$data" ]] || fail "Choose a direct data path without symbolic links."
    exec 8<"$data"
    flock -n 8 || fail 'Close SAGA and any running installer before trying again.'
    [[ ! -L $app ]] || fail 'Unexpected application symlink.'
    if [[ -L $current ]]; then
        name=$(readlink "$current")
        [[ $name =~ ^build\.[a-zA-Z0-9]{8}$ && ! -L $app/$name && -f $app/$name/.saga-install ]] ||
            fail "Unknown application under $app. Leaving it untouched."
        old=$app/$name
    elif [[ -e $current ]]; then
        fail "Keeping existing $current."
    fi
    if ((uninstall)); then
        links remove
        if [[ -n $old ]]; then rm -- "$current"; rm -rf -- "$old"; fi
        echo 'SAGA uninstalled. Books, graphs and settings were left in place.'
        return
    fi
    links check
    (( EUID != 0 )) || fail 'Run as the author, without sudo.'
    platform
    mkdir -p "$bin" "$applications" "$app"
    stage=$(mktemp -d "$app/build.XXXXXXXX")
    trap cleanup EXIT
    get_source
    cd "$stage"
    install_runtime
    check_application
    prepare_launcher
    touch .saga-install
    ln -s "${stage##*/}" current
    links create
    venv/bin/python -I -c 'import os,sys; os.replace("current", sys.argv[1])' "$current"
    trap - EXIT
    if [[ -n $old ]]; then rm -rf -- "$old"; fi
    exec 8<&-
    echo "SAGA 2.0.1 is ready. Open SAGA from the applications menu or run $bin/saga-desktop"
    if ((launch)) && [[ -n ${DISPLAY:-}${WAYLAND_DISPLAY:-} ]]; then
        cd "$HOME"
        exec "$bin/saga-desktop" </dev/null
    fi
}

main "$@"
