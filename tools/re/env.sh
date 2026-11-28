# Sourced by the test scripts, from the repository's root: the game and the folders they use.
# Your own paths go in tools/re/local.sh (not committed), for example:
#   VICTORY_GAME_EXE=/c/Games/<title>/<the title's exe>
#   VICTORY_LIVE_DIR=/c/Users/<you>/Desktop/victory_live
[ -f tools/re/local.sh ] && . tools/re/local.sh
GAME_WIN=$(cygpath -w "${VICTORY_GAME_EXE:-}" 2>/dev/null)
EXE_WIN=$(cygpath -w "$PWD/target/release/victory.exe")
LIVE=${VICTORY_LIVE_DIR:-$(cygpath -u "$USERPROFILE")/Desktop/victory_live}
LIVE_WIN=$(cygpath -w "$LIVE")
