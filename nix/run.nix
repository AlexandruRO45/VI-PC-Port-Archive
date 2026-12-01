{
  pkgs,
  exe,
  runtime,
  wine,
  wineserver,
  proton,
}:
let
  lib = pkgs.lib;

  # run.sh finds env.sh, tools/ and config/ beside itself, so the tree it reads
  # travels with the wrapper.
  tree = pkgs.runCommand "victory-xmem-tree" { } ''
    mkdir -p $out
    install -m755 ${../run.sh} $out/run.sh
    install -m644 ${../env.sh} $out/env.sh
    cp -r ${../tools} $out/tools
    cp -r ${../config} $out/config
    patchShebangs $out
  '';

  # Proton's wine is a generic ELF, and the sandbox carries no SDL3, SDL2 or
  # FreeType for winebus and win32u to dlopen.
  protonWine = pkgs.writeShellScript "victory-xmem-proton-wine" ''
    exec ${lib.getExe pkgs.steam-run-free} bash -c \
      'export LD_LIBRARY_PATH="${
        lib.makeLibraryPath (
          [
            pkgs.SDL2
            pkgs.sdl3
            pkgs.freetype
          ]
          ++ lib.optionals pkgs.stdenv.hostPlatform.isx86_64 [
            pkgs.pkgsi686Linux.freetype
            pkgs.pkgsi686Linux.sdl3
          ]
        )
      }''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; exec "$@"' \
      _ ${proton}/files/bin/wine "$@"
  '';

  wrap =
    {
      wineBin,
      wineserverBin,
      protonDir,
    }:
    pkgs.runCommand "victory-xmem-run" { nativeBuildInputs = [ pkgs.makeWrapper ]; } ''
      makeWrapper ${tree}/run.sh $out/bin/victory-xmem-run \
        --add-flags play \
        --run ${lib.escapeShellArg "set -a; . ${exe}/share/victory-xmem/settings.env; set +a"} \
        --prefix PATH : ${
          lib.makeBinPath [
            pkgs.coreutils
            pkgs.steam-run-free
            pkgs.systemd
            pkgs.util-linux
          ]
        } \
        --set EXE ${exe}/bin/victory.exe \
        --set VICTORY_DLL_DIR ${runtime}/system32 \
        --set VK_DRIVER_FILES ${runtime}/icd.d/radeon_icd.x86_64.json \
        --set VICTORY_DXC ${runtime}/dxc \
        --set VICTORY_DXIL ${runtime}/dxc/dxil.dll \
        --set VICTORY_FIDELITYFX_DIR ${runtime}/fidelityfx \
        --set USE_SYSTEM_WINE ${if protonDir == null then "1" else "0"} \
        --set WINE_BIN ${wineBin} \
        --set WINESERVER_BIN ${wineserverBin} \
        ${lib.optionalString (protonDir != null) "--set PROTON ${protonDir}"}
    '';

  wineRun = wrap {
    wineBin = "${wine}/bin/wine";
    wineserverBin = "${wineserver}/bin/wineserver";
    protonDir = null;
  };
  protonRun = wrap {
    wineBin = "${protonWine}";
    wineserverBin = "${proton}/files/bin/wineserver";
    protonDir = "${proton}";
  };
in
# `--proton` picks the stack; everything after it is run.sh's own arguments.
pkgs.writeShellApplication {
  name = "victory-xmem-run";
  text = ''
    if [ "''${1:-}" = --help ]; then
      echo "usage: victory-xmem-run [--proton] <game directory> [VAR=value...]" >&2
      exit 2
    fi
    if [ "''${1:-}" = --proton ]; then
      shift
      exec ${protonRun}/bin/victory-xmem-run "$@"
    fi
    exec ${wineRun}/bin/victory-xmem-run "$@"
  '';
}
