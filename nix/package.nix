# `nix build` builds the layer for Windows with nixpkgs' mingw toolchain: no Microsoft SDK, no rustup. `build.sh` builds the same code with MSVC instead; only the C runtime differs.
{
  lib,
  stdenv,
  rustPlatform,

  settings ? { },

  # The cross set carries the mingw runtime that libgcc's emulated TLS calls into; nothing native can build this package.
  windows,
}:

let
  effective = lib.filterAttrs (_: value: value != null) settings;

  toEnv =
    name: value:
    let
      text = if builtins.isBool value then (if value then "1" else "0") else toString value;
    in
    "${name}=${lib.escapeShellArg text}";

  settingsFile = builtins.toFile "victory-xmem-settings.env" (
    lib.concatStringsSep "\n" (lib.mapAttrsToList toEnv effective) + "\n"
  );
in
rustPlatform.buildRustPackage (finalAttrs: {
  pname = "victory-xmem";

  version = (lib.importTOML ../Cargo.toml).workspace.package.version;

  __structuredAttrs = true;

  # Not deps/: setup.sh puts Mesa, vkd3d and dxc there.
  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [
      ../Cargo.toml
      ../Cargo.lock
      ../apps
      ../crates
      ../xtask
      ../config
      ../rust-toolchain.toml
    ];
  };

  # The lock has no git dependencies, so the sources come straight from it and there is no hash to keep in step.
  cargoDeps = rustPlatform.importCargoLock {
    lockFile = ../Cargo.lock;
  };

  cargoBuildFlags = [
    "-p"
    "victory"
  ];

  # build.sh's baseline, which the shader translator's fast paths assume.
  RUSTFLAGS = "-C target-cpu=x86-64-v3" + " -Clink-arg=-lmcfgthread";

  # mingw emulates TLS in libgcc, whose shims call mcfgthread; the exe imports its DLL at start-up.
  buildInputs = [ windows.mcfgthreads ];

  postInstall = ''
    install -Dm644 ${settingsFile} $out/share/victory-xmem/settings.env
    install -Dm644 ${windows.mcfgthreads}/bin/libmcfgthread-2.dll $out/bin/
  '';

  doCheck = false;

  meta = {
    description = "Compatibility layer that runs Xbox Series executables on a PC";
    homepage = "https://github.com/lobomfz/VIctory-xmem";
    license = lib.licenses.gpl3Plus;
    platforms = [ "x86_64-windows" ];
    mainProgram = "victory.exe";
    maintainers = [ ];
  };
})
