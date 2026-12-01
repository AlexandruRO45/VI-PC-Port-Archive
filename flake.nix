{
  description = "VIctory xmem: every build and runtime dependency, plus the repo's scripts wrapped as `nix run .#victory`";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      rust-overlay,
    }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        overlays = [ rust-overlay.overlays.default ];
      };
      inherit (pkgs) lib;

      # ---------------------------------------------------------------- Rust
      # Exactly what rust-toolchain.toml asks for (1.98.1 + the
      # x86_64-pc-windows-msvc std), so rustup is never needed.
      rustToolchain = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;

      # setup.sh only checks that a `rustup` command exists.
      rustupStub = pkgs.writeShellScriptBin "rustup" ''
        echo "rustup: the Rust toolchain comes from the flake (${rustToolchain.name}); nothing to do" >&2
      '';

      # --------------------------------------------- Windows cross compilers
      # MinGW-w64 for vkd3d-proton (build-win64.txt: x86_64-w64-mingw32-*).
      mingw = pkgs.pkgsCross.mingw-msvcrt-x86_64;
      mingwCC = mingw.buildPackages.gcc;
      mingwBintools = mingw.buildPackages.binutils;
      # Meson's dependency('threads') passes -pthread, which makes MinGW gcc
      # link -lpthread: winpthreads has to be on the cross wrapper's paths.
      winpthreads = mingw.windows.pthreads;
      mcfgthreads = mingw.windows.mcfgthreads;

      # clang-cl / lld-link / llvm-lib for the MSVC-target Rust build. The
      # unwrapped clang is used on purpose: the cc-wrapper would add glibc
      # flags to a Windows build. Its resource dir is an absolute store path.
      llvm = pkgs.llvmPackages;

      # ----------------------------------------------------------- Python
      # Replaces the pip venv setup.sh would create in deps/venv.
      python = pkgs.python3.withPackages (ps: [
        ps.meson
        ps.mako
        ps.pyyaml
        ps.packaging
      ]);

      # ------------------------------------------- Mesa (RADV only) libraries
      # meson setup … -Dvulkan-drivers=amd -Dplatforms=x11,wayland -Dllvm=disabled
      mesaLibs = with pkgs; [
        libdrm
        expat
        zlib
        zstd
        elfutils
        libdisplay-info
        wayland
        wayland-protocols
        wayland-scanner
        libx11
        libxcb
        libxext
        libxfixes
        libxrandr
        libxrender # Xrandr.h includes X11/extensions/Xrender.h
        libxshmfence
        libxxf86vm
        xorgproto
      ];

      # Nix wine: vanilla (no staging patches, so the patched wineserver that
      # setup.sh builds from the matching wine tag speaks the same protocol),
      # 64-bit WoW64 build with Vulkan; it also ships `widl`.
      wine = pkgs.wineWow64Packages.unstable;

      tools = [
        rustToolchain
        rustupStub
        python
        mingwCC
        mingwBintools
        llvm.clang-unwrapped
        llvm.lld
        llvm.llvm
        wine
      ]
      ++ (with pkgs; [
        # setup.sh's step_tools list
        git
        curl
        unzip
        gnutar
        xz
        ninja
        glslang
        wayland-scanner
        gnumake
        flex
        bison
        util-linux # unshare, mount
        # native toolchain for Mesa, the wineserver and cargo build scripts
        gcc
        binutils # ar, nm, strip for Meson's static libraries
        pkg-config
        # plain shell utilities the scripts use
        coreutils
        findutils
        gnugrep
        gnused
        gawk
        gzip
        which
        # verification
        vulkan-tools
      ]);

      # Host-provided things that should win when present (systemd-run must talk
      # to the host's systemd; sudo must be the host's setuid one). These go
      # at the END of PATH as fallbacks only.
      fallbacks = with pkgs; [
        systemd # systemd-run
        pulseaudio # pactl, for MUTE=1
      ];

      # Everything a natively built deps/ artifact can link against: the
      # patched libvulkan_radeon.so and wineserver get RPATHs into these.
      # Registered as a GC root in deps/, and used as a stamp so a flake update
      # (new store paths, new glibc) discards the stale native builds.
      nativeClosure = pkgs.writeText "victory-native-closure" (
        lib.concatMapStringsSep "\n" toString (
          [
            pkgs.stdenv.cc
            pkgs.stdenv.cc.libc
            wine
          ]
          ++ map lib.getLib mesaLibs
        )
      );

      pkgConfigPath = lib.concatStringsSep ":" (
        map (p: "${lib.getDev p}/lib/pkgconfig") mesaLibs
        ++ map (p: "${lib.getDev p}/share/pkgconfig") mesaLibs
        ++ map (p: "${p}/share/pkgconfig") mesaLibs
      );

      environment = ''
        export PATH=${lib.makeBinPath tools}:$PATH:${lib.makeBinPath fallbacks}
        export PKG_CONFIG_PATH=${pkgConfigPath}''${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}
        # Only the native gcc wrapper reads these. They stand in for /usr/include
        # and /usr/lib, as stdenv would set them: Mesa includes some headers
        # (X11/Xlib.h in src/x11) from targets that don't declare the dependency.
        export NIX_CFLAGS_COMPILE_${pkgs.gcc.suffixSalt}="${
          lib.concatMapStringsSep " " (p: "-isystem ${lib.getDev p}/include") mesaLibs
        } ''${NIX_CFLAGS_COMPILE_${pkgs.gcc.suffixSalt}:-}"
        export NIX_LDFLAGS_${pkgs.binutils.suffixSalt}="${
          lib.concatMapStringsSep " " (p: "-L${lib.getLib p}/lib") mesaLibs
        } ''${NIX_LDFLAGS_${pkgs.binutils.suffixSalt}:-}"
        # Only the MinGW wrapper reads these (suffixed with its target triple).
        # libstdc++'s gthr-default.h includes mcfgthread/gthr.h (mcf thread model).
        export NIX_CFLAGS_COMPILE_${mingwCC.suffixSalt}="-isystem ${lib.getDev winpthreads}/include -isystem ${lib.getDev mcfgthreads}/include ''${NIX_CFLAGS_COMPILE_${mingwCC.suffixSalt}:-}"
        export NIX_LDFLAGS_${mingwBintools.suffixSalt}="-L${lib.getLib winpthreads}/lib -L${lib.getLib mcfgthreads}/lib ''${NIX_LDFLAGS_${mingwBintools.suffixSalt}:-}"
        # Proton from a Steam library does not run outside steam-run on NixOS:
        # default to the flake's Wine unless PROTON is set explicitly.
        if [ -z "''${PROTON:-}" ]; then export USE_SYSTEM_WINE=''${USE_SYSTEM_WINE:-1}; fi
      '';

      victory = pkgs.writeShellApplication {
        name = "victory";
        # PATH is set in `environment` (prepend tools, append fallbacks).
        runtimeInputs = [ ];
        bashOptions = [
          "errexit"
          "nounset"
          "pipefail"
        ];
        text = ''
          ${environment}

          usage() {
            cat <<'EOF'
          usage: nix run .#victory -- <command> [args...]
            (run from inside your VIctory-xmem checkout, or set VICTORY_ROOT)

            setup [steps...]       ./setup.sh   (sdk dlls mesa vkd3d wine prefix victory | fsr4)
            build [cargo args...]  ./build.sh
            shaders|warm|play [VAR=value...]
                                   ./run.sh
            check                  show which Vulkan driver the run would load
            patch mesa|vkd3d|wine  tools/patch.sh
            shell                  a bash with every dependency on PATH
          EOF
          }

          find_root() {
            if [ -n "''${VICTORY_ROOT:-}" ]; then
              echo "$VICTORY_ROOT"
              return
            fi
            local d=$PWD
            while [ "$d" != / ]; do
              if [ -f "$d/.victory-root" ] && [ -x "$d/setup.sh" ]; then
                echo "$d"
                return
              fi
              d=$(dirname "$d")
            done
            echo "not inside a VIctory-xmem checkout (no .victory-root found above $PWD); cd into it or set VICTORY_ROOT" >&2
            exit 1
          }

          # Stand in for the pip venv setup.sh would create, unless the user
          # already has a real one (it carries pyvenv.cfg).
          link_venv() {
            local venv=$1/deps/venv
            if [ -f "$venv/pyvenv.cfg" ]; then return; fi
            mkdir -p "$venv/bin"
            ln -sfn ${python}/bin/python3 "$venv/bin/python3"
            ln -sfn ${python}/bin/meson "$venv/bin/meson"
          }

          # The MinGW in nixpkgs uses the mcf threading model. vkd3d-proton
          # links -static, so this normally finds nothing; if a DLL still
          # imports a threading runtime, put that runtime next to it.
          copy_thread_dlls() {
            local sys=$1/local/prefix/drive_c/windows/system32 dll dep
            [ -d "$sys" ] || return 0
            for dll in "$sys/d3d12.dll" "$sys/d3d12core.dll"; do
              [ -f "$dll" ] || continue
              for dep in $(x86_64-w64-mingw32-objdump -p "$dll" | awk '/DLL Name:/{print $3}' | grep -Ei '^lib(mcfgthread|winpthread)' || true); do
                find ${mcfgthreads} ${winpthreads} -name "$dep" -exec install -m 644 {} "$sys/" \;
              done
            done
          }

          # Native builds in deps/ hold RPATHs into this flake's store paths.
          # Keep those alive, and rebuild them when the paths change.
          pin_native() {
            local deps=$1/deps stamp=$1/deps/.nix-closure
            mkdir -p "$deps"
            if [ "$(cat "$stamp" 2>/dev/null)" != ${nativeClosure} ]; then
              if [ -e "$deps/mesa-inst" ] || [ -e "$deps/wineserver" ]; then
                echo "toolchain changed (or first run under the flake): discarding the native Mesa and wineserver builds" >&2
                echo "  rebuild them with: nix run .#victory -- setup mesa wine" >&2
                rm -rf "$deps/mesa/build" "$deps/mesa-inst" "$deps/wineserver"
              fi
              echo ${nativeClosure} > "$stamp"
            fi
            if command -v nix-store >/dev/null; then
              nix-store --add-root "$deps/.nix-gcroot" --realise ${nativeClosure} >/dev/null 2>&1 || true
            fi
          }

          cmd=''${1:-}
          if [ -z "$cmd" ] || [ "$cmd" = help ] || [ "$cmd" = --help ] || [ "$cmd" = -h ]; then
            usage
            exit 0
          fi
          shift
          root=$(find_root)
          link_venv "$root"
          pin_native "$root"

          case "$cmd" in
            setup)
              "$root/setup.sh" "$@"
              copy_thread_dlls "$root"
              ;;
            build) exec "$root/build.sh" "$@" ;;
            shaders | warm | play) exec "$root/run.sh" "$cmd" "$@" ;;
            patch) exec "$root/tools/patch.sh" "$@" ;;
            check)
              icd=$root/deps/mesa-inst/share/vulkan/icd.d/radeon_icd.x86_64.json
              if [ ! -f "$icd" ]; then echo "no patched RADV yet: nix run .#victory -- setup mesa"; exit 1; fi
              echo "manifest: $icd"
              grep library_path "$icd"
              VK_DRIVER_FILES=$icd VK_LOADER_DEBUG=driver vulkaninfo --summary 2>&1 \
                | grep -E 'libvulkan_radeon|driverName|driverInfo|deviceName' || {
                  echo "the loader found no device through this manifest: if the repo moved, rm -rf deps/mesa/build deps/mesa-inst and run setup mesa again"
                  exit 1
                }
              ;;
            shell)
              cd "$root"
              exec bash
              ;;
            *)
              usage
              exit 1
              ;;
          esac
        '';
      };
    in
    {
      packages.${system} = {
        inherit victory;
        default = victory;
      };

      apps.${system} = {
        victory = {
          type = "app";
          program = "${victory}/bin/victory";
          meta.description = "Build and run VIctory xmem from a checkout (setup, build, shaders, play, check)";
        };
        default = self.apps.${system}.victory;
      };

      devShells.${system}.default = pkgs.mkShellNoCC {
        name = "victory-xmem";
        shellHook = environment;
      };

      formatter.${system} = pkgs.nixfmt;
    };
}
