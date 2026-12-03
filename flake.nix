{
  description = "VIctory-xmem: run Xbox Series titles on a PC";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  inputs.treefmt-nix = {
    url = "github:numtide/treefmt-nix";
    inputs.nixpkgs.follows = "nixpkgs";
  };

  outputs =
    {
      self,
      nixpkgs,
      treefmt-nix,
    }:
    let
      pkgs = nixpkgs.legacyPackages.x86_64-linux;
      treefmt = treefmt-nix.lib.evalModule pkgs {
        programs.nixfmt.enable = true;
      };
      exe = pkgs.pkgsCross.mingw-msvcrt-x86_64.callPackage ./nix/package.nix { };
      runtime = pkgs.callPackage ./nix/runtime.nix { };
      # nixpkgs ships GE-Proton 11-14; 11-16 is the stack the Linux runs are
      # tested on, and its wineserver carries the view-tree patch (0078).
      geProton = "GE-Proton11-16";
      wine = pkgs.wine64Packages.full.overrideAttrs (old: {
        version = "11.22";
        src = pkgs.fetchurl {
          url = "https://dl.winehq.org/wine/source/11.x/wine-11.22.tar.xz";
          hash = "sha256-8XLpwb5z6GIFferh8OA86VkZmGxd+KGOHAgpw0hjye4=";
        };
        # nixpkgs adds this one for releases before 11.1; 11.22 already has it.
        patches = builtins.filter (
          p: builtins.match ".*add-dll-accept-device-paths.*" (toString p) == null
        ) old.patches;
      });
      proton-ge = pkgs.proton-ge-bin.overrideAttrs (_: {
        version = geProton;
        src = pkgs.fetchzip {
          url = "https://github.com/GloriousEggroll/proton-ge-custom/releases/download/${geProton}/${geProton}-x86_64.tar.gz";
          hash = "sha256-AIv3wdmorDzC0usW8A2slIDKfGvUGHWm1w0TmFEudWo=";
        };
      });
      proton = proton-ge.steamcompattool;
      run = pkgs.callPackage ./nix/run.nix {
        inherit exe proton wine;
        wineserver = runtime.wineserver;
        inherit (runtime) runtime;
      };
    in
    {
      packages.x86_64-linux = {
        victory-xmem = exe;
        default = exe;
        inherit (runtime) runtime;
        inherit run;
      };

      formatter.x86_64-linux = treefmt.config.build.wrapper;

      apps.x86_64-linux = {
        # run.sh's line: `victory-xmem-run shaders|warm|play [game directory]`.
        default = {
          type = "app";
          program = "${run}/bin/victory-xmem-run";
        };
      };
    };
}
