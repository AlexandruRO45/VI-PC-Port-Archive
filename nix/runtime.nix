# What setup.sh builds or downloads, as derivations.
{ pkgs }:
let
  mingw = pkgs.pkgsCross.mingw-msvcrt-x86_64;
  # patches/wine.patch is written against this release, and a wineserver shares its protocol with the clients it serves.
  wineVersion = "11.22";
in
rec {
  mesa = pkgs.stdenv.mkDerivation {
    __structuredAttrs = true;
    pname = "mesa-xmem";
    version = "26.3.1";

    src = pkgs.fetchgit {
      url = "https://gitlab.freedesktop.org/mesa/mesa";
      rev = "ba2f95e9c2f0973096cbe5c241e234e101b97922";
      hash = "sha256-wOftyyAhQT/gtCZrmVPnqkSPvUKJlSExTe0++5MZj44=";
    };

    patches = [ ../patches/mesa.patch ];

    nativeBuildInputs = with pkgs; [
      meson
      ninja
      pkg-config
      (python3.withPackages (ps: [
        ps.mako
        ps.pyyaml
        ps.packaging
      ]))
      bison
      flex
      glslang
      wayland
      wayland-scanner
    ];

    buildInputs = with pkgs; [
      libdrm
      libX11
      libXext
      libXfixes
      libXrandr
      libxcb
      libxshmfence
      wayland
      wayland-protocols
      xorgproto
      zlib
      zstd
      expat
      libdisplay-info
    ];

    mesonFlags = [
      "-Dvulkan-drivers=amd"
      "-Dgallium-drivers="
      "-Dplatforms=x11,wayland"
      "-Dllvm=disabled"
      "-Dgles1=disabled"
      "-Dgles2=disabled"
      "-Dopengl=false"
      "-Dgbm=disabled"
      "-Dglx=disabled"
      "-Degl=disabled"
      "-Dglvnd=disabled"
      "-Dgallium-va=disabled"
      "-Dgallium-mediafoundation=disabled"
      "-Dgallium-d3d12-video=disabled"
      "-Dmicrosoft-clc=disabled"
      "-Dvideo-codecs="
      "-Dvulkan-layers="
      "-Dtools="
      "-Db_ndebug=true"
      "-Dauto_features=disabled"
    ];

    mesonBuildType = "release";

    meta = {
      description = "Mesa's amd Vulkan driver with the unified-memory patch";
      license = pkgs.lib.licenses.mit;
      sourceProvenance = [ pkgs.lib.sourceTypes.fromSource ];
      platforms = pkgs.lib.platforms.linux;
    };
  };

  # setup.sh's step_wine. Proton brings its own patched server since GE-Proton 11-15.
  wineserver = pkgs.stdenv.mkDerivation (finalAttrs: {
    __structuredAttrs = true;
    pname = "wineserver-xmem";
    version = wineVersion;

    src = pkgs.fetchurl {
      url = "https://gitlab.winehq.org/wine/wine/-/archive/wine-${finalAttrs.version}/wine-wine-${finalAttrs.version}.tar.gz";
      hash = "sha256-Tzb/7htjiiBRdKEBIepMo724LGcrVBOF1WWEMYshBjY=";
    };

    patches = [ ../patches/wine.patch ];

    nativeBuildInputs = with pkgs; [
      bison
      flex
      gettext
      perl
      pkg-config
      python3
      # Wine 11 builds PE modules, so configure insists on a mingw compiler even for the server.
      pkgsCross.mingw-msvcrt-x86_64.stdenv.cc
    ];

    configureFlags = [
      "--enable-win64"
      "--without-x"
      "--without-wayland"
      "--without-freetype"
      "--without-vulkan"
      "--without-alsa"
      "--without-pulse"
      "--without-oss"
      "--without-dbus"
      "--without-gstreamer"
      "--without-gnutls"
      "--disable-tests"
    ];

    buildPhase = ''
      runHook preBuild
      make server/wineserver
      runHook postBuild
    '';

    installPhase = ''
      runHook preInstall
      install -Dm755 server/wineserver $out/bin/wineserver
      runHook postInstall
    '';

    meta = {
      description = "Wine's server with the view-tree patch";
      license = pkgs.lib.licenses.lgpl21Plus;
      sourceProvenance = [ pkgs.lib.sourceTypes.fromSource ];
      platforms = pkgs.lib.platforms.linux;
      mainProgram = "wineserver";
    };
  });

  # nixpkgs' recipe at this tree's pin. Two overrides make it cross: the `wine` native input must come from the build platform, and mingw implies no pthreads.
  vkd3d-proton = mingw.vkd3d-proton.overrideAttrs (old: {
    version = "3.0.1-unstable-2026-11-25";

    src = pkgs.fetchFromGitHub {
      owner = "HansKristian-Work";
      repo = "vkd3d-proton";
      rev = "71cae091b06571e51446cf2a937f0b04c237c04d";
      fetchSubmodules = true;
      hash = "sha256-4EHYkhyZwrAJ52btQB//UtRTl5oNnnCpD+sNpAMMz44=";
    };

    patches = [ ../patches/vkd3d.patch ];

    # nixpkgs' postPatch belongs to its sources.nix; this tree's submodule patch takes its place.
    postPatch = ''
      patch -p1 -d subprojects/dxil-spirv < ${../patches/vkd3d.dxil-spirv.patch}
    '';

    nativeBuildInputs = [
      pkgs.glslang
      pkgs.meson
      pkgs.ninja
      pkgs.wine64
    ];

    buildInputs = (old.buildInputs or [ ]) ++ [ mingw.windows.pthreads ];

    meta = old.meta // {
      platforms = pkgs.lib.platforms.windows ++ pkgs.lib.platforms.linux;
    };
  });

  # 3.1.1, the release setup.sh pins, which nixpkgs already builds for mingw.
  dxgi = mingw.dxvk_3;

  dxc = pkgs.stdenvNoCC.mkDerivation {
    __structuredAttrs = true;
    pname = "dxc";
    version = "1.9.2609";

    src = pkgs.fetchurl {
      url = "https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.9.2609/dxc_2026_09_29.zip";
      hash = "sha256-rTGx/IRDF10gT3emEf2z7y7EJ1m9wvEWc2jeJKSn5/E=";
    };

    nativeBuildInputs = [ pkgs.unzip ];

    unpackPhase = ''
      runHook preUnpack
      # The zip stores backslash paths and unzip exits non-zero on some of them; the files it does write are what matters.
      unzip -q -LL -d . $src || true
      test -f bin/x64/dxcompiler.dll
      runHook postUnpack
    '';

    installPhase = ''
      runHook preInstall
      mkdir -p $out
      cp -a bin $out/
      runHook postInstall
    '';

    meta = {
      description = "Microsoft's DirectX shader compiler, as Windows DLLs";
      license = pkgs.lib.licenses.ncsa;
      sourceProvenance = [ pkgs.lib.sourceTypes.binaryNativeCode ];
      platforms = pkgs.lib.platforms.windows ++ pkgs.lib.platforms.linux;
      mainProgram = "bin/x64/dxc.exe";
    };
  };

  # fxc2's d3dcompiler_47: the title compiles helper shaders at run time, and Wine's own cannot.
  d3dcompiler_47 = pkgs.fetchurl {
    url = "https://raw.githubusercontent.com/mozilla/fxc2/9aba9b11079303d5577e0e3eb455f4d00f3b5946/dll/d3dcompiler_47.dll";
    hash = "sha256-RDK70aOQh08/ClA9RcxI00arw6jAITwon0thW/DuhPM=";
  };

  # The FSR 4 driver the upscaler calls into; setup.sh's step_fsr4 puts it in system32 beside itself.
  fsr4-driver =
    pkgs.runCommand "amdxcffx64"
      {
        __structuredAttrs = true;
        nativeBuildInputs = [ pkgs.xz ];
      }
      ''
        mkdir -p $out
        xz -dc ${
          pkgs.fetchurl {
            url = "https://loathingKernel.github.io/proton-upscalers/amdxcffx64_v4.1.1_398EA93C15D554EFB7ECE1F4CD057554.xz";
            hash = "sha256-Xem22fVHWg8mIuTLzojN5Gxokp2b0LvDU8cAVpl7t3E=";
          }
        } > $out/amdxcffx64.dll
      '';

  # The frame-generation half of the same loader directory.
  framegen = pkgs.fetchurl {
    url = "https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/v2.4.0/Kits/FidelityFX/signedbin/amd_fidelityfx_framegeneration_dx12.dll";
    hash = "sha256-5oQyUvWLA0Gg2A9qILwNhAZD7pW8SMIsrAh0U0RXe7Y=";
  };

  # Serves the title's own Xbox FidelityFX loader with the PC upscaler.
  fidelityfx = pkgs.stdenvNoCC.mkDerivation {
    __structuredAttrs = true;
    pname = "fidelityfx-upscaler";
    version = "2.4.0";

    src = pkgs.fetchurl {
      url = "https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/v2.4.0/Kits/FidelityFX/signedbin/amd_fidelityfx_upscaler_dx12.dll";
      hash = "sha256-qtT8zMspCEplX5pPn2E70iyMA/tKD4hAFIzGVDtMys4=";
    };

    dontUnpack = true;

    installPhase = ''
      runHook preInstall
      install -Dm644 $src $out/lib/fidelityfx/amd_fidelityfx_upscaler_dx12.dll
      runHook postInstall
    '';

    meta = {
      description = "AMD's FidelityFX Super Resolution upscaler for Direct3D 12";
      license = pkgs.lib.licenses.mit;
      sourceProvenance = [ pkgs.lib.sourceTypes.binaryNativeCode ];
      platforms = pkgs.lib.platforms.windows ++ pkgs.lib.platforms.linux;
    };
  };

  runtime = pkgs.runCommand "victory-xmem-runtime" { __structuredAttrs = true; } ''
    mkdir -p $out/system32 $out/dxc $out/fidelityfx
    install -m644 ${vkd3d-proton}/bin/*.dll $out/system32/
    install -m644 ${dxgi}/bin/dxgi.dll $out/system32/
    install -m644 ${d3dcompiler_47} $out/system32/d3dcompiler_47.dll
    install -m644 ${dxc}/bin/x64/*.dll $out/dxc/
    install -m644 ${fidelityfx}/lib/fidelityfx/*.dll $out/fidelityfx/
    install -m644 ${framegen} $out/fidelityfx/amd_fidelityfx_framegeneration_dx12.dll
    install -m644 ${fsr4-driver}/amdxcffx64.dll $out/system32/
    ln -s ${mesa}/share/vulkan/icd.d $out/icd.d
  '';
}
