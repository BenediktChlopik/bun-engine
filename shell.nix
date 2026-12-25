# NixOS / Nix: the tools of INSTALLATION.md. "nix-shell" in the repository, then the commands as written there.
# The NVIDIA driver and nix-ld come from the system configuration (INSTALLATION.md, "NixOS").
{ pkgs ? import <nixpkgs> { config.allowUnfree = true; } }:
let
  cuda = pkgs.cudaPackages_12; # CUDA 13 cannot build for the GTX 1660's settings of "build-fast"
in
(pkgs.mkShell.override { stdenv = cuda.backendStdenv; }) { # a compiler that nvcc accepts
  packages = [ cuda.cudatoolkit pkgs.cmake pkgs.ninja pkgs.git pkgs.python3 pkgs.aria2 pkgs.curl ];
  CUDA_PATH = "${cuda.cudatoolkit}";
  # prebuilt programs (Strata's engine, Python wheels) look for the driver and libstdc++ here
  shellHook = ''
    export LD_LIBRARY_PATH="/run/opengl-driver/lib:${pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc pkgs.zlib ]}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  '';
}
