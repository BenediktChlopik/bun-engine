# NixOS / Nix: the tools of the install guide, docs/install.md. "nix-shell" in the repository, then the commands as written there.
# The NVIDIA driver and nix-ld come from the system configuration (docs/install.md, "NixOS").
{ pkgs ? import <nixpkgs> { config.allowUnfree = true; } }:
let
  cuda = pkgs.cudaPackages_12; # CUDA 13 cannot build for the GTX 1660's settings of "build"
  # only clang++, for the FPGA plugin: the whole clang package would also bring its own cc and c++
  clangxx = pkgs.writeShellScriptBin "clang++" ''exec ${pkgs.clang}/bin/clang++ "$@"'';
in
(pkgs.mkShell.override { stdenv = cuda.backendStdenv; }) { # a compiler that nvcc accepts
  packages = [ cuda.cudatoolkit pkgs.cmake pkgs.ninja pkgs.git pkgs.python3 pkgs.aria2 pkgs.curl pkgs.bubblewrap clangxx ];
  CUDA_PATH = "${cuda.cudatoolkit}";
  # prebuilt programs (Strata's engine, Python wheels) look for the driver and libstdc++ here
  shellHook = ''
    export LD_LIBRARY_PATH="/run/opengl-driver/lib:${pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc pkgs.zlib ]}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  '';
}
