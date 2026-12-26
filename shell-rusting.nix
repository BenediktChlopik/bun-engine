# To build and run the second Qwen4 engine, RustingStrata ("scripts/bantam.sh rusting build | run"): it wants Rust 1.95, NixOS 25.05
# has an older one. The same nixos-26.05 as shell-glimmer.nix; it changes nothing on the system. CUDA 12 runs with the driver of 25.05.
{ pkgs ? import (fetchTarball "https://github.com/NixOS/nixpkgs/archive/90465a9eff07498f9617c2a97f2a048a421ea0e7.tar.gz") { config.allowUnfree = true; } }:
let
  cuda = pkgs.cudaPackages_12;
in
pkgs.mkShell {
  packages = [ pkgs.cargo pkgs.rustc cuda.cudatoolkit pkgs.python3 pkgs.git pkgs.aria2 pkgs.curl ];
  CUDA_PATH = "${cuda.cudatoolkit}";
  shellHook = ''
    export LD_LIBRARY_PATH="/run/opengl-driver/lib:${pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc ]}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  '';
}
