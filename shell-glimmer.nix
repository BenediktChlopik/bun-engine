# CUDA 13 and Python for the Muse engine of "bin/bun-engine glimmer15 build" and "muse --glimmer15" (scripts/launchers/glimmer15.py).
# NixOS 25.05 itself stops at CUDA 12.8, so this takes the packages of nixos-26.05; the system stays as it is. Needed to build the engine
# ("nix-shell shell-glimmer.nix"); everything else is built in shell.nix. This file was only evaluated, never run on a NixOS machine.
{ pkgs ? import (fetchTarball "https://github.com/NixOS/nixpkgs/archive/90465a9eff07498f9617c2a97f2a048a421ea0e7.tar.gz") { config.allowUnfree = true; } }:
let
  cuda = pkgs.cudaPackages_13;
  python = pkgs.python3.withPackages (p: [ p.tokenizers p.jinja2 ]);
in
(pkgs.mkShell.override { stdenv = cuda.backendStdenv; }) { # a compiler that nvcc accepts
  packages = [ cuda.cudatoolkit pkgs.cmake pkgs.ninja pkgs.git pkgs.openssl python pkgs.aria2 pkgs.curl ];
  # the driver of the system
  shellHook = ''
    export LD_LIBRARY_PATH="/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  '';
}
