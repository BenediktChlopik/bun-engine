# Go for the FreeLLM proxy (#144, "bin/bun-engine freellm build"): nix-shell shell-freellm.nix --run 'bin/bun-engine freellm build'
# The same pinned nixpkgs (nixos-26.05) as shell-rusting.nix; Go 1.25 or newer is needed.
{ pkgs ? import (fetchTarball "https://github.com/NixOS/nixpkgs/archive/90465a9eff07498f9617c2a97f2a048a421ea0e7.tar.gz") { } }:
pkgs.mkShell { packages = [ pkgs.go pkgs.git pkgs.python3 ]; }
