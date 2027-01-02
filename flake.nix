{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    utils.url = "github:numtide/flake-utils";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    crane.url = "github:ipetkov/crane";
    treefmtSrc = {
      url = "github:numtide/treefmt-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      utils,
      crane,
      rust-overlay,
      treefmtSrc,
    }:
    utils.lib.eachDefaultSystem (
      system:
      let
        pkgs =
          (import nixpkgs {
            inherit system;
            config.allowUnfree = true;
            overlays = [ rust-overlay.overlays.default ];
          }).extend
            (
              self: super: {
                rust_stable = self.rust-bin.stable.latest.default;
                rust_nightly = self.rust-bin.nightly.latest.default;
              }
            );

        treefmt = treefmtSrc.lib.evalModule pkgs ./nix/treefmt.nix;

        llvm = pkgs.llvmPackages_23;
        stdenv = llvm.stdenv;
        mkShell = pkgs.mkShell.override { inherit stdenv; };
        crane' = (crane.mkLib pkgs).overrideToolchain (pkgs.rust_stable);

        sourceFilter =
          path: type:
          (crane'.filterCargoSources path type)
          || (pkgs.lib.hasSuffix ".proto" path)
          || (pkgs.lib.hasSuffix "config.json" path)
          || (pkgs.lib.hasSuffix ".onnx" path)
          || (pkgs.lib.hasSuffix ".h" path)
          || (pkgs.lib.hasSuffix ".tiktoken" path)
          || (pkgs.lib.hasInfix "/src/test/fixtures/" path);

        src = pkgs.lib.cleanSourceWith {
          src = ./.;
          filter = sourceFilter;
        };

        onnxTestData = pkgs.fetchFromGitHub {
          owner = "onnx";
          repo = "onnx";
          rev = "bd577f8df5b3fc58a171471125fbda1f7486b5e8";
          hash = "sha256-UclqX+WcrU2ZGLPoH+7ZHABM8Jqzc4BmHC8UGhyF/3k=";
          sparseCheckout = [
            "onnx/backend/test/data/node"
            "onnx/backend/test/data/light"
          ];
        };

        nativeBuildInputs = with pkgs; [
          pkgconf
          protobuf
          libffi
          z3
          llvm.clang
          # llvm-objdump and llvm-dwarfdump, which the SQTT tests read code objects with.
          (pkgs.lib.getBin llvm.llvm)
        ];

        envArgs = {
          inherit nativeBuildInputs;
          LIBCLANG_PATH = "${llvm.libclang.lib}/lib/";
          ONNX_TEST_DATA = "${onnxTestData}/onnx/backend/test/data";
          # cc-wrapper appends NIX_HARDENING_ENABLE flags to *every* clang call,
          # including the runtime `clang --target=amdgcn-amd-amdhsa` cross-compile
          # in the AMD backend tests. The AMDGPU target rejects host-oriented
          # flags, so drop the two that break the build:
          #   - fortify: _FORTIFY_SOURCE needs optimization; debug builds are -O0.
          #   - zerocallusedregs: `-fzero-call-used-regs=used-gpr` is unsupported
          #     for amdgcn and fails the compile-smoke test.
          hardeningDisable = [
            "fortify"
            "zerocallusedregs"
          ];
        };

        commonArgs = envArgs // {
          inherit src;
        };

        cargoArtifacts = crane'.buildDepsOnly (commonArgs // { });
      in
      {
        checks = {
          clippy = crane'.cargoClippy (
            commonArgs
            // {
              inherit cargoArtifacts;
              cargoClippyExtraArgs = "--all-targets -- --deny warnings";
            }
          );

          clippy-hw-tests = crane'.cargoClippy (
            commonArgs
            // {
              inherit cargoArtifacts;
              cargoClippyExtraArgs = "-p svod-metal -p svod-cuda -p svod-amd -p svod-ane --all-targets --features hw-tests -- --deny warnings";
            }
          );

          clippy-onnx-conformance = crane'.cargoClippy (
            commonArgs
            // {
              inherit cargoArtifacts;
              cargoClippyExtraArgs = "-p svod-cpu -p svod-metal -p svod-cuda -p svod-amd -p svod-ane --all-targets --features onnx-conformance -- --deny warnings";
            }
          );

          clippy-no-default-features = crane'.cargoClippy (
            commonArgs
            // {
              inherit cargoArtifacts;
              cargoClippyExtraArgs = "-p svod-tensor -p svod-arch --no-default-features --all-targets -- --deny warnings";
            }
          );

          test = crane'.cargoNextest (
            commonArgs
            // {
              inherit cargoArtifacts;
              NIX_ENFORCE_NO_NATIVE = 0;
              SVOD_TK_TUNE = "0";
              preCheck = ''
                export SVOD_TK_TUNE_DIR="$TMPDIR/svod-tk-tune"
                export SVOD_OBJECT_CACHE_DIR="$TMPDIR/svod-object-cache"
                mkdir -p "$SVOD_TK_TUNE_DIR" "$SVOD_OBJECT_CACHE_DIR"
              '';
              cargoNextestExtraArgs = "--features z3,proptest -E 'not test(light_densenet121)'";
            }
          );

          # UC2: the JIT ELF loader path must keep working when the crate is
          # built with `dlopen-fallback`; the default check never exercises it.
          test-dlopen-fallback = crane'.cargoNextest (
            commonArgs
            // {
              inherit cargoArtifacts;
              NIX_ENFORCE_NO_NATIVE = 0;
              cargoNextestExtraArgs = "-p svod-cpu --features dlopen-fallback";
            }
          );

          rustfmt = crane'.cargoFmt { inherit src; };
        };

        devShells = rec {
          stable = mkShell (
            envArgs
            // {
              packages = with pkgs; [
                (rust_stable.override {
                  extensions = [
                    "rust-src"
                    "rust-analyzer"
                  ];
                })
                cargo-audit
                cargo-nextest
                cargo-outdated
                git
              ];
            }
          );

          nightly = mkShell (
            envArgs
            // {
              packages = with pkgs; [
                (rust_nightly.override {
                  extensions = [ "rust-src" ];
                })
                cargo-audit
                cargo-nextest
                cargo-outdated
                cargo-udeps
                git
              ];
            }
          );

          default = stable;
        };

        formatter = treefmt.config.build.wrapper;
      }
    );
}
