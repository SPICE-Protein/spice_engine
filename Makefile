# Deployment helpers for spice_engine.
# Usage: make build | check | test | install | wheel | clean
#        make wheel-generic | wheel-x86-v3 | wheel-arm-native
# Override the interpreter when deploying elsewhere: make install PY=/path/to/python

PY ?= /opt/homebrew/Caskroom/miniconda/base/envs/spice/bin/python
# Resolve the conda env root (…/envs/spice) from the interpreter path.
VENV := $(abspath $(dir $(PY))/..)

# --- macOS 26+ (Tahoe) build workaround -------------------------------------------
# The release profile strips symbols (`strip = "symbols"`), but macOS 26+ dyld then
# rejects the large LTO'd extension at import with:
#   "mis-aligned LINKEDIT string pool"  (the strip step leaves __LINKEDIT's string
#   table misaligned for the new dyld). Keeping symbols makes the module importable.
# Scoped to Darwin only, so Linux/Windows CI wheels still ship stripped.
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  DEV_RUSTFLAGS := -C strip=none
else
  DEV_RUSTFLAGS :=
endif

# --- Native codegen tiers --------------------------------------------------------
# Runtime dispatch already selects AVX-512/AVX2/NEON kernels, but the scalar path
# and auto-vectorized loops only get FMA/AVX2 when the compiler is told the
# target ISA. Keep a portable baseline build and opt-in native-ISA wheels:
#   generic      : baseline target ISA (runs on any CPU of the target arch)
#   x86-64-v3    : AVX2+FMA (Haswell 2013+; Linux x86_64 wheel tier)
#   arm64-native : host ARM64 CPU features (build on the deployment machine)
GENERIC_RUSTFLAGS := $(DEV_RUSTFLAGS)
X86_V3_RUSTFLAGS := $(DEV_RUSTFLAGS) -C target-cpu=x86-64-v3
ARM_NATIVE_RUSTFLAGS := $(DEV_RUSTFLAGS) -C target-cpu=native

.PHONY: build check test install install-x86-v3 install-arm-native wheel wheel-generic wheel-x86-v3 wheel-arm-native clean release-check web-check wasm wasm-simd web-smoke web-verify web-serve web-dist web-nightly web-apitest

## Compile the native lib only (fast feedback, no Python bindings).
build:
	cargo build --release

## Type-check everything including the PyO3 FFI.
check:
	cargo check --features python

## Full Rust test suite (MD integration tests; needs --release).
test:
	cargo test --release

## Build + install the Python extension into the active env (dev loop, generic ISA).
install:
	CONDA_PREFIX=$(VENV) VIRTUAL_ENV=$(VENV) RUSTFLAGS="$(GENERIC_RUSTFLAGS) $(RUSTFLAGS)" $(PY) -m maturin develop --release

## Dev-loop install with x86-64-v3 (AVX2+FMA) codegen. x86_64 hosts only.
install-x86-v3:
	CONDA_PREFIX=$(VENV) VIRTUAL_ENV=$(VENV) RUSTFLAGS="$(X86_V3_RUSTFLAGS) $(RUSTFLAGS)" $(PY) -m maturin develop --release

## Dev-loop install with host-native ARM64 codegen. ARM64 hosts only.
install-arm-native:
	CONDA_PREFIX=$(VENV) VIRTUAL_ENV=$(VENV) RUSTFLAGS="$(ARM_NATIVE_RUSTFLAGS) $(RUSTFLAGS)" $(PY) -m maturin develop --release

## Build a distributable baseline (portable ISA) wheel into target/wheels.
wheel: wheel-generic

wheel-generic:
	RUSTFLAGS="$(GENERIC_RUSTFLAGS) $(RUSTFLAGS)" $(PY) -m maturin build --release

## Build an x86-64-v3 (AVX2+FMA) wheel into target/wheels/x86-64-v3.
wheel-x86-v3:
	RUSTFLAGS="$(X86_V3_RUSTFLAGS) $(RUSTFLAGS)" $(PY) -m maturin build --release --out target/wheels/x86-64-v3

## Build a host-native ARM64 wheel into target/wheels/arm64-native.
wheel-arm-native:
	RUSTFLAGS="$(ARM_NATIVE_RUSTFLAGS) $(RUSTFLAGS)" $(PY) -m maturin build --release --out target/wheels/arm64-native

## Validate the same release surfaces used by CI.
release-check:
	cargo check --all-targets --features tui
	RUSTFLAGS='--cfg getrandom_backend="unsupported"' cargo check --no-default-features --features web --target $(WASM_TARGET)

## Clean all build artifacts.
clean:
	cargo clean
	rm -rf target/wheels

# --- Browser (wasm32) targets (v1.3.9 web port) ---------------------------------
# RUSTFLAGS is scoped PER RECIPE so the `getrandom_backend` cfg can never leak
# into a native build and the wheel / .cargo/config stay untouched.
WASM_TARGET := wasm32-unknown-unknown
WEB_FEATURES := --no-default-features --features web
# `unsupported` makes getrandom compile (runtime Err, never called — entropy.rs
# seeds via clock+counter); wasm_js is FORBIDDEN (pulls wasm-bindgen/js-sys, and
# there is no wasm-bindgen CLI offline to post-process its glue).
WEB_RUSTFLAGS := --cfg getrandom_backend=\"unsupported\"
WEB_SIMD_RUSTFLAGS := $(WEB_RUSTFLAGS) -C target-feature=+simd128

## Type-check the browser build (web feature, wasm target, scalar).
web-check:
	RUSTFLAGS="$(WEB_RUSTFLAGS)" cargo check --offline $(WEB_FEATURES) --target $(WASM_TARGET)

## Release-build the baseline wasm (scalar fallback — runs everywhere).
wasm:
	RUSTFLAGS="$(WEB_RUSTFLAGS)" cargo build --offline --release $(WEB_FEATURES) --target $(WASM_TARGET)
	@ls -lh target/$(WASM_TARGET)/release/spice_engine.wasm

## Release-build the simd128 wasm (Chrome 101+/Firefox 100+/Safari 16+).
wasm-simd:
	RUSTFLAGS="$(WEB_SIMD_RUSTFLAGS)" cargo build --offline --release $(WEB_FEATURES) --target $(WASM_TARGET)
	@cp target/$(WASM_TARGET)/release/spice_engine.wasm target/$(WASM_TARGET)/release/spice_engine_simd.wasm
	@ls -lh target/$(WASM_TARGET)/release/spice_engine_simd.wasm

## Node end-to-end smoke of the baseline wasm (build 2LYZ + step + read back).
web-smoke: wasm
	node --max-old-space-size=4096 web/smoke.mjs target/$(WASM_TARGET)/release/spice_engine.wasm

## Build both variants and smoke each (correctness gate; simd is non-bit-exact).
web-verify: wasm wasm-simd
	node --max-old-space-size=4096 web/smoke.mjs target/$(WASM_TARGET)/release/spice_engine.wasm
	node --max-old-space-size=4096 web/smoke.mjs target/$(WASM_TARGET)/release/spice_engine_simd.wasm

## Stage the demo binaries under web/dist/ (gzipped; NOT committed — the repo
## keeps no wasm blobs, see web-nightly for the CI-built alternative).
web-dist: wasm wasm-simd
	@mkdir -p web/dist
	@cp target/$(WASM_TARGET)/release/spice_engine.wasm target/$(WASM_TARGET)/release/spice_engine_simd.wasm web/dist/
	@gzip -kf web/dist/spice_engine.wasm web/dist/spice_engine_simd.wasm
	@ls -lh web/dist/

## Fetch the latest web-wasm CI artifact into web/dist/ WITHOUT a GitHub
## token: Actions artifact URLs 404 for anonymous users even on public repos,
## but nightly.link re-serves the newest successful main-branch run for free.
## NOTE: nightly.link answers GET but not HEAD — no -I probing.
WEB_NIGHTLY := https://nightly.link/SPICE-Protein/spice_engine/workflows/web-wasm/main/spice_engine-wasm.zip
web-nightly:
	@mkdir -p web/dist
	curl -fSL $(WEB_NIGHTLY) -o web/dist/.nightly.zip
	@unzip -o -j web/dist/.nightly.zip -d web/dist/ >/dev/null && rm web/dist/.nightly.zip
	@gzip -kf web/dist/spice_engine.wasm web/dist/spice_engine_simd.wasm
	@ls -lh web/dist/

## End-to-end test of the Web API facade (spins its own http server).
web-apitest:
	node --max-old-space-size=4096 web/api.test.mjs

## Serve the demo dir locally (builds the binaries if missing).
web-serve:
	@test -f web/dist/spice_engine.wasm.gz || $(MAKE) web-dist
	python3 -m http.server 8080 --directory web
