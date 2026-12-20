# Releasing `spice_engine`

A release is created by pushing a version tag such as `v1.4.1`:

```bash
git tag v1.4.1
git push origin v1.4.1
```

The tag workflow in `.github/workflows/release.yml` builds and attaches one GitHub Release asset set:

- Python wheels for Linux x86_64 (Python 3.10–3.13), macOS arm64, and Windows x86_64.
- Python source distributions from maturin.
- TUI archives for Linux x86_64, macOS arm64, macOS x86_64, and Windows x86_64.
- `SHA256SUMS` for all release assets.

The release workflow is intentionally tag-only. Pushes to branches run checks and the non-publishing wheel workflow, but never create or mutate a GitHub Release.

## Local preflight

Run the same important compile gates before tagging:

```bash
make release-check
cargo test --release
```

For a local Python package:

```bash
python -m pip install maturin
maturin build --release --out dist
```

For the browser build:

```bash
make web-verify
```

## Runtime notes

Linux wheels are compiled for x86-64-v3 (AVX2/FMA, Haswell or newer). Use a source build for older x86 CPUs. The TUI archives are standalone release binaries; extract the archive and run `spice-engine --help`.

The WASM workflow remains a separate browser artifact workflow because the browser demo consumes raw `.wasm` and `.wasm.gz` files rather than a Python package or TUI binary.
