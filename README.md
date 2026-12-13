# llamampere-build

Standalone build pipeline for [JakeATX/llamAmpere](https://github.com/JakeATX/llamAmpere) — Ampere (sm_86 / RTX 30-series) **CUDA 13.5** binaries and a slim GHCR image.

This repo holds **no source**. It is home to two GitHub Actions workflows:

- **`.github/workflows/autobuild.yml`** — daily poll of upstream `main`; when it moves (or on a forced dispatch) it clones upstream, builds `llama-server` + `llama-bench` (sm_86, CUDA 13.5.1, `-j 4`), and publishes a GitHub Release with **bundled** (ships libcudart/libcublas/libcublasLt) and **system** (binaries only) variants.
- **`.github/workflows/docker-slim.yml`** — multi-stage Docker build (CUDA 13.5.1 devel → runtime, sm_86 SASS, stripped) pushed to `ghcr.io/hermes-carpet/llamampere` (`:sm86-cuda13.5` + `:latest`).

The `Dockerfile` is at the repo root. `.github/upstream-sha` tracks the last published upstream commit (both build jobs clone upstream directly — they never use this repo's tree as source).

## Why a separate repo
The `hermes-carpet/llamAmpere` fork had GitHub Actions disabled at the platform level (a repo-specific Trust & Safety restriction, not an owner setting). This standalone repo builds the same artifacts from upstream, unencumbered. The original fork is kept as the sync/state home.
