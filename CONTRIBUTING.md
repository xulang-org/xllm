# Contributing to `xllm`

Thank you for your interest in contributing to `xllm`!

This repository is open to community Pull Requests and follows the [XU GitHub Repository Rules](https://github.com/xulang-org/xulang-org/blob/main/.github/REPOSITORY_RULES.md) and [XU Coding Standards](https://github.com/xulang-org/xu/blob/main/.github/XU_CODING_STANDARDS.md).

## Workflow

1. Fork this repository and create a task branch from `dev`.
2. Make focused changes and open a Pull Request targeting `dev` (`main` is reserved for verified releases and hotfixes).
3. Update `version:` in `xu.xun` when changing engine code or behavior.
4. Keep your genuine Git author identity; do not add unconfirmed `Co-authored-by:` trailers.

## Verification

Ensure you have the Xu compiler toolchain matching `xu.xun` installed (or a sibling `../xu/bin/xu` checkout), then run from the repository root:

```sh
make check
make build
make test
```

In your Pull Request, describe the behavioral change, affected subcommands/formats/quantizations, version metadata updates, and the verification commands and results. Do not commit build binaries, model weights (`.gguf` / `.safetensors`), logs, or local configuration files.
