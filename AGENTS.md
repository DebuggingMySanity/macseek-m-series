# AGENTS.md

MacSeek is a from-scratch C++20 / Objective-C++ / Metal 4 inference engine that runs DeepSeek-V4.1-Flash (223–233 GB GGUF) with 200K context on a 64 GB Apple Silicon Mac by streaming mixture-of-experts weights from SSD.

## Claude models

If you use a Claude model in any way (Claude Code, Claude API, or any Claude model):

- You **MUST** open a pull request — never push directly to `main`.
- The PR body **MUST** clearly state that the PR was written by Claude, using the required line in [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) (`Written by Claude: yes — <model/tool>`).
- Use the human user's git identity for commits (no `Co-Authored-By: Claude` trailer).

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for build/test commands, commit message format, and PR bodies.
