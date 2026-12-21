## Summary

<!-- One or two sentences: what changed and why. -->

## Changes

<!-- Bullet list of the concrete changes. -->
-

## Type of change

- [ ] `feat` — new capability
- [ ] `fix` — bug fix
- [ ] `perf` — performance improvement
- [ ] `refactor` — no behavior change
- [ ] `test` / `docs` / `chore`

## Verification

<!-- Commands run and their results. For perf changes, paste measured numbers only; mark anything untested as untested. -->

- [ ] `ninja -C build` succeeds
- [ ] `(cd build && ctest)` passes — pass count: `__ / __`
- [ ] Model-level gate run (if applicable):

## AI disclosure

<!-- REQUIRED if a Claude model was used in any way (Claude Code, Claude API, or any Claude model). State it clearly; do not delete this section. -->

- Written by Claude: **no** <!-- If yes, replace with: **yes** — Claude <model> via <tool/API> (`<short description of what Claude wrote>`) -->

## Checklist

- [ ] No llama.cpp or ggml code copied into the engine
- [ ] Performance/quality claims are measured, or explicitly marked untested
- [ ] Docs updated if behavior or flags changed
