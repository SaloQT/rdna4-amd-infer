# Maintaining

How issues and pull requests are handled. Written for the maintainer and for any agent working on the repo.

## Labels

| Group | Labels |
|---|---|
| Type | `bug`, `enhancement`, `question` |
| Status | `needs-info` (waiting for the reporter), `confirmed` (reproduced), `roadmap` (listed on [#29](https://github.com/SaloQT/rdna4-amd-infer/issues/29)) |
| Area | `kernels` (`engine/kernels`), `serve` (`ie-serve`, chat template, API), `windows`, `linux`, `models` (GGUF loading, quants, converters) |
| Contributors | `good first issue`, `help wanted` |
| Closing | `duplicate`, `invalid`, `wontfix` |
| Docs | `documentation` |

The issue forms set `bug` or `enhancement` on new issues. The [stale workflow](.github/workflows/stale.yml) adds `stale` to a `needs-info` issue after 14 days.

## A pass over the issues

1. List what changed: `gh issue list --state open --search "updated:>=YYYY-MM-DD"` and `gh pr list --state open`. Use the date of the previous pass, or the last 7 days.
2. New issue: add a type label and an area label.
3. Bug: reproduce with the smallest request that shows it (one short request, small context). Add `confirmed` once it reproduces. Missing details: ask once and add `needs-info`; the [stale workflow](.github/workflows/stale.yml) closes it after 28 days without a reply.
4. Feature request: if it is planned, add the `roadmap` label and a line on #29; otherwise say what it would take.
5. Duplicate: close it with a link to the original.
6. A fix is merged with `Fixes #N` in the PR, which closes the issue. Add one comment saying what changed and how to reopen.

## Pull requests

- `main` is protected: no force-push, no deletion, linear history, and changes arrive through a pull request (no approvals or status checks are required, so the maintainer merges a PR once its check passes). The rules do not bind admins, so the owner could push to `main` directly; the section below asks for that to stay a decision of the owner.
- Branch off `main`, one commit per change that passed its check, squash merge. Titles read `type(scope): subject (#N)` (`fix(dspark): ...`, `feat(scripts): ...`, `docs`, `chore`).
- Before merging: `git fetch`, confirm `origin/main` is an ancestor of the branch, and run the check below on that tree.
- A PR body says what changed and which command checked it.
- AI tools are fine to use. The person who reviews, checks and submits a change is its author: commits carry that person's name, with no AI tool as author or committer and no `Co-authored-by:` or "Generated with" line naming one (Claude, Copilot, ChatGPT, Codex, Gemini, Cursor and the like). This covers agents working for the owner. The contributors list is for the people who answer for the change.
- Before a squash merge, read the commit messages (`gh pr view N --json commits`). If a message has such a trailer, merge with `gh pr merge N --squash --body "..."` and leave it out; a `Co-authored-by:` line naming a person stays.

## Checks

| Change | Command |
|---|---|
| Windows engine and kernels | `sh engine/build-win.sh test` (set `LLVM_BIN` to a folder with `amdclang`, `ld.lld`, `llvm-objdump`; default is `../.rocm-venv/Lib/site-packages/_rocm_sdk_core/lib/llvm/bin`) |
| Linux engine and kernels | `cd engine && make test` (AMD clang 22 or newer) |
| Kernel change that must not change code | build the translation unit before and after with amdclang 24 and `cmp` the `.o` files |
| Loader / GGUF layouts | `engine/tools/check_inkling_loop_layouts.sh` (part of `make test` on Linux; `sh engine/build-win.sh test` does not run it, so run it by hand on Windows) |

## Ask the owner first

- Force-push, rewriting pushed history, deleting unmerged branches
- Repository settings (Discussions, branch protection, visibility) and releases; pushing to `main` directly instead of through a PR
- Closing a planned feature request as `wontfix`
- Anything outside this repository

## Public text

- Comments and PRs are written as the owner: first person, short, developer English, real function and file names.
- Say what was done and checked. Lists of facts over narration.
- No personal details, and no tool credits in comments, PRs or commit messages.
