# Contributing

Pull requests are welcome. Checks and review rules: [MAINTAINING.md](MAINTAINING.md).

- Branch off `main`, one commit per change that passed its check. The PR body says what changed and which command checked it (`sh engine/build-win.sh test` on Windows, `cd engine && make test` on Linux).
- Using an AI tool is fine. You review, check and submit the change, so it goes in under your name: no AI tool as commit author or committer, and no `Co-authored-by:` or "Generated with" line naming one (Claude, Copilot, ChatGPT, Codex, Gemini, Cursor and the like). The contributors list is for the people who answer for the change. A maintainer removes such a line when squash-merging.
