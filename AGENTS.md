This is a Blood package (`package.blood` + `.blood` files).
Run `blood guide` for syntax/laws, `blood guide std` for typed stdlib signatures, and `blood guide list` for all topics.
Run `blood check` and `blood test` after edits (both auto-sync disk).

## Browser testing
- Headless verification uses `agent-browser` against the Blood static server (`blood run . -- 8000`), which serves `web/` live.
- Always run `agent-browser close` when verification finishes and confirm no Chromium processes are left. The page defaults to UNCAPPED rendering, so an open headless tab keeps rendering at full speed and burns CPU in the background.
