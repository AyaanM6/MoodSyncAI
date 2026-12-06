# Contributing to MoodSyncAI

Thanks for helping out!

1. Fork the repo and create a branch from `main`.
2. Follow the setup steps in the [README](README.md). Use **your own** Spotify app credentials in a local `.env`.
3. Install the pre-commit hooks so secrets can't slip into a commit:
   ```bash
   pip install pre-commit
   pre-commit install
   ```
4. Keep pull requests focused, and describe what changed and how you tested it.

## Ground rules
- **Never commit secrets:** no API keys, client secrets, tokens, `.env` files or `.cache` files.
  If you leak one by accident, rotate it right away. Removing it in a later commit is not enough.
- Report security issues privately (see [SECURITY.md](SECURITY.md)), not in public issues.
