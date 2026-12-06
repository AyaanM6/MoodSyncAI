# Security Policy

## Reporting a vulnerability

Please **do not open a public issue** for security problems.
Use GitHub's private reporting instead: go to the **Security** tab of this repository and click **Report a vulnerability**.
We'll acknowledge your report as soon as we can.

## Handling secrets

- Credentials are read only from environment variables or a local `.env` file. `.env` is git-ignored.
- Never commit `.env`, `.cache`, or any file that holds Spotify tokens or client secrets.
- If you accidentally commit a secret, **rotate it immediately** in the
  [Spotify Developer Dashboard](https://developer.spotify.com/dashboard). Deleting the file is not enough, because the secret stays in git history.
- This repo ships a [gitleaks](https://github.com/gitleaks/gitleaks) pre-commit hook and CI check to catch secrets before they're pushed.

## Deployment notes

MoodSyncAI is designed to run **locally on your own machine**: it reads from the server's webcam.
- By default it binds to `127.0.0.1`. Don't expose it to the internet without adding HTTPS and a reverse proxy.
- Never run with `FLASK_DEBUG=1` on a reachable host, because the Werkzeug debugger lets anyone run code. The app refuses to start in that configuration.
- Spotify tokens are stored in the signed (not encrypted) Flask session cookie, in the user's own browser. Set a strong `FLASK_SECRET_KEY` and keep it private.
