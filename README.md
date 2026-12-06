# MoodSyncAI

MoodSyncAI is a mood-based music app. It reads your facial expression through your webcam, works out your mood, and builds a private Spotify playlist to match.

## Features

### 🎭 Mood detection via camera
- Detects your face with OpenCV and classifies its expression with [DeepFace](https://github.com/serengil/deepface) (TensorFlow).
- Watches for about 5 seconds and picks the most frequent emotion: happy, sad, angry, fear, disgust, surprise or neutral.
- All image processing happens **locally on your machine**. No frames are stored or sent anywhere.

### 🎵 Mood-based playlists
- Signs in with Spotify (OAuth) and creates a **private** playlist in your account.

| Mood     | Music                       |
|----------|-----------------------------|
| Happy    | Upbeat pop, chart hits      |
| Sad      | Acoustic, mellow, slow R&B  |
| Angry    | Rap, hip-hop, intense beats |
| Fear     | Calm, ambient               |
| Disgust  | Alternative, grunge         |
| Surprise | Dance, electronic           |
| Neutral  | Chill lo-fi, smooth pop     |

## Tech stack
- **Backend:** Python, Flask
- **Computer vision / ML:** OpenCV, DeepFace, TensorFlow
- **Music:** Spotify Web API via [spotipy](https://github.com/spotipy-dev/spotipy)
- **Frontend:** HTML and plain JavaScript

## Getting started

### 1. Create a Spotify app
1. Go to the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard) and create an app.
2. Under **Redirect URIs**, add exactly: `http://127.0.0.1:8237/callback`
   (Spotify no longer accepts `localhost`; use `127.0.0.1`.)
3. Copy the app's **Client ID** and **Client Secret**.

### 2. Install
Requires Python 3.10 or later and a webcam.

```bash
git clone https://github.com/AyaanM6/MoodSyncAI.git
cd MoodSyncAI
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure your secrets
```bash
cp .env.example .env
```
Edit `.env` and fill in `SPOTIPY_CLIENT_ID`, `SPOTIPY_CLIENT_SECRET` and `FLASK_SECRET_KEY`.
`.env` is git-ignored. **Never commit it.**

### 4. Run
```bash
python main.py
```
Open <http://127.0.0.1:8237>, sign in with Spotify, and click **Get Playlist**.

Want to try only the emotion detection, without Spotify? Run `python emotion.py`.

## Configuration

| Variable                | Required | Default                          | Description                                    |
|-------------------------|----------|----------------------------------|------------------------------------------------|
| `SPOTIPY_CLIENT_ID`     | yes      | none                             | Spotify app client ID                          |
| `SPOTIPY_CLIENT_SECRET` | yes      | none                             | Spotify app client secret                      |
| `SPOTIPY_REDIRECT_URI`  | no       | `http://127.0.0.1:8237/callback` | Must match the URI set in your Spotify app     |
| `FLASK_SECRET_KEY`      | no       | random on each start             | Signs session cookies                          |
| `FLASK_HOST`            | no       | `127.0.0.1`                      | Interface to bind                              |
| `FLASK_PORT`            | no       | `8237`                           | Port                                           |
| `FLASK_DEBUG`           | no       | `0`                              | Flask debug mode. Local development only       |
| `CAMERA_INDEX`          | no       | `0`                              | Which webcam to use                            |

## Security & privacy
- Credentials come only from environment variables. Nothing secret lives in the code.
- Spotify tokens live in your browser's session cookie. They're never written to disk.
- The app asks only for the `playlist-modify-private` scope.
- OAuth `state` checks and CSRF tokens protect the login and playlist actions.
- The app is meant to run locally, on `127.0.0.1` by default. See [SECURITY.md](SECURITY.md) before exposing it on a network.

Found a vulnerability? Please report it privately as described in [SECURITY.md](SECURITY.md).

## Contributing
Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md).

## Roadmap
- Rate how well a playlist matches your mood
- Let users adjust the detected mood by hand
- Improve recommendations from user feedback

## License
Released under the [MIT License](LICENSE).
