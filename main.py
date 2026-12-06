"""MoodSyncAI: detect your mood from your webcam and build a matching Spotify playlist.

All credentials are read from environment variables (or a local, git-ignored
``.env`` file). Never hard-code secrets in this file. See ``.env.example``.
"""

import logging
import os
import random
import secrets
import sys
import threading
import time
from collections import Counter

import cv2
import spotipy
from deepface import DeepFace
from dotenv import load_dotenv
from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from spotipy.cache_handler import FlaskSessionCacheHandler
from spotipy.oauth2 import SpotifyOAuth

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("moodsync")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        sys.exit(
            f"Missing required environment variable {name}. "
            "Copy .env.example to .env and fill in your own values."
        )
    return value


SPOTIFY_CLIENT_ID = _require_env("SPOTIPY_CLIENT_ID")
SPOTIFY_CLIENT_SECRET = _require_env("SPOTIPY_CLIENT_SECRET")
SPOTIFY_REDIRECT_URI = os.environ.get("SPOTIPY_REDIRECT_URI", "http://127.0.0.1:8237/callback")
SPOTIFY_SCOPE = "playlist-modify-private"

HOST = os.environ.get("FLASK_HOST", "127.0.0.1")
PORT = int(os.environ.get("FLASK_PORT", "8237"))
DEBUG = os.environ.get("FLASK_DEBUG", "0").lower() in ("1", "true", "yes")
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))
CAPTURE_SECONDS = 5

app = Flask(__name__)
# A stable key keeps users logged in across restarts; a random one is a safe fallback.
app.config.update(
    SECRET_KEY=os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=SPOTIFY_REDIRECT_URI.startswith("https://"),
)

# --------------------------------------------------------------------------- #
# Mood -> music mapping (keys are the emotions DeepFace can return)
# --------------------------------------------------------------------------- #
MOOD_KEYWORDS = {
    "happy": "upbeat pop chart hits",
    "sad": "acoustic mellow slow r&b",
    "angry": "rap hip-hop intense beats",
    "fear": "calm ambient soothing",
    "disgust": "alternative rock grunge",
    "surprise": "dance electronic pop",
    "neutral": "chill lo-fi smooth pop",
}
DEFAULT_MOOD = "neutral"

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Results are kept per browser session (keyed by a random id), not in one global.
_emotion_results: dict[str, str] = {}
_camera_lock = threading.Lock()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _session_id() -> str:
    if "sid" not in session:
        session["sid"] = secrets.token_urlsafe(16)
    return session["sid"]


def _csrf_token() -> str:
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_urlsafe(32)
    return session["csrf_token"]


def _oauth() -> SpotifyOAuth:
    # Built per request so tokens live in each user's own session, never in a file.
    return SpotifyOAuth(
        client_id=SPOTIFY_CLIENT_ID,
        client_secret=SPOTIFY_CLIENT_SECRET,
        redirect_uri=SPOTIFY_REDIRECT_URI,
        scope=SPOTIFY_SCOPE,
        cache_handler=FlaskSessionCacheHandler(session),
        show_dialog=True,
    )


def _is_logged_in(oauth: SpotifyOAuth) -> bool:
    return bool(oauth.validate_token(oauth.cache_handler.get_cached_token()))


def _login_redirect(oauth: SpotifyOAuth):
    state = secrets.token_urlsafe(16)
    session["oauth_state"] = state
    return redirect(oauth.get_authorize_url(state=state))


@app.after_request
def _security_headers(resp):
    resp.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; img-src 'self' data:; object-src 'none'; "
        "base-uri 'self'; frame-ancestors 'none'; form-action 'self' https://accounts.spotify.com",
    )
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    return resp


# --------------------------------------------------------------------------- #
# Emotion detection
# --------------------------------------------------------------------------- #
def generate_frames(sid: str):
    if not _camera_lock.acquire(blocking=False):
        log.warning("Camera already in use")
        return

    cap = cv2.VideoCapture(CAMERA_INDEX)
    emotion_counter: Counter = Counter()
    start_time = time.time()
    try:
        while time.time() - start_time < CAPTURE_SECONDS:
            success, frame = cap.read()
            if not success:
                log.warning("Could not read a frame from the camera")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

            for (x, y, w, h) in faces:
                result = DeepFace.analyze(frame[y:y + h, x:x + w], actions=["emotion"], enforce_detection=False)
                emotion = result[0].get("dominant_emotion") if result else None
                if emotion:
                    emotion_counter[emotion] += 1
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                if emotion:
                    cv2.putText(frame, emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            ok, buffer = cv2.imencode(".jpg", frame)
            if ok:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
    finally:
        cap.release()
        _camera_lock.release()

    mood = emotion_counter.most_common(1)[0][0] if emotion_counter else DEFAULT_MOOD
    _emotion_results[sid] = mood
    log.info("Detected mood: %s", mood)


@app.route("/video_feed")
def video_feed():
    if not _is_logged_in(_oauth()):
        abort(401)
    sid = _session_id()
    _emotion_results.pop(sid, None)
    return Response(generate_frames(sid), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/detect_emotion")
def detect_emotion():
    if not _is_logged_in(_oauth()):
        abort(401)
    return jsonify({"emotion": _emotion_results.get(_session_id(), DEFAULT_MOOD)})


# --------------------------------------------------------------------------- #
# Spotify
# --------------------------------------------------------------------------- #
def get_songs_based_on_mood(sp: spotipy.Spotify, mood: str) -> list[str]:
    results = sp.search(q=MOOD_KEYWORDS[mood], type="track", limit=20)
    return [track["uri"] for track in results["tracks"]["items"]]


@app.route("/")
def home():
    oauth = _oauth()
    if not _is_logged_in(oauth):
        return _login_redirect(oauth)
    return redirect(url_for("create_playlist"))


@app.route("/callback")
def callback():
    expected_state = session.pop("oauth_state", None)
    if not expected_state or not secrets.compare_digest(expected_state, request.args.get("state", "")):
        abort(400, "Invalid OAuth state")
    if "error" in request.args or "code" not in request.args:
        abort(400, "Spotify authorization was denied or failed")

    _oauth().get_access_token(request.args["code"], check_cache=False)
    return redirect(url_for("create_playlist"))


@app.route("/create_playlist")
def create_playlist():
    oauth = _oauth()
    if not _is_logged_in(oauth):
        return _login_redirect(oauth)
    return render_template("index.html", csrf_token=_csrf_token())


@app.route("/generate_playlist", methods=["POST"])
def generate_playlist():
    expected = session.get("csrf_token")
    if not expected or not secrets.compare_digest(request.headers.get("X-CSRF-Token", ""), expected):
        abort(403)

    oauth = _oauth()
    if not _is_logged_in(oauth):
        abort(401)

    data = request.get_json(silent=True) or {}
    mood = str(data.get("emotion", DEFAULT_MOOD)).lower()
    if mood not in MOOD_KEYWORDS:
        mood = DEFAULT_MOOD

    sp = spotipy.Spotify(auth_manager=oauth)
    song_uris = get_songs_based_on_mood(sp, mood)
    if not song_uris:
        return jsonify({"message": f"No songs found for mood '{mood}'."}), 404

    user = sp.current_user()
    playlist = sp.user_playlist_create(user["id"], f"{mood.capitalize()} Vibes", public=False)
    sp.playlist_add_items(playlist["id"], random.sample(song_uris, min(10, len(song_uris))))

    return jsonify({"message": "Playlist created!", "playlist_url": playlist["external_urls"]["spotify"]})


@app.route("/logout", methods=["POST"])
def logout():
    _emotion_results.pop(session.get("sid", ""), None)
    session.clear()
    return redirect(url_for("home"))


if __name__ == "__main__":
    if DEBUG and HOST not in ("127.0.0.1", "localhost"):
        sys.exit("Refusing to run the debug server on a non-local host (FLASK_DEBUG lets anyone run code).")
    app.run(host=HOST, port=PORT, debug=DEBUG)
