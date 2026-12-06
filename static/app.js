(function () {
    "use strict";

    const csrfToken = document.querySelector('meta[name="csrf-token"]').content;
    const button = document.getElementById("start-btn");
    const videoContainer = document.getElementById("video-container");
    const videoFeed = document.getElementById("video-feed");
    const emotionEl = document.getElementById("detected-emotion");
    const linkEl = document.getElementById("playlist-link");

    function showLink(url) {
        linkEl.replaceChildren();
        // Only link to Spotify; never inject server data as HTML.
        if (!/^https:\/\/open\.spotify\.com\//.test(url)) {
            linkEl.textContent = "Playlist created, but the link looked invalid.";
            return;
        }
        const a = document.createElement("a");
        a.href = url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = "View Playlist";
        linkEl.appendChild(a);
    }

    async function startCamera() {
        button.disabled = true;
        videoContainer.hidden = false;
        videoFeed.src = "/video_feed?t=" + Date.now();
        emotionEl.textContent = "Detecting emotion...";
        linkEl.textContent = "";

        await new Promise((resolve) => setTimeout(resolve, 6000));

        try {
            const emotionResponse = await fetch("/detect_emotion", { credentials: "same-origin" });
            if (!emotionResponse.ok) throw new Error("emotion request failed");
            const { emotion = "neutral" } = await emotionResponse.json();
            emotionEl.textContent = "Detected Emotion: " + emotion;

            const playlistResponse = await fetch("/generate_playlist", {
                method: "POST",
                credentials: "same-origin",
                headers: { "Content-Type": "application/json", "X-CSRF-Token": csrfToken },
                body: JSON.stringify({ emotion }),
            });
            const playlistData = await playlistResponse.json();
            if (playlistResponse.ok && playlistData.playlist_url) {
                showLink(playlistData.playlist_url);
            } else {
                linkEl.textContent = playlistData.message || "No playlist found for this mood.";
            }
        } catch (err) {
            emotionEl.textContent = "Error detecting emotion.";
            linkEl.textContent = "Error fetching playlist.";
        } finally {
            videoContainer.hidden = true;
            videoFeed.removeAttribute("src");
            button.disabled = false;
        }
    }

    button.addEventListener("click", startCamera);
})();
