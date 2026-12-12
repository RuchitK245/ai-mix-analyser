"""
tagger.py - "what does the track sound like?" using a pretrained model (YAMNet)

This is a SEPARATE add-on. It does not change the mix verdict (clean, muddy,
harsh, wide bass) made by analyser.py. YAMNet was trained by Google on
AudioSet to recognise about 500 kinds of sound (instruments, genres, voices).
We only use it to describe the track in words.

Needs:   pip install tensorflow tensorflow_hub
The first run downloads the model (about 15 MB), so it needs internet once.
"""
import csv

import librosa
import numpy as np

YAMNET_URL = "https://tfhub.dev/google/yamnet/1"
SR = 16000          # YAMNet needs 16 kHz mono
MAX_SECONDS = 60    # listen to at most one minute from the middle of the song

# Tags that are true of every song, so they say nothing useful.
TOO_GENERIC = {"Music", "Musical instrument", "Sound effect", "Silence",
               "Noise", "Inside, small room", "Inside, large room or hall"}

_cache = {}


def _load_model():
    if "model" not in _cache:
        import tensorflow_hub as hub  # imported here so the page still works without it
        model = hub.load(YAMNET_URL)
        path = model.class_map_path().numpy().decode("utf-8")
        with open(path, newline="", encoding="utf-8") as fh:
            names = [row["display_name"] for row in csv.DictReader(fh)]
        _cache["model"], _cache["names"] = model, names
    return _cache["model"], _cache["names"]


def top_tags(path, n=6):
    """Return [(tag, strength 0-1), ...] for the n strongest non-generic tags."""
    model, names = _load_model()
    duration = librosa.get_duration(path=path)
    offset = max(0.0, (duration - MAX_SECONDS) / 2)
    y, _ = librosa.load(path, sr=SR, mono=True, offset=offset, duration=MAX_SECONDS)
    scores, _, _ = model(y.astype(np.float32))
    mean_scores = scores.numpy().mean(axis=0)
    ranked = np.argsort(mean_scores)[::-1]
    out = []
    for i in ranked:
        if names[i] in TOO_GENERIC:
            continue
        out.append((names[i], float(mean_scores[i])))
        if len(out) == n:
            break
    return out


def describe(tags, verdict):
    """Turn tags into a short, honest paragraph. Pure text, no AI here."""
    if not tags:
        return "The sound tagger could not find anything clear to describe."
    strong = [t for t, s in tags if s >= 0.10]
    names = strong[:4] if strong else [tags[0][0]]
    if len(names) == 1:
        heard = names[0].lower()
    else:
        heard = ", ".join(n.lower() for n in names[:-1]) + " and " + names[-1].lower()
    text = f"A pretrained sound-recognition model hears: {heard}."
    if verdict == "clean":
        text += " Together with the clean mix result, nothing stands out as a problem."
    else:
        text += " Keep this in mind when you apply the mix advice above, so the fix suits the sound."
    text += (" These tags describe what is in the track, not whether it is "
             "mixed well. The mix verdict comes from the separate trained model.")
    return text


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        sys.exit("Usage: python tagger.py Tracks/my_song.wav")
    tags = top_tags(sys.argv[1])
    for tag, s in tags:
        print(f"{tag}: {s:.0%}")
    print()
    print(describe(tags, "clean"))
