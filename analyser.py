"""
analyser.py - AI mix analyser

Command line:   python analyser.py Tracks/my_song.wav
Web page:       streamlit run app.py      (uses the functions in this file)

Listens to a stereo track and says whether it sounds muddy, harsh, or has bass
that is too wide, in plain English.

Needs these two files in the same folder (made in the notebook):
    model_v2.joblib   - the trained model
    features_v2.csv   - the dataset (used for the "typical clean mix" values)
"""
import os
import sys

import joblib
import librosa
import numpy as np
import pandas as pd

SR, CLIP, MAX_SECTIONS = 22050, 30, 5
MODEL_FILE, DATA_FILE = "model_v2.joblib", "features_v2.csv"

ADVICE = {
    "clean": "No clear problem detected. Check it against a reference track "
             "to be sure.",
    "muddy": "Try a gentle 2-4 dB cut with a wide bell somewhere in 200-400 Hz, "
             "and check whether layers are piling up in the low mids.",
    "harsh": "Try a 2-3 dB cut around 3-6 kHz, or use a dynamic EQ on the "
             "brightest elements (hats, leads, vocals).",
    "widebass": "Make the bass narrower: put everything below about 150 Hz in "
                "mono with a stereo-width plugin, then check the mix in mono.",
}
HEADLINE = {
    "clean": "CLEAN",
    "muddy": "MUDDY (too much low-mid energy)",
    "harsh": "HARSH (too much upper-mid energy)",
    "widebass": "BASS TOO WIDE (may vanish in mono)",
}
NICE_NAME = {"clean": "Clean", "muddy": "Muddy", "harsh": "Harsh",
             "widebass": "Wide bass"}
LIMITS_NOTE = ("This tool checks for three problems (muddy, harsh, bass too "
               "wide). It was trained on 14 songs with artificially created "
               "damage, so treat it as a guide, not a verdict.")


class AnalyserError(Exception):
    """Something wrong with the input file (mono, too short, silent...)."""


# ---------- feature extraction (same as the notebook) ----------
def normalize(x, peak=0.9):
    return x / (np.max(np.abs(x)) + 1e-9) * peak


def band_ratio(S, f, lo, hi):
    return S[(f >= lo) & (f < hi)].sum() / S.sum()


def describe_full(y, sr):
    y = y / np.max(np.abs(y))
    mid, side = (y[0] + y[1]) / 2, (y[0] - y[1]) / 2
    f = librosa.fft_frequencies(sr=sr)
    Sm, Ss = np.abs(librosa.stft(mid)), np.abs(librosa.stft(side))
    low = f < 150
    d = {
        "centroid_hz": librosa.feature.spectral_centroid(y=mid, sr=sr).mean(),
        "lowmid_150_500": band_ratio(Sm, f, 150, 500),
        "high_3k_8k": band_ratio(Sm, f, 3000, 8000),
        "bass_side_vs_mid": Ss[low].sum() / (Sm[low].sum() + 1e-9),
    }
    rms = librosa.feature.rms(y=mid)[0]
    d["rms_mean"] = rms.mean()
    d["crest"] = np.max(np.abs(mid)) / (np.sqrt(np.mean(mid ** 2)) + 1e-9)
    for i, v in enumerate(librosa.feature.mfcc(y=mid, sr=sr, n_mfcc=13).mean(axis=1)):
        d[f"mfcc{i}"] = v
    return d


# ---------- analysis ----------
def pick_sections(duration):
    """Up to MAX_SECTIONS evenly spaced 30-second windows."""
    n = int(duration // CLIP)
    if n == 0:
        return [0]
    return sorted(set(np.linspace(0, duration - CLIP, min(MAX_SECTIONS, n)).astype(int)))


def analyse(path):
    model, cols = joblib.load(MODEL_FILE)
    duration = librosa.get_duration(path=path)
    if duration < 10:
        raise AnalyserError("This track is under 10 seconds. Please use a longer one.")

    probs, feats = [], []
    for start in pick_sections(duration):
        y, _ = librosa.load(path, sr=SR, mono=False, offset=float(start),
                            duration=CLIP)
        if y.ndim == 1:
            raise AnalyserError("This file is mono. The tool needs a stereo "
                                "file to check bass width.")
        if np.max(np.abs(y)) < 1e-4:
            continue  # silent section
        f = describe_full(normalize(y), SR)
        feats.append(f)
        probs.append(model.predict_proba(pd.DataFrame([f])[cols])[0])
    if not probs:
        raise AnalyserError("Could not find any audible sections in this file.")

    classes = list(model.classes_)
    avg = np.mean(probs, axis=0)
    per_section = [classes[p.argmax()] for p in probs]
    mean_feats = pd.DataFrame(feats).mean()
    return classes, avg, per_section, mean_feats


def level_words(value, ref):
    ratio = value / (ref + 1e-9)
    if ratio > 1.25:
        return "higher than a typical clean mix"
    if ratio < 0.8:
        return "lower than a typical clean mix"
    return "about typical"


def width_words(value, ref):
    ratio = value / (ref + 1e-9)
    if value > 0.1 and ratio > 10:
        return "much wider than a typical clean mix"
    if value > 0.05 and ratio > 3:
        return "wider than a typical clean mix"
    return "about typical"


def get_results(path):
    """Analyse a track and return everything the report/web page needs."""
    classes, avg, per_section, mf = analyse(path)
    clean = pd.read_csv(DATA_FILE)
    clean = clean[clean["label"] == "clean"]
    ref = clean[["lowmid_150_500", "high_3k_8k", "bass_side_vs_mid"]].median()

    order = np.argsort(avg)[::-1]
    best, conf = classes[order[0]], float(avg[order[0]])
    second, p2 = classes[order[1]], float(avg[order[1]])
    if conf >= 0.7:
        conf_word = "high confidence"
    elif conf >= 0.5:
        conf_word = "moderate confidence"
    else:
        conf_word = "low confidence, so check this with your ears"

    measures = [
        {"name": "Low-mid energy (150-500 Hz)", "is_share": True,
         "value": float(mf["lowmid_150_500"]), "typical": float(ref["lowmid_150_500"]),
         "words": level_words(mf["lowmid_150_500"], ref["lowmid_150_500"])},
        {"name": "Upper-mid and high energy (3-8 kHz)", "is_share": True,
         "value": float(mf["high_3k_8k"]), "typical": float(ref["high_3k_8k"]),
         "words": level_words(mf["high_3k_8k"], ref["high_3k_8k"])},
        {"name": "Bass stereo width (side vs centre below 150 Hz)", "is_share": False,
         "value": float(mf["bass_side_vs_mid"]), "typical": float(ref["bass_side_vs_mid"]),
         "words": width_words(mf["bass_side_vs_mid"], ref["bass_side_vs_mid"])},
    ]
    return {
        "best": best, "headline": HEADLINE[best], "conf": conf,
        "conf_word": conf_word,
        "probs": {c: float(p) for c, p in zip(classes, avg)},
        "sections_total": len(per_section),
        "sections_best": per_section.count(best),
        "second": second if (p2 >= 0.25 and second != best) else None,
        "p2": p2, "measures": measures, "advice": ADVICE[best],
    }


def fmt_measure(m, key):
    return f"{m[key]:.0%}" if m["is_share"] else f"{m[key]:.3f}"


def format_report(name, r):
    lines = [
        f"MIX REPORT: {name}",
        f"Analysed {r['sections_total']} section(s) of up to {CLIP} seconds each.",
        "",
        f"Overall verdict: {r['headline']}",
        f"Confidence: {r['conf']:.0%} ({r['conf_word']})",
        f"Sections where this was the top call: "
        f"{r['sections_best']} of {r['sections_total']}",
    ]
    if r["second"]:
        lines.append(f"Also some signs of: {HEADLINE[r['second']]} ({r['p2']:.0%})")
    lines += ["", "What was measured"]
    for m in r["measures"]:
        lines.append(f"- {m['name']}: {fmt_measure(m, 'value')} "
                     f"(typical clean mix {fmt_measure(m, 'typical')}), {m['words']}")
    lines += ["", "What to try", r["advice"], "", "Note: " + LIMITS_NOTE]
    return "\n".join(lines)


def build_report(path):
    return format_report(os.path.basename(path), get_results(path))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: python analyser.py Tracks/my_song.wav')
    track = sys.argv[1]
    if not os.path.exists(track):
        sys.exit(f"Could not find the file: {track}")
    for needed in (MODEL_FILE, DATA_FILE):
        if not os.path.exists(needed):
            sys.exit(f"Missing {needed}. Run this from your project folder "
                     "after training the model in the notebook.")
    try:
        report = build_report(track)
    except AnalyserError as e:
        sys.exit(str(e))
    print("\n" + report + "\n")
    out = "report_" + os.path.splitext(os.path.basename(track))[0] + ".txt"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(report)
    print(f"(Saved as {out})")
