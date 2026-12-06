"""
TypeGuard demo application (back end).                    Owner: Azat

Run from the project folder:
    python3 -m uvicorn app.server:app
then open http://127.0.0.1:8000 in Chrome.

How it works:
  REGISTER  The user picks a username + password and types the password 15 times.
            We turn each typing into timing features (src/prepare_own_data.py),
            drop the first 3 as warm-up, and build the owner's profile with our
            final model, Manhattan scaled (src/baseline.py). The profile is SAVED
            to app/profiles/<username>.json - this file is the trained model.
  LOGIN     The password is checked first. If it is right, the saved profile is
            LOADED and the typing is scored. Score above the limit = "Suspicious".
  LEARNING  After every accepted login the new typing is added to the profile,
            because people get faster with practice (our own finding).
"""
import hashlib, json, os, re, secrets, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from baseline import ManhattanScaledDetector          # our final model
from prepare_own_data import try_to_features          # same features as in training

PROFILE_DIR = os.path.join(ROOT, "app", "profiles")
STATIC_DIR = os.path.join(ROOT, "app", "static")
ENROL_TRIES = 15        # how many times the password is typed when registering
WARMUP = 3              # first tries are practice and are not used
LIMIT_FACTOR = 1.5      # limit = 1.5 x the owner's typical score (chosen on our data)
MAX_SAMPLES = 25        # the profile keeps the owner's most recent tries

os.makedirs(PROFILE_DIR, exist_ok=True)
app = FastAPI(title="TypeGuard")


class Typing(BaseModel):
    typed: str
    events: list


class EnrolRequest(BaseModel):
    username: str
    samples: list[Typing]


class LoginRequest(BaseModel):
    username: str
    sample: Typing


# ---------- helpers ----------
def clean_name(name):
    name = name.strip().lower()
    if not re.fullmatch(r"[a-z0-9_]{2,20}", name):
        return None
    return name


def profile_path(user):
    return os.path.join(PROFILE_DIR, f"{user}.json")


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 100_000).hex()


def features(sample, n_keys):
    """Timing features of one typing, or None if the key events are incomplete."""
    f = try_to_features(sample["events"], n_keys)
    return None if f is None else np.array(list(f.values()))


def typical_score(samples):
    """Leave-one-out: how far is each owner try from the profile built on the others?"""
    X = np.array(samples)
    scores = [ManhattanScaledDetector().fit(np.delete(X, i, 0)).score(X[i:i + 1])[0] for i in range(len(X))]
    return float(np.median(scores))


def save_profile(user, prof):
    json.dump(prof, open(profile_path(user), "w"))


# ---------- API ----------
@app.get("/")
def home():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/users")
def users():
    return sorted(f[:-5] for f in os.listdir(PROFILE_DIR) if f.endswith(".json"))


@app.post("/api/enrol")
def enrol(req: EnrolRequest):
    user = clean_name(req.username)
    if not user:
        return {"ok": False, "message": "Username: 2–20 letters, digits or _ only."}
    if len(req.samples) < ENROL_TRIES:
        return {"ok": False, "message": f"Please type the password {ENROL_TRIES} times."}
    password = req.samples[0].typed
    if len(password) < 6:
        return {"ok": False, "message": "Password must have at least 6 characters."}
    if any(s.typed != password for s in req.samples):
        return {"ok": False, "message": "Not all tries were the same password. Please start again."}

    n_keys = len(password) + 1                      # characters + Enter
    feats = [features(s.model_dump(), n_keys) for s in req.samples[WARMUP:]]
    feats = [f.tolist() for f in feats if f is not None]
    if len(feats) < 8:
        return {"ok": False, "message": "Too many tries were incomplete. Please type a bit more calmly and try again."}

    salt = secrets.token_hex(16)
    prof = {"username": user, "salt": salt, "password_hash": hash_password(password, salt),
            "n_keys": n_keys, "samples": feats, "typical": typical_score(feats)}
    save_profile(user, prof)
    return {"ok": True, "message": f"Profile for '{user}' saved ({len(feats)} typing samples). You can log in now."}


@app.post("/api/login")
def login(req: LoginRequest):
    user = clean_name(req.username)
    if not user or not os.path.exists(profile_path(user)):
        return {"status": "unknown_user", "message": "No such user. Register first."}
    prof = json.load(open(profile_path(user)))                       # load the saved model

    if hash_password(req.sample.typed, prof["salt"]) != prof["password_hash"]:
        return {"status": "wrong_password", "message": "Wrong password."}

    x = features(req.sample.model_dump(), prof["n_keys"])
    if x is None:
        return {"status": "bad_input", "message": "Some key presses were not recorded. Please type it again."}

    model = ManhattanScaledDetector().fit(np.array(prof["samples"]))
    score = float(model.score(x[None, :])[0])
    limit = LIMIT_FACTOR * prof["typical"]

    if score <= limit:
        prof["samples"] = (prof["samples"] + [x.tolist()])[-MAX_SAMPLES:]   # keep learning the owner
        prof["typical"] = typical_score(prof["samples"])
        save_profile(user, prof)
        return {"status": "granted", "score": round(score, 1), "limit": round(limit, 1),
                "message": "Access granted – the typing rhythm matches the owner."}
    return {"status": "suspicious", "score": round(score, 1), "limit": round(limit, 1),
            "message": "Password is correct, but the typing rhythm does NOT match the owner. Extra verification required."}
