# TypeGuard demo app

A login page that checks **who** is typing the password, not only **what** is typed.

## Run it (from the project folder)

```
python3 -m pip install -r requirements.txt      # once
python3 -m uvicorn app.server:app
```
Windows: use `python` instead of `python3`.

Then open **http://127.0.0.1:8000** in Chrome. Stop the server with `Ctrl + C`.

## Demo script

1. **Register:** choose a username and a password (6+ characters) and type it **15 times** at your normal speed, pressing Enter after each.
   The first 3 tries are warm-up. The other 12 build your profile, which is saved to `app/profiles/<username>.json`.
2. **Log in as the owner:** type the password once. You should get **"✓ Access granted"**.
3. **Log in as an impostor:** tell someone else the password and let them type it. They should get
   **"✗ Suspicious login – password is correct, but the typing rhythm does not match"**.
4. A wrong password gives **"Wrong password"**. A Backspace clears the box and you type again.

## How it decides

- Model: our own **Manhattan scaled** detector (`src/baseline.py`), the best fair model in our comparison.
- Features: the same 31-style timing features as in training (`src/prepare_own_data.py`).
- Limit: 1.5 × the owner's typical difference score (chosen on our collected data:
  about 17% of owner logins flagged and about 20% of impostors let in at this setting –
  most impostors score 2–3× higher than the owner).
- After every accepted login the profile is updated with the new typing, because people
  get faster with practice (one of our findings).

`app/profiles/` is not uploaded to GitHub (it holds password hashes and personal typing data).
