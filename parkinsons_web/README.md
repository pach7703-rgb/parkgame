# Parkinson's Screening Game – Web Version

Touch-friendly version of the game. One Flask service serves the page and the `/predict` API.
Your original trained models (`models/*.joblib`) and artwork are reused unchanged.

## Run locally
    pip install -r requirements.txt
    python app.py          # open http://localhost:5000  (phone on same Wi-Fi: http://<your-PC-IP>:5000)

## Deploy (free) on Render
1. Create a GitHub repo and push this folder (`git init`, `git add .`, `git commit`, `git push`).
2. render.com -> New -> Web Service -> pick the repo. It reads `render.yaml` automatically
   (build: `pip install -r requirements.txt`, start: `gunicorn app:app`).
3. Wait for the build; open the `https://...onrender.com` link on any phone or laptop.
Note: the free tier sleeps when idle, so the first load can take ~30-60 s.

## Notes
- `requirements.txt` pins the same scikit-learn / scikit-image versions the models were trained with.
- The drawing canvas is 760x440 with a width-4 dark line, matching the original game so the model sees the same kind of image.
- Experimental prototype, not a medical diagnosis. Drawings are analysed in memory and not stored.
