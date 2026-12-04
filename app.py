import html as html_lib
import os
import pickle

from flask import Flask, jsonify, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules"}

# Below this confidence the review is shown as "Mixed" instead of a hard label
MIXED_THRESHOLD = 60.0
MAX_CHARS = 5000


def list_repo_files():
    """Every file Render can see in the deployed repo (used for helpful error messages)."""
    found = []
    for root, dirs, files in os.walk(BASE_DIR):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            found.append(os.path.relpath(os.path.join(root, f), BASE_DIR))
    return sorted(found)


def find_file(name):
    """Find a file by name anywhere in the repo, ignoring upper/lower case."""
    for root, dirs, files in os.walk(BASE_DIR):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            if f.lower() == name.lower():
                return os.path.join(root, f)
    return None


def load_pickle(name):
    path = find_file(name)
    if path is None:
        raise FileNotFoundError(f"{name} was not found in the deployed repo.")
    with open(path, "rb") as f:
        return pickle.load(f)


vectorizer = None
model = None
CLASSES = []
POS_IDX = 0
LOAD_ERROR = None

try:
    vectorizer = load_pickle("vectorizer.pkl")
    model = load_pickle("sentiment.pkl")
    CLASSES = [str(c) for c in model.classes_]  # e.g. ['negative', 'positive']

    POS_IDX = len(CLASSES) - 1  # default: last class is "positive"
    for i, label in enumerate(CLASSES):
        if label.strip().lower() in {"positive", "pos", "1", "1.0", "good", "true"}:
            POS_IDX = i
            break
except Exception as exc:  # keep the server alive so the problem is visible in the browser
    LOAD_ERROR = f"{type(exc).__name__}: {exc}"
    app.logger.error("Model loading failed: %s", LOAD_ERROR)
    app.logger.error("Files in repo: %s", list_repo_files())


def analyze(text):
    features = vectorizer.transform([text])
    proba = model.predict_proba(features)[0]

    positive = float(proba[POS_IDX]) * 100
    negative = 100.0 - positive

    if positive >= negative:
        label, confidence = "Positive", positive
    else:
        label, confidence = "Negative", negative

    if confidence < MIXED_THRESHOLD:
        label = "Mixed"

    return {
        "label": label,
        "confidence": round(confidence, 1),
        "positive": round(positive, 1),
        "negative": round(negative, 1),
    }


def error_page():
    files = "".join(f"<li>{html_lib.escape(f)}</li>" for f in list_repo_files()) or "<li>(none)</li>"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Setup needed</title>
<style>body{{font-family:system-ui,sans-serif;max-width:680px;margin:40px auto;padding:0 18px;color:#172033;line-height:1.55}}
code{{background:#eef1f6;padding:2px 6px;border-radius:6px}}li{{margin:2px 0}}</style></head><body>
<h1>The model files could not be loaded</h1>
<p><code>{html_lib.escape(LOAD_ERROR)}</code></p>
<p>Make sure <code>sentiment.pkl</code> and <code>vectorizer.pkl</code> are committed to your GitHub repo,
then redeploy. These are the files Render can see:</p>
<ul>{files}</ul></body></html>"""


@app.route("/")
def home():
    if LOAD_ERROR:
        return error_page(), 500
    return HTML


@app.route("/predict", methods=["POST"])
def predict():
    if LOAD_ERROR:
        return jsonify({"error": "The model is not loaded on the server yet."}), 503

    data = request.get_json(silent=True) or {}
    text = (data.get("review") or "").strip()

    if not text:
        return jsonify({"error": "Write a review first, then press Analyze."}), 400
    if len(text) > MAX_CHARS:
        return jsonify({"error": f"Reviews can be up to {MAX_CHARS} characters."}), 400

    try:
        return jsonify(analyze(text))
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Something went wrong while analyzing this review."}), 500


@app.route("/health")
def health():
    if LOAD_ERROR:
        return jsonify({"status": "error", "detail": LOAD_ERROR, "files": list_repo_files()}), 500
    return jsonify({"status": "ok"})


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Review Sentiment Analyzer</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=DM+Sans:wght@400;500;700&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #eef1f6;
    --surface: #ffffff;
    --ink: #172033;
    --muted: #5d6a82;
    --line: #dbe1ec;
    --pos: #0e8a6a;
    --pos-soft: #dff5ee;
    --neg: #d23f5a;
    --neg-soft: #fbe5ea;
    --mix: #b9791a;
    --mix-soft: #fbefd9;
    --accent: #3a49d6;
    --radius: 18px;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; }
  body {
    min-height: 100vh;
    background: var(--bg);
    color: var(--ink);
    font-family: "DM Sans", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    line-height: 1.55;
    display: flex;
    justify-content: center;
    padding: 40px 18px 56px;
  }
  .wrap { width: 100%; max-width: 720px; }

  header { margin-bottom: 26px; }
  h1 {
    font-family: "Bricolage Grotesque", "DM Sans", sans-serif;
    font-weight: 700;
    font-size: clamp(2rem, 5vw, 2.9rem);
    line-height: 1.08;
    letter-spacing: -0.02em;
    margin: 0 0 10px;
  }
  header p { margin: 0; color: var(--muted); max-width: 52ch; font-size: 1.05rem; }

  .card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 22px;
    box-shadow: 0 1px 2px rgba(23, 32, 51, .05), 0 12px 32px -18px rgba(23, 32, 51, .25);
  }
  label { display: block; font-weight: 700; margin-bottom: 8px; }
  textarea {
    width: 100%;
    min-height: 150px;
    resize: vertical;
    border: 1.5px solid var(--line);
    border-radius: 12px;
    padding: 14px 16px;
    font: inherit;
    color: var(--ink);
    background: #fbfcfe;
    transition: border-color .15s, box-shadow .15s;
  }
  textarea::placeholder { color: #98a3b8; }
  textarea:focus {
    outline: none;
    border-color: var(--accent);
    box-shadow: 0 0 0 4px rgba(58, 73, 214, .15);
  }
  .row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-top: 14px;
    flex-wrap: wrap;
  }
  .count { color: var(--muted); font-size: .9rem; }
  .actions { display: flex; gap: 10px; }
  button {
    font: inherit;
    font-weight: 700;
    border-radius: 12px;
    padding: 12px 22px;
    cursor: pointer;
    border: 1.5px solid transparent;
    transition: transform .1s, background .15s, border-color .15s;
  }
  button:focus-visible, .chip:focus-visible { outline: 3px solid rgba(58, 73, 214, .45); outline-offset: 2px; }
  .primary { background: var(--accent); color: #fff; }
  .primary:hover { background: #2f3dc0; }
  .primary:active { transform: translateY(1px); }
  .primary:disabled { opacity: .65; cursor: wait; }
  .ghost { background: transparent; color: var(--muted); border-color: var(--line); }
  .ghost:hover { border-color: var(--muted); color: var(--ink); }

  .try { margin-top: 18px; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .try span { color: var(--muted); font-size: .92rem; margin-right: 2px; }
  .chip {
    font: inherit;
    font-size: .9rem;
    font-weight: 500;
    background: #f3f5fb;
    color: var(--ink);
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 6px 13px;
    cursor: pointer;
  }
  .chip:hover { border-color: var(--accent); }

  .error {
    display: none;
    margin-top: 16px;
    padding: 12px 14px;
    border-radius: 12px;
    background: var(--neg-soft);
    color: #8f2236;
    font-weight: 500;
  }

  /* Result */
  .result { display: none; margin-top: 22px; }
  .result.show { display: block; animation: reveal .35s ease-out; }
  @keyframes reveal { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }

  .verdict { display: flex; align-items: baseline; justify-content: space-between; gap: 14px; flex-wrap: wrap; }
  .verdict h2 {
    font-family: "Bricolage Grotesque", "DM Sans", sans-serif;
    font-size: clamp(1.8rem, 5vw, 2.4rem);
    margin: 0;
    letter-spacing: -0.02em;
  }
  .verdict .score { font-size: 1.05rem; color: var(--muted); }
  .verdict .score strong { color: var(--ink); font-size: 1.35rem; }

  .result.positive h2 { color: var(--pos); }
  .result.negative h2 { color: var(--neg); }
  .result.mixed h2 { color: var(--mix); }

  /* The spectrum: where this review sits between negative and positive */
  .spectrum { margin: 26px 4px 8px; }
  .track {
    position: relative;
    height: 14px;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--neg) 0%, #e7c9a0 50%, var(--pos) 100%);
  }
  .marker {
    position: absolute;
    top: 50%;
    left: 50%;
    width: 28px;
    height: 28px;
    margin: -14px 0 0 -14px;
    border-radius: 50%;
    background: #fff;
    border: 4px solid var(--ink);
    box-shadow: 0 4px 10px rgba(23, 32, 51, .3);
    transition: left .8s cubic-bezier(.2, .9, .25, 1);
  }
  .ends { display: flex; justify-content: space-between; margin-top: 12px; font-weight: 700; font-size: .95rem; }
  .ends .n { color: var(--neg); }
  .ends .p { color: var(--pos); }

  .split { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 20px; }
  .stat { border-radius: 14px; padding: 14px 16px; }
  .stat.p { background: var(--pos-soft); }
  .stat.n { background: var(--neg-soft); }
  .stat b { display: block; font-family: "Bricolage Grotesque", "DM Sans", sans-serif; font-size: 1.9rem; line-height: 1.1; }
  .stat.p b { color: var(--pos); }
  .stat.n b { color: var(--neg); }
  .stat small { color: var(--muted); font-size: .92rem; }
  .note { margin: 16px 0 0; color: var(--muted); font-size: .9rem; }

  footer { margin-top: 22px; color: var(--muted); font-size: .88rem; }

  @media (max-width: 480px) {
    body { padding: 26px 14px 40px; }
    .card { padding: 16px; }
    .actions { width: 100%; }
    .actions button { flex: 1; }
  }
  @media (prefers-reduced-motion: reduce) {
    .result.show { animation: none; }
    .marker { transition: none; }
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>How does this review feel?</h1>
    <p>Paste a product, movie, or service review and see whether it reads as positive or negative, with a score.</p>
  </header>

  <main class="card">
    <label for="review">Your review</label>
    <textarea id="review" maxlength="5000" placeholder="The battery lasts all day and the screen is gorgeous, totally worth the price."></textarea>

    <div class="row">
      <span class="count" id="count">0 / 5000</span>
      <div class="actions">
        <button class="ghost" id="clear" type="button">Clear</button>
        <button class="primary" id="analyze" type="button">Analyze review</button>
      </div>
    </div>

    <div class="try">
      <span>Try an example:</span>
      <button class="chip" type="button" data-text="I absolutely loved this! The quality is amazing and it arrived earlier than expected. Highly recommend.">Glowing</button>
      <button class="chip" type="button" data-text="Terrible experience. It stopped working after two days and customer support never replied. Complete waste of money.">Disappointed</button>
      <button class="chip" type="button" data-text="The design is nice but the battery life is poor and the app keeps crashing.">Mixed bag</button>
    </div>

    <div class="error" id="error" role="alert"></div>

    <section class="result" id="result" aria-live="polite">
      <div class="verdict">
        <h2 id="label">Positive</h2>
        <div class="score"><strong id="confidence">0%</strong> confidence</div>
      </div>

      <div class="spectrum">
        <div class="track"><div class="marker" id="marker"></div></div>
        <div class="ends"><span class="n">Negative</span><span class="p">Positive</span></div>
      </div>

      <div class="split">
        <div class="stat p"><b id="posScore">0%</b><small>Positive score</small></div>
        <div class="stat n"><b id="negScore">0%</b><small>Negative score</small></div>
      </div>
      <p class="note" id="note"></p>
    </section>
  </main>

  <footer>Predictions come from a machine learning model and can be wrong, especially with sarcasm or very short text.</footer>
</div>

<script>
  const $ = (id) => document.getElementById(id);
  const review = $("review"), analyzeBtn = $("analyze"), clearBtn = $("clear");
  const errorBox = $("error"), result = $("result");

  review.addEventListener("input", () => { $("count").textContent = review.value.length + " / 5000"; });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      review.value = chip.dataset.text;
      review.dispatchEvent(new Event("input"));
      analyze();
    });
  });

  clearBtn.addEventListener("click", () => {
    review.value = "";
    review.dispatchEvent(new Event("input"));
    errorBox.style.display = "none";
    result.classList.remove("show");
    result.style.display = "none";
    review.focus();
  });

  review.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") analyze();
  });
  analyzeBtn.addEventListener("click", analyze);

  function showError(msg) {
    result.classList.remove("show");
    result.style.display = "none";
    errorBox.textContent = msg;
    errorBox.style.display = "block";
  }

  async function analyze() {
    errorBox.style.display = "none";
    const text = review.value.trim();
    if (!text) { showError("Write a review first, then press Analyze."); return; }

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analyzing...";

    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ review: text })
      });
      const data = await res.json();
      if (!res.ok) { showError(data.error || "Could not analyze this review."); return; }
      render(data);
    } catch (err) {
      showError("Could not reach the server. Check your connection and try again.");
    } finally {
      analyzeBtn.disabled = false;
      analyzeBtn.textContent = "Analyze review";
    }
  }

  function render(d) {
    const kind = d.label.toLowerCase();
    result.className = "result " + kind;
    result.style.display = "block";
    void result.offsetWidth;            // restart the reveal animation
    result.classList.add("show");

    $("label").textContent = d.label;
    $("confidence").textContent = d.confidence + "%";
    $("posScore").textContent = d.positive + "%";
    $("negScore").textContent = d.negative + "%";

    const notes = {
      positive: "The wording in this review leans positive.",
      negative: "The wording in this review leans negative.",
      mixed: "The model is not sure. This review has both positive and negative signals."
    };
    $("note").textContent = notes[kind];

    const marker = $("marker");
    marker.style.left = "50%";
    requestAnimationFrame(() => requestAnimationFrame(() => {
      marker.style.left = Math.min(97, Math.max(3, d.positive)) + "%";
    }));
  }
</script>
</body>
</html>
"""


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
