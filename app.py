from flask import Flask, render_template, request
import pickle
import re

print("📌 Flask App Starting...")

app = Flask(__name__)

# Model & vectorizer load करा
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# काही common spam keywords
SPAM_KEYWORDS = [
    "win", "winner", "free", "prize", "money", "cash",
    "click", "offer", "gift", "lottery", "bonus",
    "urgent", "limited", "now", "credit", "loan",
    "transfer", "deal", "discount"
]

def calculate_spam_score(text: str):
    """सोप्पा spam score (0–100) काढणारा function."""
    text_lower = text.lower()
    matched_words = []

    for word in SPAM_KEYWORDS:
        if word in text_lower:
            matched_words.append(word)

    # base score (काही keyword सापडले तर)
    score = 0
    if matched_words:
        score = 40 + len(matched_words) * 10  # basic formula

    # link असेल तर score वाढवा
    if "http://" in text_lower or "https://" in text_lower:
        score += 20

    # खूप मोठा mail असेल आणि कमी spam शब्द → थोडा कमी score
    if len(text) > 400 and score < 60:
        score = 40

    # 0–100 मध्ये clamp करा
    score = max(0, min(100, score))

    # duplicate काढून टाका
    matched_words = sorted(set(matched_words))

    return score, matched_words


def highlight_spam_words(text: str, words):
    """spam words ला <span class="highlight"> मध्ये wrap करतो."""
    if not text or not words:
        return text

    highlighted = text
    for word in words:
        # शब्द case-insensitive highlight करायचा
        pattern = re.compile(re.escape(word), re.IGNORECASE)
        highlighted = pattern.sub(
            lambda m: f'<span class="highlight">{m.group(0)}</span>',
            highlighted
        )
    return highlighted


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    email_text = ""
    spam_score = None
    matched_words = []
    highlighted_email = None

    if request.method == "POST":
        email_text = request.form["email"]

        if email_text.strip() != "":
            # Model prediction
            email_numbers = vectorizer.transform([email_text])
            prediction = model.predict(email_numbers)[0]
            result = "SPAM 🚨" if prediction == 1 else "NORMAL ✅"

            # Spam score & matched words
            spam_score, matched_words = calculate_spam_score(email_text)

            # Highlight spam words in text
            highlighted_email = highlight_spam_words(email_text, matched_words)

    return render_template(
        "index.html",
        result=result,
        email_text=email_text,
        highlighted_email=highlighted_email,
        spam_score=spam_score,
        matched_words=matched_words
    )


if __name__ == "__main__":
    print("🚀 Running Flask at http://127.0.0.1:5000")
    app.run(debug=True)
