
import json
import nltk
import streamlit as st

from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="University FAQ Assistant",
    page_icon="🎓",
    layout="centered"
)


@st.cache_resource
def load_nlp():
    try:
        words = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        words = set(stopwords.words("english"))

    return RegexpTokenizer(r"\w+"), words


tokenizer, stop_words = load_nlp()


def preprocess(text):
    tokens = tokenizer.tokenize(text.lower())
    return " ".join(
        word for word in tokens
        if word not in stop_words and len(word) > 1
    )


@st.cache_data
def load_faqs():
    with open("faqs.json", "r", encoding="utf-8") as file:
        return json.load(file)


faqs = load_faqs()

questions = [faq["question"] for faq in faqs]
processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(processed_questions)


def get_answer(user_question):
    cleaned_question = user_question.lower().strip()

    greeting_words = [
        "hello", "hi", "hey", "hello there",
        "hi there", "hey there", "good morning",
        "good afternoon", "good evening"
    ]

    if cleaned_question in greeting_words:
        return (
            "Hello! 👋 Welcome to the University FAQ Assistant. "
            "How can I help you with admission, tuition fees, "
            "scholarships, courses, or university facilities?",
            None,
            1.0
        )

    help_phrases = [
        "can you help me",
        "help me",
        "what can you do",
        "how can you help me",
        "what can you help me with",
        "i need help"
    ]

    if cleaned_question in help_phrases:
        return (
            "Of course! 😊 I can help you with university admission, "
            "application requirements, tuition fees, scholarships, "
            "academic programs, examinations, and campus facilities. "
            "What would you like to know?",
            None,
            1.0
        )

    if cleaned_question in [
        "thanks", "thank you", "thank you so much", "thanks a lot"
    ]:
        return (
            "You're welcome! 😊 Feel free to ask me "
            "if you have any other university-related questions.",
            None,
            1.0
        )

    if cleaned_question in ["bye", "goodbye", "see you"]:
        return (
            "Goodbye! 👋 Thank you for using the University FAQ Assistant. "
            "Have a great day!",
            None,
            1.0
        )

    processed_input = preprocess(user_question)

    if not processed_input.strip():
        return "Please enter a meaningful question.", None, 0

    user_vector = vectorizer.transform([processed_input])
    similarities = cosine_similarity(user_vector, faq_vectors)[0]

    best_index = similarities.argmax()
    best_score = float(similarities[best_index])

    if best_score < 0.15:
        return (
            "Sorry, I couldn't find a suitable answer. "
            "Try asking about admission, tuition fees, scholarships, "
            "courses, examinations, or university facilities.",
            None,
            best_score
        )

    return (
        faqs[best_index]["answer"],
        faqs[best_index]["question"],
        best_score
    )


st.markdown(
    """
    <style>
    .main {
        max-width: 850px;
        padding-top: 2rem;
    }

    .hero {
        text-align: center;
        padding: 25px 15px;
        border-radius: 16px;
        background: linear-gradient(135deg, #eaf2ff, #f3eaff);
        margin-bottom: 20px;
    }

    .hero h1 {
        color: #243b65;
        margin-bottom: 8px;
    }

    .hero p {
        color: #53627c;
        font-size: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="hero">
        <h1>🎓 University FAQ Assistant</h1>
        <p>Your smart assistant for university admission and academic questions.</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.write(
    "Hello! I'm your University Help Desk Assistant. "
    "Ask me about admission, tuition, scholarships, courses, "
    "examinations, or campus facilities."
)

with st.expander("💡 Example Questions"):
    st.markdown(
        """
        - How can I apply for admission?
        - What documents are required?
        - Are scholarships available?
        - How much is the tuition fee?
        - How can I check examination results?
        - Does the university provide hostel facilities?
        """
    )

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Welcome! How can I help you today?"
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Type your university question here..."):

    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    answer, matched_question, score = get_answer(prompt)

    with st.chat_message("assistant"):
        st.markdown(answer)

        if matched_question:
            with st.expander("🔎 Matching Information"):
                st.write("Matched FAQ:", matched_question)
                st.write(f"Similarity Score: {score:.2%}")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )

if st.button("🗑️ Clear Chat", use_container_width=True):
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Welcome! How can I help you today?"
        }
    ]
    st.rerun()

st.divider()

st.caption("CodeAlpha AI Internship | University FAQ Chatbot")
st.caption("Powered by NLTK, TF-IDF and Cosine Similarity")
