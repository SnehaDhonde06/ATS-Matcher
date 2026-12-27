from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk import word_tokenize
from string import punctuation
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from flask import *

from google import genai
from dotenv import load_dotenv
import os

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
model = "gemini-3.5-flash-lite"

resume_context = ""
jd_context = ""

wnl = WordNetLemmatizer()
tv = TfidfVectorizer()   #value decrease krta hai

def cleaner(text):
    text = text.lower()
    text = word_tokenize(text)
    text = [x for x in text if x not in punctuation]
    text = [x for x in text if x not in stopwords.words("english")]
    text = [wnl.lemmatize(x) for x in text]
    text = ",".join(text)
    return text

def extractPDF(pdf):
    reader = PdfReader(pdf)
    text = ""
    for page in reader.pages:
         text = text + page.extract_text()
    return text
   

app = Flask(__name__)
@app.route("/",methods=["GET","POST"])
def home():
    if request.method == "POST":
        resume_pdf = request.files.get("resume_pdf")
        jd_pdf = request.files.get("jd_pdf")

        resume_text = extractPDF(resume_pdf)
        jd_text = extractPDF(jd_pdf)

        clean_resume = cleaner(resume_text)
        clean_jd = cleaner(jd_text)

        vectors = tv.fit_transform([clean_resume,clean_jd])
        vector1 = vectors[0]
        vector2 = vectors[1]

        cs = cosine_similarity(vector1,vector2)
        cs = cs[0][0]
        cs = round(cs*100,2)
        msg = "Score is "+str(cs)
        return render_template("home.html",msg=msg)
    
    else:
        return render_template("home.html")


@app.route("/chat", methods=["POST"])
def chatbot():
    try:
        user_message = request.json.get("message")

        prompt = f"""
        You are an AI Resume Assistant.

        Resume:
        {resume_context[:12000]}

        Job Description:
        {jd_context[:12000]}

        User Question:
        {user_message}

        Answer clearly and professionally.
        Help the user improve their resume according to the job description.
        """

        response = client.models.generate_content(
            model=model,
            contents=prompt
        )

        return jsonify({"reply": response.text})

    except Exception as e:
        return jsonify({"reply": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True,use_reloader=True)        