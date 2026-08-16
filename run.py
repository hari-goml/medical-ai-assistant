import os
from flask import Flask, render_template
from dotenv import load_dotenv
from flask_cors import CORS

from app.api.chat import chat_bp

load_dotenv()

app = Flask(__name__)
CORS(app, origins=["*"])

app.register_blueprint(chat_bp, url_prefix='/api')

@app.route("/")
def index():
    return render_template('web.html')

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=8080, debug=True)