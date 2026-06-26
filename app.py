from flask import Flask, render_template, request, redirect, url_for,send_from_directory
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import os
from werkzeug.utils import secure_filename
from src.brain_of_doctor import encode_image, analyze_image_with_query
from src.voice_of_patient import transcribe_with_groq
from src.voice_of_doctor import text_to_speech_with_elevenlabs, text_to_speech_with_gtts
from dotenv import load_dotenv

load_dotenv() 
# Initialize Flask app
app = Flask(__name__)

app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['OUTPUT_FOLDER'] = 'static/outputs'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# System prompt for AI Doctor
system_prompt = """You have to act as a professional doctor, i know you are not but this is for learning purpose. 
What's in this image?. Do you find anything wrong with it medically? 
If you make a differential, suggest some remedies for them. Donot add any numbers or special characters in 
your response. Your response should be in one long paragraph. Also always answer as if you are answering to a real person.
Donot say 'In the image I see' but say 'With what I see, I think you have ....'
Dont respond as an AI model in markdown, your answer should mimic that of an actual doctor not an AI bot, 
Keep your answer concise (max 2 sentences). No preamble, start your answer right away please"""

# Load the model
MODEL_PATH = "Model\pneumonia_classification_model.keras"
model = load_model(MODEL_PATH)

# Set the upload folder
UPLOAD_FOLDER = "static/uploaded_images"
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Class labels
CLASSES = {0: 'NORMAL', 1: 'PNEUMONIA'}

# Home route
@app.route('/')
def index():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded", 400

    file = request.files['file']

    if file.filename == '':
        return "No selected file", 400

    # Save the uploaded image
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(file_path)

    # Preprocess the image
    img = load_img(file_path, target_size=(150, 150))  # Adjust size to match model input
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Make predictions
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions, axis=1)[0]
    predicted_label = CLASSES[predicted_class]
    prediction_percentage = float(np.max(predictions) * 100)

    # Render the results
    return render_template('result.html', 
                           label=predicted_label, 
                           percentage=prediction_percentage,
                           image_path=file_path)
@app.route('/predict-form')
def predict_form():
    return render_template('predict.html')

# ------------------- AI Doctor Tool -------------------

@app.route('/ai-doctor', methods=['GET', 'POST'])
def ai_doctor():
    if request.method == 'POST':
        audio_file = request.files.get('audio')
        image_file = request.files.get('image')

        audio_path, image_path = None, None

        if audio_file:
            audio_filename = secure_filename(audio_file.filename)
            audio_path = os.path.join(app.config['UPLOAD_FOLDER'], audio_filename)
            audio_file.save(audio_path)

        if image_file:
            image_filename = secure_filename(image_file.filename)
            image_path = os.path.join(app.config['UPLOAD_FOLDER'], image_filename)
            image_file.save(image_path)

        stt_output = transcribe_with_groq(
            GROQ_API_KEY=os.environ.get("GROQ_API_KEY"),
            audio_filepath=audio_path,
            stt_model="whisper-large-v3"
        )

        if image_path:
            encoded = encode_image(image_path)
            query = system_prompt + stt_output
            doctor_response = analyze_image_with_query(
                query=query,
                encoded_image=encoded,
                model="meta-llama/llama-4-scout-17b-16e-instruct"
            )
        else:
            doctor_response = "No image provided for me to analyze"

        output_audio_path = os.path.abspath(os.path.join("static", "outputs", "final.mp3"))

        if os.path.exists(output_audio_path):
            try:
                os.remove(output_audio_path)
            except PermissionError:
                print("Audio file is currently in use.")

        text_to_speech_with_gtts(input_text=doctor_response, output_filepath=output_audio_path)

        return render_template("ai_doctor/index.html",
                               stt_output=stt_output,
                               doctor_response=doctor_response,
                               audio_output="static/outputs/final.mp3")

    return render_template("ai_doctor/index.html")

@app.route('/outputs/<filename>')
def serve_output_audio(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)

if __name__ == '__main__':
    app.run(host='0.0.0.0',port=8000,debug=True)
