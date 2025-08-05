from flask import Flask, render_template, Response, jsonify
from tensorflow.keras.models import load_model
import cv2
import numpy as np
import requests

app = Flask(__name__)

# Load model
model = load_model("emotion_model.h5")
emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
emotion_keywords = {
    'Angry': "Lose Yourself Eminem",
    'Disgust': "Creep Radiohead",
    'Fear': "Demons Imagine Dragons",
    'Happy': "Happy Pharrell",
    'Sad': "Let Her Go Passenger",
    'Surprise': "Surprise Yourself Jack Garratt",
    'Neutral': "Let it Be Beatles"
}

# Spotify API
SPOTIFY_TOKEN = "YOUR_SPOTIFY_ACCESS_TOKEN"
def get_spotify_track(query):
    headers = {"Authorization": f"Bearer {SPOTIFY_TOKEN}"}
    params = {"q": query, "type": "track", "limit": 1}
    r = requests.get("https://api.spotify.com/v1/search", headers=headers, params=params)
    if r.status_code == 200:
        data = r.json()
        if data["tracks"]["items"]:
            t = data["tracks"]["items"][0]
            return {
                "name": t["name"],
                "artist": t["artists"][0]["name"],
                "url": t["external_urls"]["spotify"]
            }
    return None

# OpenCV
camera = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

last_emotion = None
last_song = None

def gen_frames():
    global last_emotion, last_song
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                roi = gray[y:y+h, x:x+w]
                roi = cv2.resize(roi, (48, 48)) / 255.0
                roi = roi.reshape(1, 48, 48, 1)

                pred = model.predict(roi)[0]
                idx = np.argmax(pred)
                emotion = emotions[idx]
                last_emotion = emotion

                # Suggest song
                keyword = emotion_keywords[emotion]
                last_song = get_spotify_track(keyword)

                cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
                cv2.putText(frame, emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/emotion')
def emotion():
    return jsonify({
        "emotion": last_emotion,
        "song": last_song
    })

if __name__ == "__main__":
    app.run(debug=True)
