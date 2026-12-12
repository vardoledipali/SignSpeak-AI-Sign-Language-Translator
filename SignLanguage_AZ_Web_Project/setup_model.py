from pathlib import Path
import urllib.request

# MediaPipe Hand Landmarker task model used by the browser.
url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
target = Path("static/hand_landmarker.task")
target.parent.mkdir(exist_ok=True)

if target.exists():
    print("Hand Landmarker model already exists.")
else:
    print("Downloading hand landmark model...")
    urllib.request.urlretrieve(url, target)
    print("Downloaded:", target)
