# SignSpeak — A–Z Hand Sign to English Web App

A beginner-friendly college project prototype with:
- Live webcam hand landmark detection using MediaPipe Tasks.
- A–Z letter classifier trained using samples collected from your own hand.
- Sentence builder (add letter, space, backspace, clear).
- Browser text-to-speech using the Web Speech API.
- Flask web interface.

## Important scope note
This is an educational prototype, not a complete sign-language translator. It learns from examples you collect. Many ASL alphabet signs are static, but **J and Z are motion-based** and cannot be reliably represented by a single still hand pose in this starter version. You may collect approximations for experimentation, but true J/Z recognition needs short video sequences and a temporal model. Sign languages also include grammar, facial expressions, and regional variation; spelling letters is not the same as translating full sign language.

## Requirements
- Windows 10/11, 64-bit
- Python 3.11 or 3.12 recommended
- Webcam
- Internet for installing packages, downloading the MediaPipe task model, and loading MediaPipe browser files from CDN

## Setup (Windows)
1. Extract the ZIP and open the `SignLanguage_AZ_Web_Project` folder in VS Code.
2. Open terminal in that folder.
3. Create and activate a virtual environment:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\activate
```

If `py -3.11` is unavailable, install Python 3.11 or 3.12 (64-bit). You can also use `python -m venv venv`.

If PowerShell blocks activation, use Command Prompt:
```cmd
venv\Scripts\activate.bat
```

4. Install libraries:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

5. Download the hand landmark model:
```bash
python setup_model.py
```

6. Start the website:
```bash
python app.py
```

7. Open this address in Chrome:
`http://127.0.0.1:5000`

Click **Start camera** and allow camera access.

## How to train it
1. Open the **Train A–Z** tab.
2. Select letter A.
3. Show the corresponding hand sign to the camera.
4. Click **Capture 20 samples**. Vary distance and angle slightly while keeping the same sign.
5. Repeat for every letter B through Z.
6. Collect at least 10 examples per letter; 25–40 or more per letter is recommended.
7. Click **Train A–Z model**.
8. Return to **Live translator**, show a sign, and click **Add letter to sentence**.
9. Use **Add space**, **Backspace**, and **Speak sentence**.

For better accuracy, collect samples in the same lighting and camera setup you will use during testing, and avoid changing the sign while a burst is being captured. Check that the selected letter is correct before capturing.

## Project architecture
- `app.py`: Flask routes, data storage, Random Forest training and prediction.
- `templates/index.html`: responsive web UI.
- `static/app.js`: webcam, MediaPipe landmark detection, sentence builder and speech.
- `static/style.css`: page styling.
- `setup_model.py`: downloads MediaPipe Hand Landmarker task file.
- `data/`: collected training examples (created as JSON files).

## Troubleshooting
- Camera requires `http://localhost` or `http://127.0.0.1` and browser camera permission.
- If the webcam is busy, close Teams/Zoom and reload.
- If the hand model does not load, check internet and rerun `python setup_model.py`.
- If GPU initialization fails, change `delegate: "GPU"` to `delegate: "CPU"` in `static/app.js`.
- If no letter is predicted, train the model first. A classifier cannot identify letters until you collect examples for all 26 classes.
- The prediction may be wrong if training samples are too few or signs look similar. Collect more varied examples.

## Suggested future improvements
- Use a temporal model (LSTM/1D CNN) on landmark sequences for J and Z.
- Add confidence thresholding and a prediction-stability timer.
- Evaluate on a separate test set and show a confusion matrix.
- Add sentence suggestions and multilingual text-to-speech.
