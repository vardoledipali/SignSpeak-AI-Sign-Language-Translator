
import {
  HandLandmarker,
  FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/vision_bundle.mjs";

// -------------------- ELEMENTS --------------------

const $ = (id) => document.getElementById(id);

const video = $("video");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");

let stream = null;
let landmarker = null;
let latestLandmarks = null;
let lastVideoTime = -1;

let currentPrediction = "";
let sentence = "";
let counts = {};
let burstTimer = null;
let predictBusy = false;

const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");

// -------------------- LETTER DROPDOWN --------------------

letters.forEach(letter => {
  $("letterSelect").add(new Option(letter, letter));
});

// -------------------- TABS --------------------

document.querySelectorAll(".tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab,.panel").forEach(el => {
      el.classList.remove("active");
    });

    btn.classList.add("active");
    $(btn.dataset.tab).classList.add("active");
  });
});

// -------------------- INITIALIZE MEDIAPIPE --------------------

async function initLandmarker() {
  if (landmarker) return;

  $("cameraState").textContent = "Loading AI model...";

  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
  );

  landmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "/static/hand_landmarker.task",
      delegate: "CPU"
    },
    runningMode: "VIDEO",
    numHands: 1
  });
}

// -------------------- START CAMERA --------------------

$("startCamera").addEventListener("click", async () => {
  try {
    $("startCamera").disabled = true;
    $("cameraState").textContent = "Starting camera...";

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Camera is not supported. Open the website using localhost.");
    }

    await initLandmarker();

    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: 1280,
        height: 720
      },
      audio: false
    });

    video.srcObject = stream;
    await video.play();

    $("cameraPlaceholder").style.display = "none";
    $("cameraState").textContent = "Camera on";

    $("stopCamera").disabled = false;
    $("captureOne").disabled = false;
    $("captureBurst").disabled = false;

    lastVideoTime = -1;
    requestAnimationFrame(loop);

  } catch (err) {
    console.error("Camera initialization error:", err);

    $("trainStatus").textContent =
      "Camera/model error: " + err.message;

    $("cameraState").textContent = "Camera error";
    $("startCamera").disabled = false;

    if (stream) {
      stream.getTracks().forEach(track => track.stop());
      stream = null;
    }
  }
});

// -------------------- STOP CAMERA --------------------

$("stopCamera").addEventListener("click", stopCamera);

function stopCamera() {
  if (stream) {
    stream.getTracks().forEach(track => track.stop());
  }

  stream = null;
  video.srcObject = null;
  latestLandmarks = null;

  $("cameraState").textContent = "Camera off";
  $("cameraPlaceholder").style.display = "block";

  $("startCamera").disabled = false;
  $("stopCamera").disabled = true;
  $("captureOne").disabled = true;
  $("captureBurst").disabled = true;

  if (burstTimer) {
    clearInterval(burstTimer);
    burstTimer = null;
  }

  $("captureBurst").textContent = "Capture 20 samples";

  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

// -------------------- LIVE CAMERA LOOP --------------------

function loop() {
  if (!stream) return;

  if (
    video.readyState >= 2 &&
    video.currentTime !== lastVideoTime
  ) {
    lastVideoTime = video.currentTime;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const result = landmarker.detectForVideo(
      video,
      performance.now()
    );

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    latestLandmarks = result.landmarks?.[0] || null;

    if (latestLandmarks) {
      drawHand(latestLandmarks);
      maybePredict(latestLandmarks);
    } else {
      $("detectedLetter").textContent = "—";
      $("confidence").textContent = "Show one hand in the camera.";

      currentPrediction = "";
      $("addLetter").disabled = true;
    }
  }

  requestAnimationFrame(loop);
}

// -------------------- DRAW HAND LANDMARKS --------------------

function drawHand(points) {
  const links = [
    [0,1],[1,2],[2,3],[3,4],
    [0,5],[5,6],[6,7],[7,8],
    [5,9],[9,10],[10,11],[11,12],
    [9,13],[13,14],[14,15],[15,16],
    [13,17],[17,18],[18,19],[19,20],
    [0,17]
  ];

  ctx.lineWidth = Math.max(3, canvas.width / 250);
  ctx.strokeStyle = "#8cf0bd";
  ctx.fillStyle = "#ffffff";

  links.forEach(([a, b]) => {
    ctx.beginPath();

    ctx.moveTo(
      points[a].x * canvas.width,
      points[a].y * canvas.height
    );

    ctx.lineTo(
      points[b].x * canvas.width,
      points[b].y * canvas.height
    );

    ctx.stroke();
  });

  points.forEach(p => {
    ctx.beginPath();

    ctx.arc(
      p.x * canvas.width,
      p.y * canvas.height,
      Math.max(3, canvas.width / 180),
      0,
      Math.PI * 2
    );

    ctx.fill();
  });
}

// -------------------- FEATURE EXTRACTION --------------------

function featurePoints(points) {
  return points.map(p => [p.x, p.y, p.z]);
}

// -------------------- PREDICT LETTER --------------------

async function maybePredict(points) {
  if (predictBusy) return;

  predictBusy = true;

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        landmarks: featurePoints(points)
      })
    });

    const data = await response.json();

    if (response.ok) {
      currentPrediction = data.letter;

      $("detectedLetter").textContent = data.letter;

      $("confidence").textContent =
        `Model confidence: ${(data.confidence * 100).toFixed(1)}%`;

      $("addLetter").disabled = false;

    } else {
      $("detectedLetter").textContent = "—";
      $("confidence").textContent =
        "Train your model in the Train A–Z tab.";

      $("addLetter").disabled = true;
    }

  } catch (err) {
    console.error("Prediction error:", err);
  } finally {
    predictBusy = false;
  }
}

// -------------------- CAPTURE ONE SAMPLE --------------------

$("captureOne").addEventListener("click", captureSample);

async function captureSample() {
  const letter = $("letterSelect").value;

  if (!latestLandmarks) {
    $("trainStatus").textContent =
      "No hand detected. Show your hand first.";
    return;
  }

  try {
    const response = await fetch("/api/sample", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        letter,
        landmarks: featurePoints(latestLandmarks)
      })
    });

    const data = await response.json();

    if (response.ok) {
      $("trainStatus").textContent =
        `Saved sample ${data.count} for letter ${letter}.`;

      await loadCounts();

    } else {
      $("trainStatus").textContent =
        data.error || "Could not save sample.";
    }

  } catch (err) {
    $("trainStatus").textContent =
      "Sample error: " + err.message;
  }
}

// -------------------- CAPTURE 20 SAMPLES --------------------

$("captureBurst").addEventListener("click", () => {

  if (burstTimer) {
    clearInterval(burstTimer);
    burstTimer = null;

    $("captureBurst").textContent = "Capture 20 samples";
    return;
  }

  let remaining = 20;

  $("captureBurst").textContent = "Capturing...";

  captureSample();

  burstTimer = setInterval(async () => {

    if (!stream || !latestLandmarks || remaining <= 1) {
      clearInterval(burstTimer);
      burstTimer = null;

      $("captureBurst").textContent = "Capture 20 samples";

      $("trainStatus").textContent =
        "Capture finished. Change hand angle and collect more examples.";

      return;
    }

    remaining--;

    await captureSample();

  }, 450);
});

// -------------------- SAMPLE COUNTS --------------------

$("letterSelect").addEventListener("change", updateSelectedCount);

function updateSelectedCount() {
  $("selectedCount").textContent =
    counts[$("letterSelect").value] || 0;
}

async function loadCounts() {
  try {
    const response = await fetch("/api/counts");

    if (!response.ok) {
      throw new Error("Could not load sample counts.");
    }

    counts = await response.json();

    $("progressGrid").innerHTML = "";

    letters.forEach(letter => {
      const count = counts[letter] || 0;

      const item = document.createElement("div");

      item.className =
        "progress-item" + (count >= 10 ? " done" : "");

      item.innerHTML = `<b>${letter}</b>${count}`;

      $("progressGrid").appendChild(item);
    });

    updateSelectedCount();

  } catch (err) {
    console.error("Count loading error:", err);
  }
}

$("refreshCounts").addEventListener("click", loadCounts);

// -------------------- TRAIN MODEL --------------------

$("trainModel").addEventListener("click", async () => {

  $("trainStatus").textContent = "Training model...";

  try {
    const response = await fetch("/api/train", {
      method: "POST"
    });

    const data = await response.json();

    if (response.ok) {
      $("trainStatus").textContent =
        data.message + ` (${data.samples} examples)`;

      $("modelState").textContent = "Model ready";

    } else {
      $("trainStatus").textContent =
        data.error || "Training failed.";
    }

  } catch (err) {
    $("trainStatus").textContent =
      "Training error: " + err.message;
  }
});

// -------------------- RESET TRAINING DATA --------------------

$("resetData").addEventListener("click", async () => {

  if (!confirm("Delete all collected samples and the trained model?")) {
    return;
  }

  try {
    await fetch("/api/clear-data", {
      method: "POST"
    });

    await loadCounts();

    $("modelState").textContent = "Model not trained";
    $("trainStatus").textContent = "Training data cleared.";

  } catch (err) {
    $("trainStatus").textContent =
      "Reset error: " + err.message;
  }
});

// -------------------- SENTENCE FORMATION --------------------

$("addLetter").addEventListener("click", () => {
  if (!currentPrediction) return;

  sentence += currentPrediction;
  updateSentence();
});

$("space").addEventListener("click", () => {
  sentence += " ";
  updateSentence();
});

$("backspace").addEventListener("click", () => {
  sentence = sentence.slice(0, -1);
  updateSentence();
});

$("clearSentence").addEventListener("click", () => {
  sentence = "";
  updateSentence();
});

function updateSentence() {
  $("sentence").textContent =
    sentence || "Your sentence will appear here…";
}

// -------------------- TEXT TO SPEECH --------------------

$("speak").addEventListener("click", () => {

  if (!sentence.trim()) {
    alert("Add some letters to your sentence first.");
    return;
  }

  if (!("speechSynthesis" in window)) {
    alert("Text-to-speech is not supported in this browser.");
    return;
  }

  speechSynthesis.cancel();

  const utterance = new SpeechSynthesisUtterance(sentence);

  utterance.lang = "en-US";

  speechSynthesis.speak(utterance);
});

// -------------------- INITIAL LOAD --------------------

loadCounts();
