// here
const MODEL_URL = "https://teachablemachine.withgoogle.com/models/8K58J_Lkt/";

let model, webcam;
let isRunning = false;
let lastSpoken = "";

// Helper function to load TensorFlow.js and Teachable Machine libraries
function loadScript(src) {
  return new Promise((resolve, reject) => {
    if (document.querySelector(`script[src="${src}"]`)) {
      resolve();
      return;
    }
    const s = document.createElement("script");
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(new Error("Script load failed: " + src));
    document.head.appendChild(s);
  });
}

// Part 1: Sign-to-Voice (Camera Detection)
async function startApp() {
  const output = document.getElementById("output");
  const startBtn = document.getElementById("start-btn");
  const stopBtn = document.getElementById("stop-btn");

  startBtn.disabled = true;
  output.innerText = "Loading AI Libraries...";

  try {
    const cdnBase = ["https:/", "cdn.jsdelivr.net", "npm"].join("/") + "/";
    await loadScript(cdnBase + "@tensorflow/tfjs@4.20.0/dist/tf.min.js");
    await loadScript(cdnBase + "@teachablemachine/image@0.8.5/dist/teachablemachine-image.min.js");

    if (typeof tmImage === "undefined") {
      throw new Error("tmImage library load nahi ho payi!");
    }

    if (MODEL_URL.includes("YAHAN_AAPKA_CODE") || !MODEL_URL.includes("/models/")) {
      throw new Error("MODEL_URL galat hai — Teachable Machine ka /models/... link dalein!");
    }

    output.innerText = "Loading Model...";
    const baseURL = MODEL_URL.endsWith("/") ? MODEL_URL : MODEL_URL + "/";
    model = await tmImage.load(baseURL + "model.json", baseURL + "metadata.json");

    output.innerText = "Starting Camera...";
    webcam = new tmImage.Webcam(320, 320, true);
    await webcam.setup();
    await webcam.play();

    const container = document.getElementById("webcam-container");
    container.innerHTML = "";
    container.appendChild(webcam.canvas);

    isRunning = true;
    stopBtn.disabled = false;
    output.innerText = "Show a Sign...";
    window.requestAnimationFrame(loop);
  } catch (error) {
    output.innerText = "Error: " + error.message;
    startBtn.disabled = false;
    console.error(error);
  }
}

async function loop() {
  if (!isRunning) return;
  webcam.update();
  await predict();
  window.requestAnimationFrame(loop);
}

async function predict() {
  const predictions = await model.predict(webcam.canvas);
  const best = predictions.reduce((a, b) => (a.probability > b.probability ? a : b));

  if (best.probability > 0.85) {
    const confidence = Math.round(best.probability * 100);
    document.getElementById("output").innerText = `${best.className} (${confidence}%)`;

    if (best.className !== lastSpoken) {
      lastSpoken = best.className;
      speakWord(best.className);
    }
  }
}

function speakWord(text) {
  window.speechSynthesis.cancel();
  const speech = new SpeechSynthesisUtterance(text);
  speech.rate = 1;
  window.speechSynthesis.speak(speech);
}

function stopApp() {
  isRunning = false;
  if (webcam) {
    webcam.stop();
  }
  document.getElementById("webcam-container").innerHTML = "";
  document.getElementById("output").innerText = "Camera Stopped";
  document.getElementById("start-btn").disabled = false;
  document.getElementById("stop-btn").disabled = true;
  lastSpoken = "";
}

// Part 2: Voice-to-Sign (Speech Recognition)
function startVoiceToSign() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    alert("Aapka browser Speech Recognition support nahi karta (Google Chrome use karein).");
    return;
  }

  const recognition = new SpeechRecognition();
  recognition.lang = "en-US";
  const status = document.getElementById("spoken-word");
  const signImg = document.getElementById("sign-image");

  status.innerText = "Listening... Boliye 'Hello' ya 'Okay'";
  recognition.start();

  recognition.onresult = (event) => {
    const word = event.results[0][0].transcript.toLowerCase().trim();
    status.innerText = `You said: "${word}"`;

    if (word.includes("hello")) {
      signImg.src = "signs/hello.jpg";
      signImg.style.display = "block";
    } else if (word.includes("okay") || word.includes("ok")) {
      signImg.src = "signs/okay.jpg";
      signImg.style.display = "block";
    } else {
      signImg.style.display = "none";
      status.innerText = `You said: "${word}" (Sign image not available)`;
    }
  };

  recognition.onerror = (event) => {
    status.innerText = "Mic Error: " + event.error;
  };
}
