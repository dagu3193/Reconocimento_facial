let classifier, video, faceMesh;
let entrenarButton, guardarButton, inputText, inputButton;
let etiqueta = "-";
let faces = [];
let entrenando = false;
let modeloEntrenado = false;
let statusMessage = "Cargando modelos...";

let datasetImages = [];

function preload() {
  // Iniciamos la captura de video y lo ocultamos (ya que lo dibujaremos en el canvas)
  video = createCapture(VIDEO);
  video.hide();

  // Opciones para FaceMesh
  let options = { maxFaces: 1, refineLandmarks: false, flipHorizontal: false };
  // Inicializa FaceMesh con el video, las opciones y una función de callback
  console.log(ml5);
  faceMesh = ml5.faceMesh(options, modelLoadedFacemesh);

  for (let i = 0; i < 10; i++) {
    datasetImages.push(loadImage(`./dataset/${i}.jpg`));
  }

  classifier = ml5.neuralNetwork({
    inputs: [640, 480, 4], // ancho, alto, canales (RGBA)
    task: "imageClassification",
    debug: true,
  });
}

function createVideoAsImage() {
  pg = createGraphics(width, height);
  if (box && typeof box === "object" && "xMin" in box) {
    const { xMin: x, yMin: y, width: w, height: h } = box;
    pg.image(video, x, y, w, h);
  } else {
    pg.image(video, 0, 0, width, height);
  }
  return pg.get();
}

function captureCanvasAsImage() {
  // Captura todo el canvas en un objeto p5.Image
  const snapshot = get();
  // `snapshot` es un p5.Image de 640×480 con el contenido actual del lienzo
  return snapshot;
}

function setup() {
  let canvas = createCanvas(640, 480);
  canvas.parent("canvas");

  // Input text
  inputText = createInput();
  inputText.id("input-label");
  inputText.attribute("placeholder", "Ej. Sonriendo, Serio...");
  
  inputButton = createButton("Agregar Muestra");
  inputButton.id("btn-add-sample");
  inputButton.mousePressed(() => {
    const v = inputText.value();
    if (!v) {
      alert("Por favor escribe una etiqueta antes de agregar.");
      return;
    }
    console.log("Agregando muestra con etiqueta:", v);
    classifier.addData({ image: createVideoAsImage() }, { label: v });
    statusMessage = `Muestra agregada para: "${v}"`;
  });
  inputText.parent("tools");
  inputButton.parent("tools");

  // Botón para entrenar el clasificador
  entrenarButton = createButton("Entrenar Modelo");
  entrenarButton.id("btn-train");
  entrenarButton.addClass("naranja");
  entrenarButton.parent("tools");
  entrenarButton.mousePressed(() => {
    entrenando = true;
    statusMessage = "Normalizando datos...";
    classifier.normalizeData();
    statusMessage = "Entrenando modelo...";
    classifier.train(
      { epochs: 15, batchSize: 16 },
      (epoch, loss) => {
        console.log(`epoch: ${epoch}, loss:${loss}`);
        statusMessage = `Entrenando: Época ${epoch + 1}/15 - Pérdida: ${loss ? loss.toFixed(4) : "Cargando"}`;
      },
      () => {
        console.log("Entrenamiento finalizado");
        entrenando = false;
        modeloEntrenado = true;
        statusMessage = "¡Entrenamiento completado! Clasificando...";
        videoClassify();
      }
    );
  });

  // Botón para guardar el modelo entrenado
  guardarButton = createButton("Guardar Modelo");
  guardarButton.id("btn-save");
  guardarButton.addClass("success");
  guardarButton.parent("tools");
  guardarButton.mousePressed(() => {
    if (!modeloEntrenado) {
      alert("Entrena el modelo antes de guardarlo.");
      return;
    }
    statusMessage = "Guardando modelo...";
    classifier.save();
    statusMessage = "Modelo guardado y descargado.";
  });
}

function videoClassify() {
  classifier.classify({ image: captureCanvasAsImage() }, obtenerResultado);
}

// Callback function for when faceMesh outputs data
function gotFaces(results) {
  // Save the output to the faces variable
  faces = results;
}

function modelLoadedFacemesh() {
  console.log("El modelo Facemesh ha sido cargado");
  statusMessage = "Modelos cargados. Listo para capturar.";

  // Start detecting faces from the webcam video
  faceMesh.detectStart(video, gotFaces);

  for (let i = 0; i < 10; i++) {
    classifier.addData(
      { image: loadImageDataset(i) },
      { label: "dataset error" }
    );
  }

  function loadImageDataset(i) {
    pg = createGraphics(width, height);
    pg.image(datasetImages[i], 0, 0, width, height);
    return pg.get();
  }
}
function modelLoaded() {
  console.log("El modelo MobileNet ha sido cargado");
}

// Función asíncrona que llama recursivamente a faceMesh.predict()
function obtenerResultado(error, results) {
  if (error) {
    console.error(error);
  } else {
    if (results && results[0]) {
      if (results[0].confidence < 0.15) {
        etiqueta = "No reconocido";
      } else {
        const conf = results[0].confidence;
        etiqueta = `${results[0].label} (${(conf * 100).toFixed(1)}%)`;
      }
    }
  }
  // Bucle de clasificación continua si el modelo está entrenado
  if (modeloEntrenado) {
    setTimeout(videoClassify, 100);
  }
}

let box, lips, leftEye, leftEyebrow, rightEye, rightEyebrow, faceOval;

function draw() {
  background(0);
  // Dibuja el video en el canvas
  image(video, 0, 0, width, (width * video.height) / video.width);

  for (let i = 0; i < faces.length; i++) {
    let face = faces[i];

    ({ box, lips, leftEye, leftEyebrow, rightEye, rightEyebrow, faceOval } =
      face);

    push();
    {
      const { xMin, yMin, width, height } = box;
      stroke("red");
      fill(0, 0, 0, 0);
      rect(xMin, yMin, width, height);
    }
    pop();

    [
      { keypoints: face.keypoints, color: "rgba(180, 255,200,0.125)" },
      leftEye,
      leftEyebrow,
      rightEye,
      rightEyebrow,
      lips,
      faceOval,
    ].forEach((m) => {
      push();
      stroke(m.color ?? "lime");
      if (!m.color) {
        strokeWeight(3);
      }
      fill(0, 0, 0, 0);
      {
        beginShape();
        const { keypoints } = m;
        for (let k = 0; k < keypoints.length; k++) {
          let keypoint = keypoints[k];
          vertex(keypoint.x, keypoint.y);
        }
        endShape(CLOSE);
      }
      pop();
    });

    /* for (let j = 0; j < face.scaledMesh.length; j++) {
      let keypoint = face.scaledMesh[j];
      fill(0, 255, 0);
      noStroke();
      circle(keypoint[0], keypoint[1], 5);
    } */
  }

  // Muestra la etiqueta y el estado en la parte superior
  fill("rgba(20, 24, 33, 0.85)");
  noStroke();
  rect(10, 10, width - 20, 45, 8);
  
  fill("#ffffff");
  textSize(14);
  textStyle(BOLD);
  textAlign(LEFT, CENTER);
  
  let textoMostrar = "";
  if (modeloEntrenado) {
    textoMostrar = `Clasificación: ${etiqueta}`;
  } else {
    textoMostrar = `Estado: ${statusMessage}`;
  }
  
  if (!thereFaceInCam()) {
    textoMostrar += " | (Alinea tu rostro)";
  }
  
  text(textoMostrar, 25, 325 ? 32 : 32);
}

function thereFaceInCam() {
  return faces.length > 0;
}
