// -------------------------------------------------
// Connects the page's buttons and boxes to the training (worker.js) and the drawing (visualizer.js)
// -------------------------------------------------

const $ = (id) => document.getElementById(id);      // Shortcut to find something on the page by its id
const MAX_HIDDEN = 4;

const DEFAULT_HIDDEN = [12, 12];
let hidden = [...DEFAULT_HIDDEN];          // Neurons in each layer between the input and the output
let settings = null;            // Settings of the current training run
let trained = null;             // The finished network: { neuronCt, w, b }
let costs = [];
let smooth = [];
let hover = null;
let paused = false;
let trainVis, neuronPics;

document.querySelectorAll(".keys").forEach(addColorKeys);
$("test-keys").querySelector(".bias-note").before($("mode-toggle"));      // Between the color keys and the note

// ------------------------------------
// LAYER BOXES
// ------------------------------------
function showLayers() {
  const box = $("layers");
  box.innerHTML = "";

  // One row for each layer, with its name on the left and its number of neurons on the right
  const addRow = (name, value) => {
    const row = document.createElement("label");
    const title = document.createElement("span");
    title.textContent = name;
    row.append(title, value);
    box.append(row);
  };
  const fixedNumber = (number) => {
    const text = document.createElement("b");
    text.textContent = number;
    return text;
  };
  addRow("Input Pixels", fixedNumber(784));
  hidden.forEach((neurons, i) => {
    const input = document.createElement("input");
    Object.assign(input, { type: "number", min: 1, max: 128, step: 1, required: true, value: neurons });
    input.oninput = () => { hidden[i] = input.value; showPreview(); };
    addRow(`Layer ${i + 1}`, input);
  });
  addRow("Output Digits", fixedNumber(10));

  const buttons = document.createElement("div");
  box.append(buttons);

  const addButton = (text, change, disabled) => {
    const button = document.createElement("button");
    Object.assign(button, { type: "button", textContent: text, disabled });
    button.onclick = () => { change(); showLayers(); showPreview(); };
    buttons.append(button);
  };
  addButton("Add layer", () => hidden.push(12), hidden.length >= MAX_HIDDEN);
  addButton("Remove layer", () => hidden.pop(), hidden.length <= 1);
}
showLayers();

// ------------------------------------
// PREVIEW, shows the chosen network and its real starting weights before training
// ------------------------------------
function showPreview() {
  // While a box is empty or has a number that isn't allowed, keep showing the last good preview
  const boxes = [...document.querySelectorAll("#layers input"), $("seed"), $("steps")];
  if (settings || boxes.some((box) => !box.validity.valid)) return;

  const neuronCt = [PIX_CT, ...hidden.map(Number), OUTPUTS];
  const { w, b } = createParameters(neuronCt, new NumpyRandom(Number($("seed").value)));
  trainVis = createVisualizer($("train-net"), neuronCt, true);
  neuronPics = createNeuronPics($("pics"), $("pics-note"), neuronCt[1]);
  showImageNote();
  showParameterMath($("param-total"), $("param-math").tBodies[0], neuronCt);
  drawBlank(trainVis);
  drawWeights(trainVis, w);
  drawNeuronPics(neuronPics, w[1]);
  // Section 2 shows this network too, unless there is a trained one to show
  if (!trained) showTestNetwork("Not Trained Yet", neuronCt, w, b);

  costs = [];
  smooth = [];
  hover = null;
  plotSteps = Number($("steps").value);
  $("net-title").textContent = "Starting Weights, Before Training";
  $("progress").value = 0;
  $("status").textContent = "Ready to train.";
  showPlot();
}

// Note under the training image, the batch has many images but only 1 is shown
function showImageNote() {
  const batchSize = Number($("batch").value);
  trainVis.image.foot.textContent = batchSize === 1 ? "The only image in this step's batch."
    : `Just one example from the ${batchSize} images in this step's batch.`;
}
$("batch").oninput = () => { if ($("batch").validity.valid) showImageNote(); };
$("seed").oninput = showPreview;
$("steps").oninput = showPreview;

// ------------------------------------
// TRAINING
// ------------------------------------
let worker = startWorker();

function startWorker() {
  const newWorker = new Worker("worker.js");
  newWorker.onmessage = receive;
  newWorker.onerror = workerFailed;
  return newWorker;
}

$("settings").onsubmit = (event) => {
  event.preventDefault();       // Stops the browser from reloading the page
  if (settings) return;         // Already training
  trained = null;
  // Hide the old test results first, because they need the old network to be drawn
  $("test-form").hidden = true;
  $("test-view").hidden = true;
  showPreview();                // Clears out the last run
  settings = {
    neuronCt: [PIX_CT, ...hidden.map(Number), OUTPUTS],
    numSteps: Number($("steps").value),
    batchSize: Number($("batch").value),
    learningRate: Number($("rate").value),
    seed: Number($("seed").value),
  };
  paused = false;
  $("pause").textContent = "Pause";
  $("test-intro").textContent = "Your network is still training. You can test it here when it finishes.";
  $("status").textContent = "Loading 60,000 training images…";
  $("net-title").textContent = "Weights Updating Live";
  setTraining(true);
  worker.postMessage({ type: "train", settings, slow: $("slow").checked });
};

function setTraining(on) {
  $("fields").disabled = on;
  $("start").hidden = on;
  $("pause").hidden = !on;
  $("stop").hidden = !on;
}

$("pause").onclick = () => {
  paused = !paused;
  $("pause").textContent = paused ? "Continue" : "Pause";
  worker.postMessage({ type: "pause", value: paused });
};
$("stop").onclick = () => worker.postMessage({ type: "stop" });
$("slow").onchange = () => worker.postMessage({ type: "slow", value: $("slow").checked });

function addCosts(newCosts) {
  for (const cost of newCosts) {
    costs.push(cost);
    const recent = costs.slice(-100);
    smooth.push(recent.reduce((sum, c) => sum + c, 0) / recent.length);
  }
}

function receive({ data: message }) {
  if (message.type === "progress") {
    addCosts(message.costs);
    $("progress").value = message.step / settings.numSteps;
    $("status").textContent = `Step ${message.step.toLocaleString("en-US")} of ${settings.numSteps.toLocaleString("en-US")}, `
      + `smoothed cost ${smooth[smooth.length - 1].toFixed(4)}`;
    drawWeights(trainVis, message.w);
    drawImage(trainVis, message.a, message.label);
    drawNeuronPics(neuronPics, message.w[1]);
    showPlot();
    worker.postMessage({ type: "drawn" });
  }

  if (message.type === "done") {
    addCosts(message.costs);
    trained = { neuronCt: settings.neuronCt, w: message.w, b: message.b };
    $("net-title").textContent = "Trained Weights";
    drawWeights(trainVis, trained.w);
    drawNeuronPics(neuronPics, trained.w[1]);
    showPlot();
    const steps = message.step.toLocaleString("en-US");
    $("status").textContent = message.step < settings.numSteps ? `Stopped after ${steps} steps.` : `Finished all ${steps} steps.`;
    $("test-intro").textContent = `Your network (${trained.neuronCt.join(" → ")}, ${steps} steps, seed ${settings.seed}) is ready to test on images it has never seen.`;
    $("test-form").hidden = false;
    showTestNetwork("Trained, Ready to Test", trained.neuronCt, trained.w, trained.b);
    settings = null;
    setTraining(false);
  }

  if (message.type === "error") {
    trainingFailed(`Training could not run: ${message.text}. Check your connection, then try again.`);
  }
}

function trainingFailed(text) {
  $("test-intro").textContent = "";
  settings = null;
  setTraining(false);
  showPreview();
  $("status").textContent = text;       // After showPreview, which writes its own status
}

// Runs if worker.js or network.js itself could not be downloaded. Only a reload can fix that
function workerFailed() {
  trainingFailed("Part of this page did not load. Check your connection, then reload the page.");
  $("start").disabled = true;
}

// Puts the whole page back to how it was when it first opened
$("reset-all").onclick = () => {
  if (settings) {               // Still training, so throw that run away and get a fresh worker
    worker.terminate();
    worker = startWorker();
  }
  settings = null;
  trained = null;
  costs = [];
  smooth = [];
  hover = null;
  hidden = [...DEFAULT_HIDDEN];
  $("settings").reset();        // Puts every box back to the value written in index.html
  $("test-form").reset();
  $("draw-form").reset();
  drawnPixels.fill(0);
  showLayers();
  setTraining(false);
  $("test-intro").textContent = "";
  $("test-error").textContent = "";
  $("test-form").hidden = true;
  $("test-view").hidden = true;
  live = false;
  showPreview();
};

// ------------------------------------
// COST PLOT
// ------------------------------------
let plotSteps = 10000;

function showPlot() {
  if (settings) plotSteps = settings.numSteps;
  const x = drawPlot($("plot"), costs, smooth, plotSteps, hover);
  const tip = $("tooltip");
  tip.hidden = hover === null;
  if (hover === null) return;
  tip.innerHTML = `Step ${hover.toLocaleString("en-US")}<br>Batch average: ${costs[hover - 1].toFixed(4)}<br>Smoothed: ${smooth[hover - 1].toFixed(4)}`;
  const onRight = x(hover) > $("plot").clientWidth / 2;       // Keeps the box from running off the edge
  tip.style.left = onRight ? "" : `${x(hover) + 10}px`;
  tip.style.right = onRight ? `${$("plot").clientWidth - x(hover) + 10}px` : "";
}

$("plot").onpointermove = (event) => {
  if (costs.length === 0) return;
  const width = $("plot").clientWidth - PLOT.left - PLOT.right;
  const step = Math.round((event.offsetX - PLOT.left) / width * plotSteps);
  hover = Math.max(1, Math.min(costs.length, step));
  showPlot();
};
$("plot").onpointerleave = () => { hover = null; showPlot(); };
new ResizeObserver(showPlot).observe($("plot"));
document.fonts.ready.then(showPlot);       // The plot is a picture, so redraw it once its font has downloaded

// ------------------------------------
// TESTING, same as neural_test.py
// ------------------------------------
let testDataPromise = null;
let results = [];               // One entry per image tested: { n, label, correct }
let shown = [];                 // The results being browsed, either all of them or only the wrong ones
let position = 0;
let testVis, testData, neuronMath, testNetwork;

// Puts a network in section 2
function showTestNetwork(title, neuronCt, w, b) {
  $("test-title").textContent = title;
  testVis = createVisualizer($("test-net"), neuronCt, false);
  testNetwork = { neuronCt, w, b };
  drawWeights(testVis, w);
  neuronMath = createNeuronMath($("neuron-math"), neuronCt, w[1], b[1]);
  listenForDrawing(testVis.image.canvas);
  showMode();
}

// A blank image, for when there is nothing to guess yet
function showBlank() {
  drawBlank(testVis);
  drawBlankMath(neuronMath);
  $("math-hint").hidden = false;
}

$("test-form").onsubmit = async (event) => {
  event.preventDefault();
  const count = Number($("test-count").value);
  $("test-error").textContent = "";

  const network = trained;
  $("test-run").disabled = true;
  try {
    if (!testDataPromise) testDataPromise = loadDataset("t10k");
    testData = await testDataPromise;
  } catch (error) {
    testDataPromise = null;
    $("test-error").textContent = `${error.message}. Check your connection, then try again.`;
    return;
  } finally {
    $("test-run").disabled = false;
  }
  if (network !== trained) return;      // A new training run started during the download

  results = [];
  // Shuffle all 10,000 test images, then take the first {count}, so no image is picked twice
  const order = new NumpyRandom(Number($("test-seed").value)).permutation(testData.count);
  for (const n of order.slice(0, count)) {
    const a = forward(network.neuronCt, network.w, network.b, getPixels(testData, n));
    const label = getLabel(testData, n);
    results.push({ n, label, correct: argmax(a[a.length - 1]) === label });
  }
  const correct = results.filter((r) => r.correct).length;
  $("score").textContent = `${(100 * correct / count).toFixed(2)}% correct: ${correct.toLocaleString("en-US")} of ${count.toLocaleString("en-US")} images`;
  $("wrong-only").checked = false;
  $("wrong-only").disabled = correct === count;
  $("test-view").hidden = false;
  document.activeElement.blur();        // Leaves the number box, so the arrow keys work right away
  $("test-title").textContent = "Trained Network Guessing Digits";
  chooseShown();
};

function chooseShown() {
  shown = $("wrong-only").checked ? results.filter((r) => !r.correct) : results;
  position = 0;
  showResult();
}
$("wrong-only").onchange = chooseShown;

function showResult() {
  if (live) return;             // The diagram is showing the drawing right now
  const { n, label } = shown[position];
  const a = forward(trained.neuronCt, trained.w, trained.b, getPixels(testData, n));
  drawImage(testVis, a, label);
  drawNeuronMath(neuronMath, a);
  $("math-hint").hidden = true;
  $("position").innerHTML = `Image ${position + 1} of ${shown.length}<small>Test image number ${n}</small>`;
}

// Adding shown.length before % makes going left from the first image wrap around to the last
function move(amount) {
  position = (position + amount + shown.length) % shown.length;
  showResult();
}
$("prev").onclick = () => move(-1);
$("next").onclick = () => move(1);

document.addEventListener("keydown", (event) => {
  // Leave the arrows alone while a number box is being typed in, or a diagram is being scrolled
  if (live || $("test-view").hidden || event.target.matches("input[type=number], .net, .math-scroll")) return;
  if (event.key === "ArrowLeft") move(-1);
  else if (event.key === "ArrowRight") move(1);
  else return;
  event.preventDefault();
});

// ------------------------------------
// LIVE MODE, draw a digit by hand. The network guesses again every time the drawing changes
// ------------------------------------
const PEN_SIZE = 1.2;           // How far the pen and eraser reach, in pixels of the 28 x 28 image
const ERASER_SIZE = 2.4;
const FEATHER = 0.6;            // How wide the soft edge of a line is. Smaller is crisper
const drawnPixels = new Float64Array(PIX_CT);       // The drawing, 0 is black and 1 is fully bright
let live = false;               // True in live mode, false when browsing test images
let tableTimer = null;
let drawWaiting = false;        // True when the drawing changed but the screen hasn't caught up yet

function setLive(on) {
  live = on;
  showMode();
}

// Shows everything that belongs to the current mode, and hides the rest
function showMode() {
  clearTimeout(tableTimer);
  $("test-mode").hidden = live;
  $("draw-mode").hidden = !live;
  $("test-net").classList.toggle("drawable", live);       // Shows the drawing cursor, and hides the target
  $("test-heading").textContent = live ? "2. Test Your Neural Net, Live Mode" : "2. Test Your Neural Net";
  $("mode-toggle").classList.toggle("back", live);        // Light orange in live mode, green otherwise
  const [title, details] = $("mode-toggle").children;
  title.textContent = live ? "Toggle Back" : "Toggle to Live Mode";
  details.textContent = live ? "Test on handwritten digits it has never seen" : "Draw a number by hand yourself!";
  $("draw-intro").hidden = !trained;
  $("untrained-warning").hidden = Boolean(trained);
  $("math-hint").textContent = `The image and its numbers get filled in when you ${live ? "start drawing" : "test your trained network"}.`;
  testVis.image.foot.textContent = live ? "Draw here with your mouse." : "";
  if (live) showDrawing();
  else if ($("test-view").hidden) showBlank();
  else showResult();
}

$("mode-toggle").onclick = () => {
  const before = $("test-keys").getBoundingClientRect().top;       // The row the button is in
  setLive(!live);
  // The two modes have different heights, so scroll to keep the button under the mouse
  window.scrollBy(0, $("test-keys").getBoundingClientRect().top - before);
};

function showDrawing() {
  drawWaiting = false;
  if (!live) return;
  clearTimeout(tableTimer);
  const blank = drawnPixels.every((pixel) => pixel === 0);
  if (blank) {
    showBlank();
    return;
  }
  $("math-hint").hidden = true;
  const { neuronCt, w, b } = testNetwork;
  const a = forward(neuronCt, w, b, drawnPixels);
  drawImage(testVis, a, null);          // null because nobody has said what the correct answer is
  // A table with many rows is slow to redraw, so it waits for the mouse to pause. The diagram never waits
  if (neuronCt[1] <= 24) drawNeuronMath(neuronMath, a);
  else tableTimer = setTimeout(() => drawNeuronMath(neuronMath, a), 120);
}

// The mouse can move many times before the screen refreshes, so only redraw once per refresh
function drawingChanged() {
  if (drawWaiting) return;
  drawWaiting = true;
  requestAnimationFrame(showDrawing);
}

// Draws or erases a line between two spots. Every pixel near the line changes, less so at the edges
function addStroke(from, to, erase) {
  const size = erase ? ERASER_SIZE : PEN_SIZE;
  const across = to.x - from.x, down = to.y - from.y;
  const lengthSquared = across ** 2 + down ** 2;
  for (let row = 0; row < 28; row++) {
    for (let col = 0; col < 28; col++) {
      const x = col + 0.5, y = row + 0.5;           // The middle of this pixel
      // How far along the line the closest spot to this pixel is, from 0 (start) to 1 (end)
      const along = lengthSquared ? ((x - from.x) * across + (y - from.y) * down) / lengthSquared : 0;
      const t = Math.max(0, Math.min(1, along));
      const distance = Math.hypot(x - from.x - t * across, y - from.y - t * down);
      const strength = Math.max(0, Math.min(1, (size - distance) / FEATHER));
      const p = row * 28 + col;
      drawnPixels[p] = erase ? Math.min(drawnPixels[p], 1 - strength) : Math.max(drawnPixels[p], strength);
    }
  }
  drawingChanged();
}

function listenForDrawing(canvas) {
  let last = null;              // Where the mouse was a moment ago, or null when no button is held down
  let erase = false;
  const spot = (event) => {
    const box = canvas.getBoundingClientRect();
    return { x: (event.clientX - box.left) / box.width * 28, y: (event.clientY - box.top) / box.height * 28 };
  };
  canvas.onpointerdown = (event) => {
    if (!live || last || (event.button !== 0 && event.button !== 2)) return;
    canvas.setPointerCapture(event.pointerId);      // Keeps the line going if the mouse slips off the edge
    erase = event.button === 2 || $("tool-erase").checked;
    last = spot(event);
    addStroke(last, last, erase);
  };
  canvas.onpointermove = (event) => {
    if (!last) return;
    const next = spot(event);
    addStroke(last, next, erase);
    last = next;
  };
  canvas.onpointerup = canvas.onpointercancel = () => { last = null; };
  canvas.oncontextmenu = (event) => { if (live) event.preventDefault(); };       // The right button erases instead of opening a menu
}

$("draw-form").onsubmit = (event) => event.preventDefault();
$("draw-clear").onclick = () => {
  drawnPixels.fill(0);
  $("tool-draw").checked = true;
  drawingChanged();
};

showPreview();                  // Show the network as soon as the page opens
