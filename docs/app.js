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
let testWhenDone = false;       // True after "Stop and test" is clicked
let trainVis, neuronPics;

document.querySelectorAll(".keys").forEach(addColorKeys);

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
  showPreview();                // Clears out the last run
  settings = {
    neuronCt: [PIX_CT, ...hidden.map(Number), OUTPUTS],
    numSteps: Number($("steps").value),
    batchSize: Number($("batch").value),
    learningRate: Number($("rate").value),
    seed: Number($("seed").value),
  };
  paused = false;
  testWhenDone = false;
  $("pause").textContent = "Pause";
  $("test-form").hidden = true;
  $("test-view").hidden = true;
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
$("stop").onclick = () => {
  testWhenDone = true;
  worker.postMessage({ type: "stop" });
};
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
    if (testWhenDone) {
      $("test-heading").scrollIntoView();
      $("test-form").requestSubmit();       // Same as clicking "Test my network"
    }
  }

  if (message.type === "error") {
    trainingFailed(`Training could not run: ${message.text}. Check your connection, then try again.`);
  }
}

function trainingFailed(text) {
  $("test-intro").textContent = "Train a network first. Then you can test it here on images it has never seen.";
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
  showLayers();
  setTraining(false);
  $("test-intro").textContent = "Train a network first. Then you can test it here on images it has never seen.";
  $("test-error").textContent = "";
  showPreview();
  $("test-form").hidden = true;
  $("test-view").hidden = true;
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
let testVis, testData, neuronMath;

// Shows a network in section 2 before it has been given any images
function showTestNetwork(title, neuronCt, w, b) {
  $("test-title").textContent = title;
  testVis = createVisualizer($("test-net"), neuronCt, false);
  drawBlank(testVis);
  drawWeights(testVis, w);
  neuronMath = createNeuronMath($("neuron-math"), neuronCt, w[1], b[1]);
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
  $("math-hint").hidden = true;
  chooseShown();
};

function chooseShown() {
  shown = $("wrong-only").checked ? results.filter((r) => !r.correct) : results;
  position = 0;
  showResult();
}
$("wrong-only").onchange = chooseShown;

function showResult() {
  const { n, label } = shown[position];
  const a = forward(trained.neuronCt, trained.w, trained.b, getPixels(testData, n));
  drawImage(testVis, a, label);
  drawNeuronMath(neuronMath, a);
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
  if ($("test-view").hidden || event.target.matches("input[type=number], .net, .math-scroll")) return;
  if (event.key === "ArrowLeft") move(-1);
  else if (event.key === "ArrowRight") move(1);
  else return;
  event.preventDefault();
});

showPreview();                  // Show the network as soon as the page opens
