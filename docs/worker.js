// -------------------------------------------------
// Runs the training loop in the background, so the page stays responsive.
// It sends progress to app.js with postMessage, and app.js draws it.
// -------------------------------------------------

importScripts("network.js");

const SLOW_DELAY = 50;          // Milliseconds between steps in slow motion
const UPDATE_EVERY = 50;        // Milliseconds between pictures sent to the page at full speed

let dataPromise = null;         // The training images, only downloaded once
let paused = false;
let slow = false;
let stopping = false;
let pageReady = true;           // False while the page is still drawing the last update

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function train({ neuronCt, numSteps, batchSize, seed, learningRate }) {
  if (!dataPromise) dataPromise = loadDataset("train");
  let data;
  try {
    data = await dataPromise;
  } catch (error) {
    dataPromise = null;         // Lets the next click try the download again
    throw error;
  }

  const random = new NumpyRandom(seed);
  const { w, b } = createParameters(neuronCt, random);
  let costs = [];               // Costs the page has not been sent yet
  let lastUpdate = 0;
  let lastRest = performance.now();
  let stepsDone = 0;

  for (let s = 0; s < numSteps && !stopping; s++) {
    // Take the batch from a random place in the training data
    const start = random.randint(data.count - batchSize);
    const sumW = w.map((layer) => layer && new Float64Array(layer.length));
    const sumB = b.map((layer) => layer && new Float64Array(layer.length));
    let a, label, cost;
    let costSum = 0;

    for (let n = start; n < start + batchSize; n++) {
      label = getLabel(data, n);
      a = forward(neuronCt, w, b, getPixels(data, n));
      cost = imageCost(a[a.length - 1], label);
      costSum += cost;
      backward(neuronCt, w, a, label, sumW, sumB);
    }
    costs.push(costSum / batchSize);

    // Gradient descent: move each parameter against its average gradient
    for (let L = 1; L < neuronCt.length; L++) {
      for (let p = 0; p < w[L].length; p++) w[L][p] -= sumW[L][p] / batchSize * learningRate;
      for (let p = 0; p < b[L].length; p++) b[L][p] -= sumB[L][p] / batchSize * learningRate;
    }
    stepsDone = s + 1;

    const now = performance.now();
    const finished = stepsDone === numSteps;
    if (finished || (pageReady && (slow || now - lastUpdate >= UPDATE_EVERY))) {
      postMessage({ type: "progress", step: stepsDone, costs, w, a, label, cost });
      costs = [];
      lastUpdate = now;
      pageReady = false;
    }

    // Rest now and then, which is the only time pause, stop, and speed clicks can arrive
    if (slow) await sleep(SLOW_DELAY);
    else if (now - lastRest > 40) {
      await sleep(0);
      lastRest = performance.now();
    }
    while (paused && !stopping) await sleep(50);
  }

  postMessage({ type: "done", w, b, costs, step: stepsDone });
}

onmessage = async ({ data: message }) => {
  if (message.type === "drawn") pageReady = true;
  if (message.type === "pause") paused = message.value;
  if (message.type === "slow") slow = message.value;
  if (message.type === "stop") stopping = true;
  if (message.type === "train") {
    paused = false;
    stopping = false;
    pageReady = true;
    slow = message.slow;
    try {
      await train(message.settings);
    } catch (error) {
      postMessage({ type: "error", text: error.message });
    }
  }
};
