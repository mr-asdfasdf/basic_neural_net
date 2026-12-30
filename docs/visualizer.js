// -------------------------------------------------
// Draws the neural net, a browser version of neural_visualizer.py
// Left to right: image | a[0] | w[1] | a[1] | w[2] | a[2] | ... | target | guess
// -------------------------------------------------

const MAX_NEURON_PICS = 48;

// Colors as [red, green, blue], the same ones as the Python version
const BLACK = [0, 0, 0], GOLD = [255, 215, 0], WHITE = [255, 255, 255];
const FIREBRICK = [178, 34, 34], ROYALBLUE = [65, 105, 225];

// Draws a list of numbers as a grid of colored squares.
// {getValue(row, col)} gives a number, {low} and {high} are blended between
function paint(canvas, rows, cols, getValue, color) {
  if (canvas.width !== cols) canvas.width = cols;
  if (canvas.height !== rows) canvas.height = rows;
  const context = canvas.getContext("2d");
  const picture = context.createImageData(cols, rows);
  let p = 0;
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      const [from, to, amount] = color(getValue(row, col));
      for (let c = 0; c < 3; c++) picture.data[p++] = from[c] + (to[c] - from[c]) * amount;
      picture.data[p++] = 255;              // Fully solid
    }
  }
  context.putImageData(picture, 0, 0);
}

const activationColor = (value) => [BLACK, GOLD, value];
const weightColor = (limit) => (value) =>
  [WHITE, value < 0 ? FIREBRICK : ROYALBLUE, limit ? Math.min(1, Math.abs(value) / limit) : 0];

// 99% of the weights fit inside this limit, so a few extreme ones don't wash out the rest
function getLimit(weights) {
  const sizes = Float64Array.from(weights, Math.abs).sort();
  return sizes[Math.floor(0.99 * (sizes.length - 1))];
}

// Adds one labeled column to the diagram
function addColumn(net, kind, height, heading, details) {
  const col = document.createElement("div");
  col.className = `col ${kind}`;
  col.innerHTML = `<div class="head"><b>${heading}</b>${details}</div>
    <div class="pic ${height}"><canvas></canvas></div><div class="foot"></div>`;
  net.append(col);
  return { col, pic: col.querySelector(".pic"), canvas: col.querySelector("canvas"), foot: col.querySelector(".foot") };
}

// Thin lines between neurons, so a strip looks like a stack of separate units
function addUnitLines(pic, count) {
  if (count > 40) return;
  const lines = document.createElement("div");
  lines.className = "units";
  const size = 100 / count;
  lines.style.background = `repeating-linear-gradient(to bottom, transparent 0 calc(${size}% - 1px), dimgray calc(${size}% - 1px) ${size}%)`;
  pic.append(lines);
}

function addDigits(pic) {
  const numbers = document.createElement("div");
  numbers.className = "numbers";
  numbers.innerHTML = Array.from({ length: OUTPUTS }, (_, d) => `<span>${d}</span>`).join("");
  pic.append(numbers);
}

// ------------------------------------
// CREATE THE DIAGRAM. {training} is true for the training view, false for the testing view
// ------------------------------------
function createVisualizer(net, neuronCt, training) {
  net.innerHTML = "";
  net.classList.toggle("dense", training || neuronCt.length > 4);
  const last = neuronCt.length - 1;
  const vis = { neuronCt, training, a: [], w: [null] };

  vis.image = addColumn(net, "image", "", training ? "Training image" : "Input image", "28 x 28 = 784 pixels");

  for (let i = 0; i <= last; i++) {
    if (i > 0) {
      const from = i === 1 ? "the pixels" : `layer ${i - 1}`;
      vis.w[i] = addColumn(net, `weights ${training && i === 1 ? "linked" : ""}`, i === 1 ? "tall" : "short",
        `Layer ${i} weights`, `Connect ${from} to layer ${i}<br>w[${i}]: ${neuronCt[i]} x ${neuronCt[i - 1]}`);
    }
    const details = i === 0 ? "Pixels from<br>the image" : i === last ? `Layer ${i} output<br>neurons` : `Layer ${i}<br>neurons`;
    vis.a[i] = addColumn(net, "strip", i === 0 ? "tall" : "short", `Layer ${i}<br>activations`,
      `${details}<br>a[${i}]: ${neuronCt[i]} x 1`);
    addUnitLines(vis.a[i].pic, i === 0 ? 28 : neuronCt[i]);     // The input gets a line after each row of the image
  }
  addDigits(vis.a[last].pic);

  vis.target = addColumn(net, "strip", "short", training ? "Training<br>target" : "Target", `What a[${last}] should be`);
  addUnitLines(vis.target.pic, OUTPUTS);
  addDigits(vis.target.pic);

  vis.guess = addColumn(net, "image guess", "", "Network's guess", "Brightest output neuron");
  vis.guess.pic.innerHTML = "";
  return vis;
}

function drawWeights(vis, w) {
  for (let i = 1; i < w.length; i++) {
    const right = vis.neuronCt[i];
    const left = vis.neuronCt[i - 1];
    const limit = getLimit(w[i]);
    // Sideways, so each row lines up with a neuron on the left and each column with one on the right
    paint(vis.w[i].canvas, left, right, (row, col) => w[i][col * left + row], weightColor(limit));
    vis.w[i].foot.textContent = `Color range: -${limit.toFixed(2)} to ${limit.toFixed(2)}`;
  }
}

// Before any image is given: a blank image, and plain yellow neurons
function drawBlank(vis) {
  paint(vis.image.canvas, 28, 28, () => 0, activationColor);
  vis.neuronCt.forEach((count, i) => paint(vis.a[i].canvas, count, 1, () => 1, activationColor));
  paint(vis.target.canvas, OUTPUTS, 1, () => 0, activationColor);
}

// Draws one image, what every neuron did with it, and the guess
function drawImage(vis, a, label) {
  const output = a[a.length - 1];
  const guess = argmax(output);
  paint(vis.image.canvas, 28, 28, (row, col) => a[0][row * 28 + col], activationColor);
  for (let i = 0; i < a.length; i++) paint(vis.a[i].canvas, a[i].length, 1, (row) => a[i][row], activationColor);
  paint(vis.target.canvas, OUTPUTS, 1, (row) => (row === label ? 1 : 0), activationColor);
  vis.guess.pic.textContent = guess;
  const correct = guess === label;
  vis.guess.foot.innerHTML = `<span class="verdict ${correct ? "right" : "wrong"}">${correct ? "Correct!" : "Wrong!"}</span>
    Correct answer: ${label}<br>Cost ("error") of this guess: ${imageCost(output, label).toFixed(4)}`;
}

// ------------------------------------
// The layer 1 weights again, as one picture per neuron
// ------------------------------------
function createNeuronPics(box, note, neurons) {
  const shown = Math.min(neurons, MAX_NEURON_PICS);
  box.innerHTML = "";
  for (let j = 0; j < shown; j++) {
    const figure = document.createElement("figure");
    figure.innerHTML = `<canvas></canvas><figcaption>Column ${j}<br>of w[1]</figcaption>`;
    box.append(figure);
  }
  note.textContent = "Each picture is one column of w[1] below, folded into the 28 x 28 shape of an image. "
    + "If the input image is bright in a blue area, that neuron turns up. If it is bright in a red area, that neuron turns down."
    + (shown < neurons ? ` Only the first ${shown} of ${neurons} neurons are shown.` : "");
  return [...box.querySelectorAll("canvas")];
}

function drawNeuronPics(canvases, w1) {
  const color = weightColor(getLimit(w1));
  canvases.forEach((canvas, j) => {
    paint(canvas, 28, 28, (row, col) => w1[j * PIX_CT + row * 28 + col], color);
  });
}

// ------------------------------------
// How each neuron in a[1] is calculated, one row per neuron:
// image x weights = result,   sum + bias = z,   sigmoid(z) = a[1]
// ------------------------------------
function createNeuronMath(table, neuronCt, w1, b1) {
  const heading = (title, details) => `<th scope="col">${title ? `<b>${title}</b>` : ""}${details}</th>`;
  table.innerHTML = `<thead><tr><td></td>
    ${heading("Input image", "28 x 28 = 784 pixels")}<td></td>
    ${heading("Layer 1 weights", "Each column of w[1] is<br>rearranged into its own<br>28 x 28 weight matrix")}<td></td>
    ${heading("Result", "")}<td></td>${heading("Sum", "")}<td></td>${heading("Bias", "")}<td></td>${heading("z", "")}<td></td>
    ${heading("Layer 1<br>activations", `Layer 1<br>neurons<br>a[1]: ${neuronCt[1]} x 1`)}<td></td>
    </tr></thead><tbody></tbody>`;

  const limit = getLimit(w1);
  const rows = [];
  for (let j = 0; j < neuronCt[1]; j++) {
    const row = table.tBodies[0].insertRow();
    row.innerHTML = `<th scope="row">Neuron ${j}</th>
      <td><canvas></canvas></td><td>×</td><td><canvas></canvas></td><td>=</td><td><canvas></canvas></td><td>→</td>
      <td class="sum"></td><td>+</td><td>${b1[j].toFixed(2)}</td><td>=</td><td class="z"></td><td>sigmoid →</td>
      <td><canvas></canvas></td><td class="value"></td>`;
    const [image, weights, result, output] = row.querySelectorAll("canvas");
    // The weights and bias stay the same for every image, so they only get drawn once
    paint(weights, 28, 28, (r, c) => w1[j * PIX_CT + r * 28 + c], weightColor(limit));
    rows.push({ image, result, output, sum: row.querySelector(".sum"), z: row.querySelector(".z"), value: row.querySelector(".value") });
  }
  return { rows, w1, b1, limit };
}

// Before any image is given: a blank image, plain yellow neurons, and dashes for the numbers that need an image
function drawBlankMath(math) {
  for (const row of math.rows) {
    paint(row.image, 28, 28, () => 0, activationColor);
    paint(row.result, 28, 28, () => 0, weightColor(math.limit));
    paint(row.output, 1, 1, () => 1, activationColor);
    for (const number of [row.sum, row.z, row.value]) number.textContent = "–";
  }
}

// Fills in the rows for one image. {a} is every layer's activations for that image
function drawNeuronMath(math, a) {
  math.rows.forEach((row, j) => {
    // Each weight times its matching pixel
    const results = a[0].map((pixel, p) => pixel * math.w1[j * PIX_CT + p]);
    const sum = results.reduce((total, result) => total + result, 0);
    paint(row.image, 28, 28, (r, c) => a[0][r * 28 + c], activationColor);
    paint(row.result, 28, 28, (r, c) => results[r * 28 + c], weightColor(math.limit));      // Same color scale as the weights
    paint(row.output, 1, 1, () => a[1][j], activationColor);
    row.sum.textContent = sum.toFixed(2);
    row.z.textContent = (sum + math.b1[j]).toFixed(2);
    row.value.textContent = a[1][j].toFixed(2);
  });
}

function addColorKeys(box) {
  box.innerHTML = `
    <div>Neuron: how strongly it is on
      <div class="bar" style="background:linear-gradient(to right, black, gold)"></div>
      <div class="ends"><span>0 (off)</span><span>1 (fully on)</span></div></div>
    <div>Weight: how one neuron affects the next
      <div class="bar" style="background:linear-gradient(to right, firebrick, white, royalblue)"></div>
      <div class="ends"><span>Negative (turns it down)</span><span>0</span><span>Positive (turns it up)</span></div></div>`;
}

// ------------------------------------
// The math for the number of parameters, one row per layer
// ------------------------------------
function showParameterMath(title, body, neuronCt) {
  const say = (number) => number.toLocaleString("en-US");
  let total = 0;
  body.innerHTML = "";
  for (let i = 1; i < neuronCt.length; i++) {
    const weights = neuronCt[i] * neuronCt[i - 1];      // One weight from every neuron on the left to every neuron on the right
    const biases = neuronCt[i];                         // One bias for each neuron on the right
    total += weights + biases;
    body.innerHTML += `<tr><td>Layer ${i}</td><td>${neuronCt[i]} x ${neuronCt[i - 1]} + ${biases}</td><td>${say(weights + biases)}</td></tr>`;
  }
  title.textContent = `Total Parameters: ${say(total)}`;
}

// ------------------------------------
// COST PLOT. {hover} is the step the mouse is over, or null
// ------------------------------------
const PLOT = { left: 48, right: 12, top: 8, bottom: 40 };

function drawPlot(canvas, costs, smooth, numSteps, hover) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const scale = window.devicePixelRatio || 1;       // Keeps lines sharp on high resolution screens
  canvas.width = width * scale;
  canvas.height = height * scale;
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  ctx.font = "12px system-ui, sans-serif";

  const top = 0.15;             // The y axis always goes from 0 to 0.15, same as the Python version
  const x = (step) => PLOT.left + (step / numSteps) * (width - PLOT.left - PLOT.right);
  const y = (cost) => height - PLOT.bottom - (cost / top) * (height - PLOT.top - PLOT.bottom);

  ctx.fillStyle = "#596273";
  ctx.strokeStyle = "#e4e7ec";
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const gap = 0.05;
  for (let i = 0; i * gap <= top + 1e-9; i++) {
    ctx.beginPath();
    ctx.moveTo(PLOT.left, y(i * gap));
    ctx.lineTo(width - PLOT.right, y(i * gap));
    ctx.stroke();
    ctx.fillText((i * gap).toFixed(2), PLOT.left - 8, y(i * gap));
  }
  ctx.textBaseline = "top";
  ctx.textAlign = "left";
  ctx.fillText("0", PLOT.left, height - PLOT.bottom + 6);
  ctx.textAlign = "right";
  ctx.fillText(numSteps.toLocaleString("en-US"), width - PLOT.right, height - PLOT.bottom + 6);
  ctx.textAlign = "center";
  ctx.fillText("Training step", (PLOT.left + width - PLOT.right) / 2, height - PLOT.bottom + 20);

  const drawLine = (list, color, thickness) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = thickness;
    ctx.lineJoin = "round";
    ctx.beginPath();
    list.forEach((cost, s) => ctx.lineTo(x(s + 1), y(cost)));
    ctx.stroke();
  };
  // The first few costs can be above 0.15, so cut the lines off at the edge of the plot
  ctx.save();
  ctx.beginPath();
  ctx.rect(PLOT.left, PLOT.top, width - PLOT.left - PLOT.right, height - PLOT.top - PLOT.bottom + 1);
  ctx.clip();
  drawLine(costs, "lightsteelblue", 1);
  drawLine(smooth, "navy", 2);
  ctx.restore();

  if (hover !== null) {
    ctx.strokeStyle = "#596273";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x(hover), PLOT.top);
    ctx.lineTo(x(hover), height - PLOT.bottom);
    ctx.stroke();
  }
  return x;
}
