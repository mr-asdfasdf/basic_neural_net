// -------------------------------------------------
// Draws the neural net, a browser version of neural_visualizer.py
// Left to right: image | a[0] | w[1] | a[1] | w[2] | a[2] | ... | guess | target
// -------------------------------------------------

const MAX_NEURON_PICS = 48;

// Colors as [red, green, blue], softer versions of the ones in Python
const NIGHT = [27, 31, 53], GOLD = [255, 201, 51], WHITE = [255, 255, 255];
const RED = [214, 64, 69], BLUE = [58, 104, 232];
const css = (color) => `rgb(${color.join(" ")})`;

const activationColor = (value) => [NIGHT, GOLD, value];
const weightColor = (limit) => (value) =>
  [WHITE, value < 0 ? RED : BLUE, limit ? Math.min(1, Math.abs(value) / limit) : 0];

const mix = ([from, to, amount]) => from.map((start, c) => start + (to[c] - start) * amount);

// Turns a list of numbers into a tiny picture with one pixel per number.
// {getValue(row, col)} gives a number, {color} picks two colors and how far to blend between them
function tinyPicture(rows, cols, getValue, color) {
  const tiny = document.createElement("canvas");
  tiny.width = cols;
  tiny.height = rows;
  const context = tiny.getContext("2d");
  const picture = context.createImageData(cols, rows);
  let p = 0;
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      for (const part of mix(color(getValue(row, col)))) picture.data[p++] = part;
      picture.data[p++] = 255;              // Fully solid
    }
  }
  context.putImageData(picture, 0, 0);
  return tiny;
}

// Remembers how each canvas was drawn, so it can be drawn again, still sharp, if its size changes
const drawings = new WeakMap();
const sizeWatcher = new ResizeObserver((entries) => entries.forEach(({ target }) => redraw(target)));

function show(canvas, draw) {
  const isNew = !drawings.has(canvas);
  drawings.set(canvas, draw);
  if (isNew) sizeWatcher.observe(canvas);
  redraw(canvas);
}

function redraw(canvas) {
  const scale = window.devicePixelRatio || 1;       // Keeps shapes sharp on high resolution screens
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const context = canvas.getContext("2d");
  context.scale(canvas.width / width, canvas.height / height);
  context.imageSmoothingQuality = "high";
  drawings.get(canvas)(context, width, height);
}

// A 28 x 28 picture. {smooth} blends the pixels together, otherwise each one is a sharp square
function paintPicture(canvas, getValue, color, smooth) {
  const tiny = tinyPicture(28, 28, getValue, color);
  show(canvas, (context, width, height) => {
    context.imageSmoothingEnabled = smooth;
    context.drawImage(tiny, 0, 0, width, height);
  });
}

// A layer of neurons, one dot each. The input's 784 neurons would be too tiny in a single
// column, so that column is cut into 7 pieces, placed side by side. The first piece is on the left.
// Other layers with over 40 neurons become one long bar
const INPUT_PIECES = 7;

function paintNeurons(canvas, values) {
  const count = values.length;
  const pieces = count === PIX_CT ? INPUT_PIECES : 1;
  if (count > 40 && pieces === 1) {
    const tiny = tinyPicture(count, 1, (row) => values[row], activationColor);
    show(canvas, (context, width, height) => {
      context.beginPath();
      context.roundRect(0, 0, width, height, 3);
      context.clip();
      context.drawImage(tiny, 0, 0, width, height);
    });
    return;
  }
  const colors = Array.from(values, (value) => css(mix(activationColor(value))));
  show(canvas, (context, width, height) => {
    const perPiece = count / pieces;        // Dots from top to bottom in each piece
    const spaceX = width / pieces;
    const spaceY = height / perPiece;
    const radius = Math.min(spaceX, spaceY * 0.88) / 2;
    colors.forEach((color, j) => {
      context.fillStyle = color;
      context.beginPath();
      context.arc((Math.floor(j / perPiece) + 0.5) * spaceX, (j % perPiece + 0.5) * spaceY, radius, 0, 2 * Math.PI);
      context.fill();
    });
  });
}

// All the weights between two layers. Each one is a separate tile if there is room.
// Otherwise the columns stay separate, and if even those are too thin it is one picture
function paintWeights(canvas, rows, cols, getValue, color) {
  const tiny = tinyPicture(rows, cols, getValue, color);
  show(canvas, (context, width, height) => {
    const wide = width / cols, high = height / rows;
    const gapX = wide >= 3.5 ? Math.min(2, wide * 0.18) : 0;
    const gapY = high >= 3.5 ? Math.min(2, high * 0.18) : 0;
    if (!gapX) {
      context.drawImage(tiny, 0, 0, width, height);
      return;
    }
    for (let col = 0; col < cols; col++) {
      if (!gapY) {
        context.drawImage(tiny, col, 0, 1, rows, col * wide + gapX / 2, 0, wide - gapX, height);
        continue;
      }
      for (let row = 0; row < rows; row++) {
        context.fillStyle = css(mix(color(getValue(row, col))));
        context.fillRect(col * wide + gapX / 2, row * high + gapY / 2, wide - gapX, high - gapY);
      }
    }
  });
}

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

  vis.image = addColumn(net, "image", "", training ? "Training Image" : "Input Image", "28 x 28 = 784 pixels");

  for (let i = 0; i <= last; i++) {
    if (i > 0) {
      const from = i === 1 ? "the pixels" : `layer ${i - 1}`;
      vis.w[i] = addColumn(net, `weights ${training && i === 1 ? "linked" : ""}`, i === 1 ? "tall" : "short",
        `Layer ${i} Weights`, `Connect ${from} to layer ${i}<br>w[${i}]: ${neuronCt[i]} x ${neuronCt[i - 1]}`);
    }
    const details = i === 0 ? "Pixels from<br>the image" : i === last ? `Layer ${i} output<br>neurons` : `Layer ${i}<br>neurons`;
    vis.a[i] = addColumn(net, `strip ${!training && i === 1 ? "outlined" : ""}`, i === 0 ? "tall" : "short", `Layer ${i}<br>Activations`,
      `${details}<br>a[${i}]: ${neuronCt[i]} x 1`);
  }
  vis.a[0].foot.innerHTML = `1 dot per pixel,<br>split into ${INPUT_PIECES} columns`;
  addDigits(vis.a[last].pic);
  if (training) {               // Notes with an arrow going up to the input and output neurons
    vis.a[0].col.classList.add("has-tip");
    vis.a[0].foot.innerHTML = `<p class="tip tip-up tip-input"><svg viewBox="0 0 12 22" aria-hidden="true"><path d="M6 21V2M1 8l5-6 5 6"/></svg>
      <b>Note:</b> this is really one long 784 x 1 vector, like the other layer activations. To fit the screen, it's cut into ${INPUT_PIECES} pieces, and those pieces are placed side by side.</p>`;
    vis.a[last].col.classList.add("has-tip");
    vis.a[last].foot.innerHTML = `<p class="tip tip-up"><svg viewBox="0 0 12 84" aria-hidden="true"><path d="M6 83V2M1 8l5-6 5 6"/></svg>
      <b>Watch this:</b> at first these neurons barely activate, but as the neural net trains, they slowly begin to match the Training Target vector ("the correct answer").</p>`;
  }

  vis.guess = addColumn(net, "image guess", "", "Network's Guess", "Brightest output neuron");
  vis.guess.pic.innerHTML = "";

  vis.target = addColumn(net, "strip", "short", training ? "Training<br>Target" : "Target", `The "correct answer",<br>What a[${last}] should be`);
  vis.target.col.classList.add("target");
  addDigits(vis.target.pic);
  return vis;
}

function drawWeights(vis, w) {
  for (let i = 1; i < w.length; i++) {
    const right = vis.neuronCt[i];
    const left = vis.neuronCt[i - 1];
    const limit = getLimit(w[i]);
    // Sideways, so each row lines up with a neuron on the left and each column with one on the right
    paintWeights(vis.w[i].canvas, left, right, (row, col) => w[i][col * left + row], weightColor(limit));
    vis.w[i].foot.textContent = `Color range: -${limit.toFixed(2)} to ${limit.toFixed(2)}`;
  }
}

// Before any image is given: a blank image, and plain yellow neurons
function drawBlank(vis) {
  paintPicture(vis.image.canvas, () => 0, activationColor, true);
  vis.neuronCt.forEach((count, i) => paintNeurons(vis.a[i].canvas, Array(count).fill(1)));
  paintNeurons(vis.target.canvas, Array(OUTPUTS).fill(0));
  vis.guess.pic.textContent = "";
  vis.guess.foot.textContent = "";
}

// Draws one image, what every neuron did with it, and the guess.
// {label} is the correct answer, or null for a drawing, which doesn't have one
function drawImage(vis, a, label) {
  const output = a[a.length - 1];
  const guess = argmax(output);
  paintPicture(vis.image.canvas, (row, col) => a[0][row * 28 + col], activationColor, true);
  for (let i = 0; i < a.length; i++) paintNeurons(vis.a[i].canvas, a[i]);
  paintNeurons(vis.target.canvas, Array.from({ length: OUTPUTS }, (_, d) => (d === label ? 1 : 0)));
  vis.guess.pic.textContent = guess;
  if (label === null) {
    vis.guess.foot.textContent = "";
    return;
  }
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
  box.style.setProperty("--count", shown);      // Keeps the tip next to the last picture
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
    paintPicture(canvas, (row, col) => w1[j * PIX_CT + row * 28 + col], color, false);
  });
}

// ------------------------------------
// How each neuron in a[1] is calculated, one row per neuron:
// image x weights = result,   sum + bias = z,   sigmoid(z) = a[1]
// ------------------------------------
function createNeuronMath(table, neuronCt, w1, b1) {
  const heading = (title, details) => `<th scope="col">${title ? `<b>${title}</b>` : ""}${details}</th>`;
  table.innerHTML = `<thead><tr><td></td>
    ${heading("Input Image", "28 x 28 = 784 pixels")}<td></td>
    ${heading("Layer 1 Weights", "Each column of w[1] is<br>rearranged into its own<br>28 x 28 weight matrix")}<td></td>
    ${heading("Result", "")}<td></td>${heading("Sum", "")}<td></td>${heading("Bias", "")}<td></td>${heading("z", "")}<td></td>
    ${heading("Layer 1<br>Activations", `Layer 1<br>neurons<br>a[1]: ${neuronCt[1]} x 1`)}
    <td class="note"><div class="tip tip-a1"><svg viewBox="0 0 40 12" aria-hidden="true"><path d="M39 6H2M8 1 2 6l6 5"/></svg>
      <b>Watch this:</b> these are the same neurons as the Layer 1 Activations vector, a[1].</div></td>
    </tr></thead><tbody></tbody>`;

  const limit = getLimit(w1);
  const rows = [];
  for (let j = 0; j < neuronCt[1]; j++) {
    const row = table.tBodies[0].insertRow();
    row.innerHTML = `<th scope="row">Neuron ${j}</th>
      <td><canvas></canvas></td><td>×</td><td><canvas></canvas></td><td>=</td><td><canvas></canvas></td><td>→</td>
      <td class="sum"></td><td>+</td><td>${b1[j].toFixed(2)}</td><td>=</td><td class="z"></td><td>sigmoid →</td>
      <td><canvas class="neuron"></canvas></td><td class="value"></td>`;
    const [image, weights, result, output] = row.querySelectorAll("canvas");
    // The weights and bias stay the same for every image, so they only get drawn once
    paintPicture(weights, (r, c) => w1[j * PIX_CT + r * 28 + c], weightColor(limit), false);
    rows.push({ image, result, output, sum: row.querySelector(".sum"), z: row.querySelector(".z"), value: row.querySelector(".value") });
  }
  return { rows, w1, b1, limit };
}

// Before any image is given: a blank image, plain yellow neurons, and dashes for the numbers that need an image
function drawBlankMath(math) {
  for (const row of math.rows) {
    paintPicture(row.image, () => 0, activationColor, true);
    paintPicture(row.result, () => 0, weightColor(math.limit), false);
    paintNeurons(row.output, [1]);
    for (const number of [row.sum, row.z, row.value]) number.textContent = "–";
  }
}

// Fills in the rows for one image. {a} is every layer's activations for that image
function drawNeuronMath(math, a) {
  math.rows.forEach((row, j) => {
    // Each weight times its matching pixel
    const results = a[0].map((pixel, p) => pixel * math.w1[j * PIX_CT + p]);
    const sum = results.reduce((total, result) => total + result, 0);
    paintPicture(row.image, (r, c) => a[0][r * 28 + c], activationColor, true);
    paintPicture(row.result, (r, c) => results[r * 28 + c], weightColor(math.limit), false);      // Same color scale as the weights
    paintNeurons(row.output, [a[1][j]]);
    row.sum.textContent = sum.toFixed(2);
    row.z.textContent = (sum + math.b1[j]).toFixed(2);
    row.value.textContent = a[1][j].toFixed(2);
  });
}

function addColorKeys(box) {
  box.innerHTML = `
    <div>Neuron: how strongly it is on
      <div class="bar" style="background:linear-gradient(to right, ${css(NIGHT)}, ${css(GOLD)})"></div>
      <div class="ends"><span>0 (off)</span><span>1 (fully on)</span></div></div>
    <div>Weight: how one neuron affects the next
      <div class="bar" style="background:linear-gradient(to right, ${css(RED)}, white, ${css(BLUE)})"></div>
      <div class="ends"><span>Negative (turns it down)</span><span>0</span><span>Positive (turns it up)</span></div></div>
    <p class="tip bias-note"><b>Note:</b> to keep things simple, this diagram doesn't show the biases. They are still used in the underlying code.</p>`;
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
  ctx.font = '12px Figtree, system-ui, sans-serif';

  const top = 0.15;             // The y axis always goes from 0 to 0.15, same as the Python version
  const x = (step) => PLOT.left + (step / numSteps) * (width - PLOT.left - PLOT.right);
  const y = (cost) => height - PLOT.bottom - (cost / top) * (height - PLOT.top - PLOT.bottom);

  ctx.fillStyle = "#596273";
  ctx.strokeStyle = "#e9ecf1";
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
  drawLine(costs, "#bccbf5", 1);
  if (smooth.length > 1) {      // A soft fill under the smoothed line
    const fill = ctx.createLinearGradient(0, PLOT.top, 0, height - PLOT.bottom);
    fill.addColorStop(0, "rgb(58 104 232 / .22)");
    fill.addColorStop(1, "rgb(58 104 232 / .03)");
    ctx.fillStyle = fill;
    ctx.beginPath();
    ctx.moveTo(x(1), y(0));
    smooth.forEach((cost, s) => ctx.lineTo(x(s + 1), y(cost)));
    ctx.lineTo(x(smooth.length), y(0));
    ctx.fill();
  }
  drawLine(smooth, "#2b50c8", 2.5);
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
