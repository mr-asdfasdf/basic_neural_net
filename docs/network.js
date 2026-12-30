// -------------------------------------------------
// The neural network math, a JavaScript version of neural_train.py.
// Used by both worker.js (training) and app.js (testing).
//
// Python stores w[1] as a grid of rows and columns. Here it is one long list, row after row,
// because that is much faster in a browser. Row j, column k is found at position j * columns + k.
// -------------------------------------------------

const PIX_CT = 28 * 28;
const OUTPUTS = 10;

// ------------------------------------
// RANDOM NUMBERS
// The same algorithm NumPy uses (Mersenne Twister), so a seed gives the same numbers here as in Python
// ------------------------------------
class NumpyRandom {
  // Same as np.random.seed(seed)
  constructor(seed) {
    this.state = new Uint32Array(624);
    this.state[0] = seed;
    for (let i = 1; i < 624; i++) {
      const prev = this.state[i - 1] ^ (this.state[i - 1] >>> 30);
      this.state[i] = Math.imul(1812433253, prev) + i;
    }
    this.position = 624;
    this.saved = null;          // randn makes numbers in pairs, the second one waits here
  }

  // A random whole number from 0 to 4294967295
  nextInt() {
    const s = this.state;
    if (this.position === 624) {
      for (let i = 0; i < 624; i++) {
        const y = (s[i] & 0x80000000) | (s[(i + 1) % 624] & 0x7fffffff);
        s[i] = s[(i + 397) % 624] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
      }
      this.position = 0;
    }
    let y = s[this.position++];
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= y >>> 18;
    return y >>> 0;
  }

  // A random decimal from 0 to 1
  nextDecimal() {
    const high = this.nextInt() >>> 5;
    const low = this.nextInt() >>> 6;
    return (high * 67108864 + low) / 9007199254740992;
  }

  // Same as np.random.randn(), a bell curve centered on 0
  randn() {
    if (this.saved !== null) {
      const value = this.saved;
      this.saved = null;
      return value;
    }
    let x1, x2, r2;
    do {
      x1 = 2 * this.nextDecimal() - 1;
      x2 = 2 * this.nextDecimal() - 1;
      r2 = x1 * x1 + x2 * x2;
    } while (r2 >= 1 || r2 === 0);
    const f = Math.sqrt(-2 * Math.log(r2) / r2);
    this.saved = f * x1;
    return f * x2;
  }

  // Same as np.random.randint(0, high), so {high} itself is never picked
  randint(high) {
    const largest = high - 1;
    if (largest === 0) return 0;
    const mask = 2 ** (32 - Math.clz32(largest)) - 1;
    let value;
    do {
      value = (this.nextInt() & mask) >>> 0;
    } while (value > largest);
    return value;
  }

  // Same as np.random.permutation(count), the numbers 0 to count - 1 in a random order
  permutation(count) {
    const order = Array.from({ length: count }, (_, i) => i);
    for (let i = count - 1; i > 0; i--) {
      const j = this.randint(i + 1);
      [order[i], order[j]] = [order[j], order[i]];
    }
    return order;
  }
}

function sigmoid(z) {
  return 1 / (1 + Math.exp(-z));
}

// ------------------------------------
// STARTING PARAMETERS, same as create_weights and create_biases
// ------------------------------------
function createParameters(neuronCt, random) {
  const w = [null];             // [0] is unused, just like in Python
  const b = [null];
  for (let i = 1; i < neuronCt.length; i++) {
    const rows = neuronCt[i];
    const cols = neuronCt[i - 1];
    w[i] = new Float64Array(rows * cols);
    for (let p = 0; p < w[i].length; p++) w[i][p] = random.randn() / Math.sqrt(cols);
    b[i] = new Float64Array(rows);
  }
  return { w, b };
}

// ------------------------------------
// FORWARD PROPAGATION, returns the activations of every layer
// ------------------------------------
function forward(neuronCt, w, b, pixels) {
  const a = [pixels];
  for (let i = 1; i < neuronCt.length; i++) {
    const cols = neuronCt[i - 1];
    const next = new Float64Array(neuronCt[i]);
    for (let j = 0; j < next.length; j++) {
      let z = b[i][j];
      for (let k = 0; k < cols; k++) z += w[i][j * cols + k] * a[i - 1][k];
      next[j] = sigmoid(z);
    }
    a.push(next);
  }
  return a;
}

// ------------------------------------
// BACKWARD PROPAGATION, adds this image's gradients onto the running sums
// ------------------------------------
function backward(neuronCt, w, a, label, sumW, sumB) {
  const last = neuronCt.length - 1;

  // Pc_Pa: how much the cost changes when each final activation changes
  let Pc_Pa = new Float64Array(neuronCt[last]);
  for (let j = 0; j < Pc_Pa.length; j++) {
    const target = j === label ? 1 : 0;
    Pc_Pa[j] = 2 * (a[last][j] - target) / Pc_Pa.length;
  }

  for (let L = last; L > 0; L--) {
    const cols = neuronCt[L - 1];
    const Pc_Pa_new = new Float64Array(cols);
    for (let j = 0; j < neuronCt[L]; j++) {
      const Pa_Pz = a[L][j] * (1 - a[L][j]);        // Slope of the sigmoid
      const Pc_Pz = Pc_Pa[j] * Pa_Pz;               // Chain rule
      const row = j * cols;
      sumB[L][j] += Pc_Pz;
      for (let k = 0; k < cols; k++) sumW[L][row + k] += Pc_Pz * a[L - 1][k];
      // Layer 0 is the image. It can't be changed, so its gradient isn't needed
      if (L > 1) for (let k = 0; k < cols; k++) Pc_Pa_new[k] += Pc_Pz * w[L][row + k];
    }
    Pc_Pa = Pc_Pa_new;
  }
}

// Cost of one image: the average of (activation - target) squared
function imageCost(output, label) {
  let sum = 0;
  for (let j = 0; j < output.length; j++) sum += (output[j] - (j === label ? 1 : 0)) ** 2;
  return sum / output.length;
}

// Position of the largest number, same as np.argmax
function argmax(list) {
  let best = 0;
  for (let j = 1; j < list.length; j++) if (list[j] > list[best]) best = j;
  return best;
}

// ------------------------------------
// LOADING THE MNIST FILES
// ------------------------------------
async function loadIdx(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Could not download ${path} (error ${response.status})`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  // Gzip files start with 31, 139. Some web servers unzip the file before it gets here
  if (bytes[0] !== 31 || bytes[1] !== 139) return bytes;
  const unzipped = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(unzipped).arrayBuffer());
}

// {name} is "train" or "t10k"
async function loadDataset(name) {
  const [images, labels] = await Promise.all([
    loadIdx(`data/${name}-images-idx3-ubyte.gz`),
    loadIdx(`data/${name}-labels-idx1-ubyte.gz`),
  ]);
  return { images, labels, count: labels.length - 8 };
}

function getPixels(data, n) {
  const pixels = new Float64Array(PIX_CT);
  const start = 16 + n * PIX_CT;                    // The first 16 bytes describe the file
  for (let p = 0; p < PIX_CT; p++) pixels[p] = data.images[start + p] / 255;
  return pixels;
}

function getLabel(data, n) {
  return data.labels[8 + n];
}
