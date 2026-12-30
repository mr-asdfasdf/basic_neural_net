# Basic Neural Net

A small neural network that reads handwritten digits, written in Python with NumPy and no machine learning libraries.

**[Try the live website](https://mr-asdfasdf.github.io/basic_neural_net/)** to train a network in your browser, watch its weights change as it learns, and test it on digits you draw yourself.

[![The website after training a network](docs/images/website.png)](https://mr-asdfasdf.github.io/basic_neural_net/)

## Why I made this

- To learn how neural nets work
- To get more comfortable with Python

I watched [3Blue1Brown's neural network videos](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi), worked out the partial derivatives on paper, and then wrote the code.

## How I used AI

- **Written by hand:** the neural net and its training and testing code (`neural_train.py` and `neural_test.py`). I only asked Claude for help with errors I couldn't resolve.
- **Vibe coded with Claude:** the visualizer (`neural_visualizer.py`) and the website (`docs/`), including converting the Python code to JavaScript.

## How it works

`neural_train.py` builds this network by default:

| Layer | Neurons |
| --- | --- |
| Input, one for each pixel of a 28 x 28 image | 784 |
| Hidden layer 1 | 24 |
| Hidden layer 2 | 24 |
| Output, one for each digit from 0 to 9 | 10 |

Each training step does the following:

1. **Forward propagation:** run a batch of 100 images through the network to get its guesses.
2. **Backward propagation:** work out how much each weight and bias added to the error.
3. **Gradient descent:** adjust every weight and bias a little to reduce the error.

By default, it trains for 10,000 steps on the MNIST dataset of handwritten digits, which is included in this repo.

## Run it yourself

You need Python 3. The commands below are for Mac and Linux.

```bash
git clone https://github.com/mr-asdfasdf/basic_neural_net.git
cd basic_neural_net
python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib
```

Test the trained network that comes with the repo:

```bash
python neural_test.py
```

Train a new one:

```bash
python neural_train.py
```

Training saves the new network as `param2.pkl`. To test it, change `import_file_name` in `neural_test.py` to `"param2.pkl"`.

## Files

| File | What it does |
| --- | --- |
| `neural_train.py` | Trains the network and saves its weights and biases |
| `neural_test.py` | Tests a saved network on 100 images it wasn't trained on |
| `neural_visualizer.py` | Draws the network while it trains and is tested |
| `param1.pkl` | A trained network, ready to test (it has 16 neurons in each hidden layer, not 24) |
| `docs/` | The website |
