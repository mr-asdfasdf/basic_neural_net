# -------------------------------------------------
# -------------------------------------------------
# Functions to draw the neural net, shared by neural_train.py and neural_test.py
#
# Layout, left to right:
#   image | a[0] | w[1] | a[1] | w[2] | a[2] | w[3] | a[3] | guess
# Along the bottom, during training:
#   w[1] again, with each Layer 1 neuron's weights drawn as a picture the shape of the image
# Along the bottom, during testing:
#   one row for each Layer 1 neuron, showing how its value in a[1] is calculated
#
# IMPORTANT: do not import neural_train.py or neural_test.py in this file.
# They import this file, so importing them back would make a circle.
# -------------------------------------------------
# -------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle

# ------------------------------------
# COLORS
# ------------------------------------
# A colormap turns a number into a color, blending between the colors listed
activation_colors = LinearSegmentedColormap.from_list("activations", ["black", "gold"])          # 0 = black, 1 = yellow
weight_colors = LinearSegmentedColormap.from_list("weights", ["firebrick", "white", "royalblue"])  # negative = red, 0 = white, positive = blue

link_color = "teal"          # Outline and arrows that connect w[1] to the neuron pictures

# ------------------------------------
# LAYOUT, all sizes are fractions of the main section of the window (0 to 1), except the ones in inches
# ------------------------------------
image_width      = 0.11         # Width of the image box and the guess box
activation_width = 0.018        # Width of each yellow strip
max_weight_width = 0.13         # Widest a weight block can be, they shrink if there are many layers
gap              = 0.022        # Empty space between neighbors
tall_height      = 0.76         # Height used for the input layer (the 784 pixels)
short_height     = 0.40         # Height used for every other layer
middle           = 0.452        # Vertical center line that everything is lined up on


window_width     = 15           # Inches
cost_plot_width  = 2.65         # Inches, width of the cost plot, which is added to the right side during training
target_space     = 0.75         # Inches, room for the target strip, just to the right of the output layer
cost_text_space  = 2.0          # Inches, room for the cost of the last image, which takes the place of the guess box during training
max_pixels       = 1700         # Widest the training window can be on the screen, everything shrinks to fit. Raise it for a big monitor
main_height      = 5.9          # Inches, height of the main section
strip_height     = 3.2          # Inches, height of the strip of neuron pictures along the bottom
max_neuron_pics  = 48           # Most neuron pictures that fit in the strip
math_row_height  = 1.1          # Inches, height of one row of the a[1] math during testing. Raise it for bigger pictures
math_rows_space  = 5.5          # Inches, height of the part of the table you can see at once, scroll to see the rest
math_top_height  = 1.6          # Inches, room for the headings above those rows
max_tall_pixels  = 900          # Tallest the testing window can be on the screen, everything shrinks to fit


def get_height(i):
    # The input layer gets a tall strip, all other layers get a short strip
    return tall_height if i == 0 else short_height


def get_weight_width(num_levels):
    # Add up the space used by everything except the weight blocks, then split what is left between the blocks
    num_layers = num_levels - 1
    used = 0.02 + 2 * image_width + num_levels * activation_width + (num_levels + num_layers + 2) * gap
    return min(max_weight_width, (0.98 - used) / num_layers)


def get_testing_width(num_levels):
    # Width of the whole window in inches during testing, wide enough for the target and the guess box
    num_layers = num_levels - 1
    return (0.02 + 2 * image_width + num_levels * activation_width + (num_levels + num_layers + 2) * gap
            + num_layers * get_weight_width(num_levels)) * window_width + target_space + 0.2      # 0.2 is the right margin


def get_training_width(num_levels):
    # Width of the whole window in inches during training, wide enough for the target, the cost of the last image, and the cost plot
    num_layers = num_levels - 1
    layers_end = (0.02 + image_width + num_levels * activation_width + (num_levels + num_layers + 2) * gap
                  + num_layers * get_weight_width(num_levels)) * window_width
    # 0.65 is room for the plot's axis labels, 0.24 is the right margin
    return max(layers_end + target_space + cost_text_space + 0.65 + cost_plot_width + 0.24, window_width + 0.1)


def add_box(fig, left, width, height, title):
    # Adds one empty box to the window, centered vertically, with no tick marks
    box = fig.add_axes([left, middle - height / 2, width, height])
    box.set_xticks([])
    box.set_yticks([])
    box.set_title(title, fontsize=9)
    return box


def add_unit_lines(box, i, neurons, cols):
    # Draws thin lines across an activation strip, so it looks like a stack of individual units
    if i == 0:
        step = cols         # 784 lines would not fit, so the input gets a line after each row of image pixels
    elif neurons <= 40:
        step = 1            # A line between every neuron
    else:
        return              # Too many neurons, the lines would cover up the colors
    for edge in range(step, neurons, step):
        box.axhline(edge - 0.5, color="dimgray", linewidth=0.8)     # Neuron 0 is centered on 0, so its bottom edge is at 0.5


def add_labels(box, heading, details):
    # Bold heading on top, with smaller lines of detail between the heading and the box
    box.set_title(details, fontsize=8.5)
    box.annotate(heading, xy=(0.5, 1), xycoords="axes fraction", xytext=(0, 42), textcoords="offset points",
                 fontsize=9.5, fontweight="bold", ha="center", va="bottom")      # 42 leaves room for 3 lines of detail


def get_image_details(rows, cols):
    return f"Input Image\n(Handwritten Digit)\n{rows} x {cols} = {rows * cols} Pixels"


def get_activation_details(i, neuron_ct):
    # First level is the input, last level is the output
    if i == 0:
        description = "Pixels From\nthe Image"
    elif i == len(neuron_ct) - 1:
        description = f"Layer {i} Output\nNeurons"
    else:
        description = f"Layer {i}\nNeurons"
    return f"{description}\na[{i}]: {neuron_ct[i]} x 1"


def get_weight_details(i, neuron_ct, narrow):
    # {narrow} is True when the blocks are too thin to fit the word "Neurons"
    neurons = "" if narrow else " Neurons"
    came_from = "Pixels" if i == 1 else f"Layer {i-1}{neurons}"
    return f"Connect {came_from}\nto Layer {i}{neurons}\nw[{i}]: {neuron_ct[i]} x {neuron_ct[i-1]}"


def add_color_key(fig, left, colors, title, low_label, middle_label, high_label):
    # Draws a small color bar that explains what the colors mean
    box = fig.add_axes([left, 0.12, 0.17, 0.025])
    box.imshow(np.linspace(0, 1, 100).reshape(1, 100), cmap=colors, aspect="auto")     # 100 numbers blending from 0 to 1
    box.set_yticks([])
    box.set_xticks([0, 49.5, 99], [low_label, middle_label, high_label], fontsize=8)    # Labels at the left, middle, and right
    box.set_title(title, fontsize=9)
    return box


def choose_grid(shown, area_width, area_height, label_height):
    # Tries different numbers of rows, up to 4, and keeps whichever makes the pictures biggest. All sizes are in inches
    fewest_rows = 1 if shown <= 8 else 2                    # More than 8 pictures always get at least 2 rows
    best_size = 0
    for num_rows in range(fewest_rows, 5):
        num_cols = int(np.ceil(shown / num_rows))           # Pictures per row, rounded up so they all fit
        size = min(0.9 * area_width / num_cols, area_height / num_rows - label_height)
        if size > best_size:
            best_size, best_cols, best_rows = size, num_cols, num_rows
    return best_size, best_cols, best_rows


def add_neuron_pics(strip, neurons, rows, cols):
    # Outline around the whole strip, the same color as the outline around w[1]
    strip.add_artist(Rectangle((0.01, 0.015), 0.98, 0.965, fill=False, edgecolor=link_color, linewidth=1.5))

    # Label across the top of the strip, in the same style as the other weight labels
    shown = min(neurons, max_neuron_pics)
    strip.text(0.5, 0.92, "Layer 1 Weights (Just Visually Rearranged)", fontsize=9.5, fontweight="bold", ha="center")
    only_first = f"  (Only the first {shown} are shown.)" if shown < neurons else ""
    details = (f"Each image below is one column of weights from w[1] above.  It is another way to visualize w[1].  The long column ({rows * cols} x 1) is "
               f"split into {rows} rows of {cols} and stacked to match the size of the input images ({rows} x {cols}).\n"
               f"The weights in each image are the ones that affect its matching neuron in a[1], so there is one image for each of the {neurons} neurons.{only_first}\n"
               "If the input image, a[0], is active in a blue area, that neuron's value in the following layer, a[1], goes up.  "
               "If it is active in a red area, that neuron's value goes down.")
    strip.text(0.5, 0.905, details, fontsize=8.5, ha="center", va="top")

    # Pictures below the label, sizes in inches
    area_width = 0.96 * window_width
    area_top = strip_height - 0.77                          # Leaves room for the label
    area_height = area_top - 0.10
    label_height = 0.20                                     # Room above each picture for its title
    size, num_cols, num_rows = choose_grid(shown, area_width, area_height, label_height)
    col_spacing = min(area_width / num_cols, size * 1.35)   # Distance from one picture to the next one over
    row_spacing = area_height / num_rows                    # Distance from one row to the next row down
    row_width = num_cols * col_spacing - (col_spacing - size)
    area_left = (window_width - row_width) / 2              # Centers the rows in the window

    neuron_pics = []
    for j in range(shown):
        row = j // num_cols                                 # // divides and rounds down, giving which row this picture is in
        col = j % num_cols                                  # % is the remainder, giving how far along the row it is
        left = area_left + col * col_spacing
        bottom = area_top - row * row_spacing - label_height - size
        # Dividing by the strip's size turns inches into fractions
        box = strip.add_axes([left / window_width, bottom / strip_height, size / window_width, size / strip_height])
        box.set_xticks([])
        box.set_yticks([])
        # The full title only fits when there are 32 or fewer pictures
        title = f"Column {j} of w[1]" if shown <= 32 else f"Column {j}"
        box.set_title(title, fontsize=7 if num_cols <= 14 else 6, pad=3)
        neuron_pics.append(box.imshow(np.zeros((rows, cols)), cmap=weight_colors, aspect="auto"))
    return neuron_pics


def add_link(everything, box):
    # Outlines the w[1] box, then draws an arrow from each of its bottom corners down to the strip of neuron pictures
    for edge in box.spines.values():
        edge.set_edgecolor(link_color)
        edge.set_linewidth(2)

    position = box.get_position()                           # Where the box is, as fractions of the main section
    total_height = main_height + strip_height
    start = (strip_height + position.y0 * main_height) / total_height       # Bottom of w[1], as a fraction of the whole window
    end = 0.98 * strip_height / total_height                                # Top of the strip's outline
    for x in [position.x0 + 0.004, position.x1 - 0.004]:
        everything.add_artist(FancyArrowPatch((x, start), (x, end), transform=everything.transSubfigure, color=link_color,
                                          arrowstyle="-|>", mutation_scale=16, linewidth=2, shrinkA=0, shrinkB=0))


def add_target(fig, left, neuron_ct, title):
    # Target strip, to the right of the output layer. {left} is where it starts
    last = len(neuron_ct) - 1
    outputs = neuron_ct[-1]
    box = add_box(fig, left, activation_width, short_height, "")
    add_labels(box, title, f"What a[{last}]\nShould Be\ny: {outputs} x 1")
    target_pic = box.imshow(np.zeros((outputs, 1)), cmap=activation_colors, vmin=0, vmax=1, aspect="auto")
    box.set_xlabel("Color Range:\n0 to 1", fontsize=8.5)
    box.yaxis.tick_right()
    box.set_yticks(range(outputs))                          # Numbers the blocks 0 to 9, same as the output layer
    add_unit_lines(box, last, outputs, 0)
    return target_pic


def add_cost_plot(window, total_width, num_steps):
    total_height = main_height + strip_height
    plot_left = total_width - cost_plot_width - 0.24        # Inches, puts the plot against the right side of the window
    plot_bottom = strip_height + 2.75                       # Inches, leaves room below for the note and the parameter math
    plot_height = 2.15                                      # Inches

    # Dividing by the window's size turns inches into fractions
    box = window.add_axes([plot_left / total_width, plot_bottom / total_height, cost_plot_width / total_width, plot_height / total_height])
    box.set_xlim(0, num_steps)
    box.set_ylim(0, 0.15)
    box.set_xlabel("Training Step", fontsize=8.5)
    box.set_ylabel("Cost (Lower Is Better)", fontsize=8.5)
    box.tick_params(labelsize=8)
    box.grid(color="gainsboro", linewidth=0.6)

    curve, = box.plot([], [], color="lightsteelblue", linewidth=0.8, label="Cost at Each Step")
    smooth_curve, = box.plot([], [], color="navy", linewidth=1.8, label="Smoothed Cost")
    box.legend(fontsize=8, loc="upper right")

    # Title, step count, and current cost, in big text above the plot
    # Heights are inches above the plot, divided by {plot_height} because 1 is the top of the plot and 0 is the bottom
    box.text(0.5, 1 + 0.73 / plot_height, "Gradient Descent", fontsize=13, fontweight="bold", ha="center", transform=box.transAxes)
    step_text = box.text(0.5, 1 + 0.49 / plot_height, f"Step: 0 of {num_steps:,}", fontsize=11, ha="center", transform=box.transAxes)
    cost_text = box.text(0.5, 1 + 0.07 / plot_height, "Current Cost:", fontsize=11, ha="center", transform=box.transAxes)

    # Note under the plot, stays blank until {update_last_image} is used
    plot_note = box.text(0.5, -0.47 / plot_height, "", fontsize=8.5, ha="center", va="top", color="dimgray", transform=box.transAxes)

    return {
        "plot_note": plot_note,
        "curve": curve,
        "smooth_curve": smooth_curve,
        "step_text": step_text,
        "cost_text": cost_text,
        "num_steps": num_steps
    }


def add_parameter_math(window, total_width, neuron_ct):
    # Shows how many parameters the network has, below the cost plot, with one line of math for each layer
    total_height = main_height + strip_height
    right = total_width - 0.24                              # Inches, lines up with the right side of the plot
    left = right - cost_plot_width                          # Inches, lines up with the left side of the plot
    height = strip_height + 1.1                             # Inches, moves down as lines are added

    # Every neuron has 1 weight for each neuron in the layer before it, plus 1 bias
    total = sum(neuron_ct[i] * neuron_ct[i-1] + neuron_ct[i] for i in range(1, len(neuron_ct)))
    window.text(left / total_width, height / total_height, f"Total Parameters: {total:,}", fontsize=11, fontweight="bold")

    for i in range(1, len(neuron_ct)):
        height = height - 0.2
        layer_total = neuron_ct[i] * neuron_ct[i-1] + neuron_ct[i]
        window.text(left / total_width, height / total_height, f"Layer {i}", fontsize=9)
        window.text((left + 0.75) / total_width, height / total_height, f"{neuron_ct[i]} x {neuron_ct[i-1]} + {neuron_ct[i]}", fontsize=9)
        window.text(right / total_width, height / total_height, f"{layer_total:,}", fontsize=9, ha="right")


def add_neuron_math(area, neuron_ct, rows, cols, height):
    # One row for each Layer 1 neuron, from left to right:   image x weights = result,   sum + bias = z,   sigmoid(z) = a[1]
    neurons = neuron_ct[1]

    visible = height - math_top_height                      # Inches of the table that can be seen at once
    table_height = neurons * math_row_height                # Inches of the whole table

    # Two invisible boxes, so everything inside them can be placed using inches
    # {top} holds the headings and stays still. {box} holds the rows and can scroll
    top = area.add_axes([0, visible / height, 1, math_top_height / height])
    top.set_xlim(0, window_width)
    top.set_ylim(0, math_top_height)
    top.axis("off")
    box = area.add_axes([0, 0, 1, visible / height])
    box.axis("off")

    def add_picture(x, y, data, colors, low, high):
        # Draws a small square picture centered on {x}, {y}
        size = 0.89 * math_row_height
        left, bottom = x - size / 2, y - size / 2
        pic = box.imshow(data, cmap=colors, vmin=low, vmax=high, aspect="auto", extent=(left, left + size, bottom, bottom + size))
        box.add_patch(Rectangle((left, bottom), size, size, fill=False, edgecolor="gray", linewidth=0.6))
        return pic

    def add_text(x, y, words, size=9.5, **style):
        # clip_on hides words that are scrolled out of view
        return box.text(x, y, words, fontsize=size, ha="center", va="center", clip_on=True, **style)

    top.text(window_width / 2, math_top_height - 0.2, "Activation Example: In Layer 1, How Each Neuron in a[1] Is Calculated",
             fontsize=13, fontweight="bold", ha="center", va="center")
    scroll_note = f"\nScroll, or Use Up / Down Arrow Keys, to See All {neurons} Neurons" if table_height > visible else ""
    top.text(window_width / 2, math_top_height - 0.38,
             "Each pixel of the image is multiplied by its matching weight.  All of those results are summed, the bias is added, "
             f"and sigmoid squashes the total to between 0 and 1.{scroll_note}", fontsize=8.5, ha="center", va="top")

    # Headings above the pictures, matching the labels in the main section where they show the same thing
    heading_y = 0.06
    for x, heading, details in [(3.6, "", get_image_details(rows, cols)),
                                (5.3, "Layer 1 Weights", f"Each column of w[1] is\nrearranged into its own\n{rows} x {cols} weight matrix"),
                                (6.9, "Result", ""), (8.2, "Sum", ""), (9.3, "Bias", ""), (10.4, "z", ""),
                                (12.1, "Layer 1\nActivations", get_activation_details(1, neuron_ct))]:
        top.text(x, heading_y, details, fontsize=8.5, ha="center", va="bottom")
        bold_y = heading_y + (0.48 if details else 0)       # Bold heading goes above the 3 lines of detail
        top.text(x, bold_y, heading, fontsize=9.5, fontweight="bold", ha="center", va="bottom")

    pics = []
    for j in range(neurons):
        y = table_height - (j + 0.5) * math_row_height      # Middle of this row, row 0 is at the top

        add_text(2.4, y, f"Neuron {j}", 8.5)
        blank = np.zeros((rows, cols))
        image = add_picture(3.6, y, blank, activation_colors, 0, 1)
        add_text(4.45, y, "×", 12)
        weights = add_picture(5.3, y, blank, weight_colors, -1, 1)
        add_text(6.1, y, "=", 12)
        result = add_picture(6.9, y, blank, weight_colors, -1, 1)
        add_text(7.7, y, "→", 11)
        total = add_text(8.2, y, "")
        add_text(8.75, y, "+", 11)
        bias = add_text(9.3, y, "")
        add_text(9.85, y, "=", 11)
        z = add_text(10.4, y, "")
        add_text(11.2, y, "sigmoid →", 8.5)
        output = add_picture(12.1, y, np.zeros((1, 1)), activation_colors, 0, 1)
        value = add_text(12.95, y, "")

        pics.append({"image": image, "weights": weights, "result": result, "output": output,
                     "total": total, "bias": bias, "z": z, "value": value})

    # Set last, because adding pictures changes the limits
    box.set_xlim(0, window_width)
    box.set_ylim(table_height - visible, table_height)      # Starts at the top of the table

    # Scroll bar on the right side, only if there is something to scroll to
    handle = None
    if table_height > visible:
        bar = area.add_axes([0.965, 0.01, 0.007, visible / height - 0.01])
        bar.set_xticks([])
        bar.set_yticks([])
        bar.set_facecolor("whitesmoke")
        bar.set_xlim(0, 1)
        bar.set_ylim(0, table_height)
        handle = bar.add_patch(Rectangle((0, table_height - visible), 1, visible, color="darkgray"))

    table = {"box": box, "handle": handle, "visible": visible, "table_height": table_height}
    return pics, table


def scroll_table(vis, inches):
    # Moves the view of the a[1] table. Positive {inches} goes down the table, negative goes back up
    table = vis["math_table"]
    if table is None or table["handle"] is None:
        return
    bottom = table["box"].get_ylim()[0] - inches
    bottom = max(0, min(bottom, table["table_height"] - table["visible"]))      # Stops at both ends of the table
    table["box"].set_ylim(bottom, bottom + table["visible"])
    table["handle"].set_y(bottom)
    vis["fig"].canvas.draw_idle()


def show_neuron_math(vis, a):
    # Fills in the rows for one image. {a} is every layer's activations for that image
    for j, row in enumerate(vis["neuron_math"]):
        weights = vis["w1"][j]                              # Row j of w[1], all the weights going into neuron j
        result = weights * a[0][:, 0]                       # Each weight times its matching pixel
        total = np.sum(result)

        row["image"].set_data(a[0].reshape(vis["image_shape"]))
        row["weights"].set_data(weights.reshape(vis["image_shape"]))
        row["result"].set_data(result.reshape(vis["image_shape"]))
        row["weights"].set_clim(-vis["w1_limit"], vis["w1_limit"])
        row["result"].set_clim(-vis["w1_limit"], vis["w1_limit"])     # Same color scale as the weights
        row["output"].set_data(a[1][j:j+1])
        row["total"].set_text(f"{total:.2f}")
        row["value"].set_text(f"{a[1][j, 0]:.2f}")

        # The bias and z are only known if {b} was given to update_weights
        if vis["b1"] is None:
            row["bias"].set_text("b")
            row["z"].set_text("z")
        else:
            row["bias"].set_text(f"{vis['b1'][j, 0]:.2f}")
            row["z"].set_text(f"{total + vis['b1'][j, 0]:.2f}")


def refresh(vis):
    # Asks the window to redraw itself with the newest data
    vis["fig"].canvas.draw_idle()
    vis["fig"].canvas.flush_events()


# ------------------------------------
# CREATE THE WINDOW, call this once before the main loop
# ------------------------------------
# {num_steps} is optional. Give it when training, to get the step count, current cost, and cost plot
def create_visualizer(neuron_ct, rows, cols, num_steps=None):
    num_levels = len(neuron_ct)
    weight_width = get_weight_width(num_levels)
    narrow = weight_width < 0.12            # True when there are so many layers that the weight blocks get thin
    space = "\n" if narrow else " "         # Splits the weight headings onto 2 lines when the blocks are narrow

    # One window, split into a main section on top and a strip along the bottom
    if num_steps is None:
        # Testing: the main section, a little wider if there are many layers, with the a[1] math below it
        total_width = max(window_width, get_testing_width(num_levels))
        math_height = math_top_height + min(math_rows_space, neuron_ct[1] * math_row_height)
        dpi = min(100, max_tall_pixels / (main_height + math_height))
        window = plt.figure(figsize=(total_width, main_height + math_height), dpi=dpi)
        everything = window.subfigures(1, 2, width_ratios=[window_width, total_width - window_width + 0.01])[0]
        fig, math_area = everything.subfigures(2, 1, height_ratios=[main_height, math_height])
    else:
        total_width = get_training_width(num_levels)
        dpi = min(100, max_pixels / total_width)        # Pixels per inch, lower makes everything smaller
        window = plt.figure(figsize=(total_width, main_height + strip_height), dpi=dpi)
        everything = window.subfigures(1, 2, width_ratios=[window_width, total_width - window_width])[0]     # [0] is the left part, the right part is for the plot
        fig, strip = everything.subfigures(2, 1, height_ratios=[main_height, strip_height])

    activation_pics = [None] * num_levels       # The yellow strips, activation_pics[i] shows a[i]
    weight_pics = [None] * num_levels           # The blue blocks, weight_pics[i] shows w[i], [0] is unused just like w[0]
    left = 0.02                                 # Where the next box starts, moves right as boxes are added

    image_title = get_image_details(rows, cols)
    if num_steps is not None:
        image_title = f"Example of a\nTraining Input Image\n{rows} x {cols} = {rows * cols} Pixels"
    # Test image, starts out blank
    box = add_box(fig, left, image_width, image_width * window_width / main_height, image_title)
    image_pic = box.imshow(np.zeros((rows, cols)), cmap=activation_colors, vmin=0, vmax=1, aspect="auto")
    image_pic.set_visible(False)
    left = left + image_width + gap

    for i in range(num_levels):
        # Weights leading into this level. There are none leading into level 0
        if i > 0:
            box = add_box(fig, left, weight_width, get_height(i-1), "")
            add_labels(box, f"Layer {i}{space}Weights", get_weight_details(i, neuron_ct, narrow))
            weight_pics[i] = box.imshow(np.zeros((neuron_ct[i-1], neuron_ct[i])), cmap=weight_colors, aspect="auto")
            left = left + weight_width + gap

        # Activations of this level, all 1's makes it plain yellow until real activations are given
        box = add_box(fig, left, activation_width, get_height(i), "")
        add_labels(box, f"Layer {i}\nActivations", get_activation_details(i, neuron_ct))
        activation_pics[i] = box.imshow(np.ones((neuron_ct[i], 1)), cmap=activation_colors, vmin=0, vmax=1, aspect="auto")
        add_unit_lines(box, i, neuron_ct[i], cols)
        left = left + activation_width + gap

    # {box} is still the final activation strip, so label its neurons 0 to 9 on the right side
    box.yaxis.tick_right()
    box.set_yticks(range(neuron_ct[-1]))
    left = left + gap

    # Target strip, shows what the output layer should have been
    target_pic = add_target(fig, left, neuron_ct, "Target" if num_steps is None else "Training\nTarget")
    left = left + target_space / window_width

    # Cost of the last image, only during training
    image_cost_text = None
    if num_steps is not None:
        text_middle = left + cost_text_space / 2 / window_width
        image_cost_text = fig.text(text_middle, middle, "", fontsize=11, ha="center", va="center", linespacing=1.6)

    # Guessed number, starts out blank
    box = add_box(fig, left, image_width, image_width * window_width / main_height, "Network's Guess\n(Brightest Output Neuron)")
    guess_text = box.text(0.5, 0.5, "", fontsize=50, ha="center", va="center", transform=box.transAxes)

    # "Correct!" or "Wrong!" label just below the guess box, starts out blank
    result_text = box.text(0.5, -0.15, "", fontsize=20, ha="center", va="center", transform=box.transAxes)

    # The correct number, below the Correct!/Wrong! label, starts out blank
    answer_text = box.text(0.5, -0.32, "", fontsize=11, ha="center", va="center", transform=box.transAxes)

    # The Layer 1 weights again, as one picture per neuron, with arrows from w[1] down to them. Only during training
    neuron_pics = []
    if num_steps is not None:
        add_link(everything, weight_pics[1].axes)
        neuron_pics = add_neuron_pics(strip, neuron_ct[1], rows, cols)

    # The rows showing how a[1] is calculated. Only during testing
    neuron_math, math_table = [], None
    if num_steps is None:
        neuron_math, math_table = add_neuron_math(math_area, neuron_ct, rows, cols, math_height)

    # Keys that explain the colors
    activation_key = add_color_key(fig, 0.35, activation_colors, "Activation: How Strongly a Neuron Is On", "0 (Off)", "0.5", "1 (Fully On)")
    add_color_key(fig, 0.60, weight_colors, "Weight: How One Neuron Affects the Next", "Negative\n(Turns It Down)", "0\n(No Effect)", "Positive\n(Turns It Up)")

    activation_key.set_visible(False)       # Hidden until real activations are given, so it never shows during training

    # Title. The window starts out in training mode, {update_activations} switches it to testing mode
    title_text = fig.text(0.5, 0.95, "Training: Weights Updating Live", fontsize=18, fontweight="bold", ha="center")

    # Message at the top right of the window about pausing, stays blank unless {wait} is used
    pause_text = fig.text(0.885, 0.91, "", fontsize=11, ha="center")

    # Note under the input image, stays blank until {update_last_image} is used
    image_bottom = middle - image_width * window_width / main_height / 2
    note_text = fig.text(0.02 + image_width / 2, image_bottom - 0.02, "", fontsize=8.5, ha="center", va="top", color="dimgray")

    # Cost plot, on the far right. {box} is still the guess box, which is hidden during training
    cost_plot = None
    if num_steps is not None:
        box.set_visible(False)
        cost_plot = add_cost_plot(window, total_width, num_steps)
        add_parameter_math(window, total_width, neuron_ct)

    # Everything the update functions will need later
    vis = {
        "fig": window,
        "main": fig,
        "neuron_pics": neuron_pics,
        "neuron_math": neuron_math,
        "math_table": math_table,
        "w1": None,             # Filled in by update_weights
        "b1": None,
        "w1_limit": 1,
        "neuron_ct": neuron_ct,
        "image_shape": (rows, cols),
        "image_pic": image_pic,
        "activation_pics": activation_pics,
        "weight_pics": weight_pics,
        "guess_text": guess_text,
        "result_text": result_text,
        "answer_text": answer_text,
        "title_text": title_text,
        "cost_plot": cost_plot,
        "target_pic": target_pic,
        "image_cost_text": image_cost_text,
        "note_text": note_text,
        "activation_key": activation_key,
        "pause_text": pause_text,
        "paused": False
    }

    # Runs every time a key is pressed while this window is selected
    def on_key(event):
        if event.key == " ":                        # " " is the space bar
            vis["paused"] = not vis["paused"]       # Flips True to False, or False to True
        elif event.key == "down":
            scroll_table(vis, math_row_height)      # Moves by one row
        elif event.key == "up":
            scroll_table(vis, -math_row_height)

    # Runs every time the mouse wheel or trackpad scrolls over this window
    def on_scroll(event):
        scroll_table(vis, -0.3 * event.step)        # {step} is negative when scrolling down

    window.canvas.mpl_connect("key_press_event", on_key)
    window.canvas.mpl_connect("scroll_event", on_scroll)
    return vis


# ------------------------------------
# UPDATE THE WEIGHTS (blue)
# ------------------------------------
# {b} is optional, give it during testing so the a[1] math can show each bias
def update_weights(vis, w, b=None):
    vis["w1"] = w[1]
    if b is not None:
        vis["b1"] = b[1]

    # Stop with a clear message if these weights were made for a different network than {neuron_ct} describes
    sizes = [w[1].shape[1]] + [w[i].shape[0] for i in range(1, len(w))]     # Layer sizes, worked out from the weights
    expected = [int(n) for n in vis["neuron_ct"]]
    if sizes != expected:
        raise ValueError(f"These weights are for layers {sizes}, but neuron_ct is {expected}. Retrain, or change neuron_ct to match.")

    for i in range(1, len(w)):
        # Transposed (.T) so each row lines up with a neuron on the left, and each column is a neuron on the right
        vis["weight_pics"][i].set_data(w[i].T)

        # Color scale: 99% of the weights fit inside it, so a few extreme weights don't wash out the rest.
        # It is recalculated every update, so the label below the box shows the current range
        limit = np.percentile(np.abs(w[i]), 99)
        vis["weight_pics"][i].set_clim(-limit, limit)
        vis["weight_pics"][i].axes.set_xlabel(f"Color Range:\n-{limit:.2f} to {limit:.2f}", fontsize=8.5)

        # Layer 1's weights are also shown as pictures. Row j of w[1] is all the weights going into neuron j
        if i == 1:
            vis["w1_limit"] = limit
            for j in range(len(vis["neuron_pics"])):
                vis["neuron_pics"][j].set_data(w[1][j].reshape(vis["image_shape"]))
                vis["neuron_pics"][j].set_clim(-limit, limit)
    refresh(vis)


# ------------------------------------
# UPDATE THE STEP COUNT, CURRENT COST, AND COST PLOT, only works if {num_steps} was given to create_visualizer
# ------------------------------------
def update_cost(vis, step, cost_history, smooth_cost_history):
    plot = vis["cost_plot"]
    plot["curve"].set_data(range(len(cost_history)), cost_history)
    plot["smooth_curve"].set_data(range(len(smooth_cost_history)), smooth_cost_history)
    plot["step_text"].set_text(f"Step: {step:,} of {plot['num_steps']:,}")
    plot["cost_text"].set_text(f"Current Cost (Batch Average): {cost_history[-1]:.4f}\nSmoothed Cost: {smooth_cost_history[-1]:.4f}")
    refresh(vis)


# ------------------------------------
# UPDATE THE ACTIVATIONS (yellow), THE IMAGE, AND THE GUESS
# ------------------------------------
# {answer} is the correct number. It is optional, without it the Correct!/Wrong! label stays blank
def update_activations(vis, a, answer=None):
    vis["title_text"].set_text("Testing: Trained Weights Guessing Digits")
    show_image(vis, a, answer)
    show_neuron_math(vis, a)
    refresh(vis)


# Draws one image, its activations, and the guess. Used by both {update_activations} and {update_last_image}
def show_image(vis, a, answer):
    for i in range(len(a)):
        vis["activation_pics"][i].set_data(a[i])
        vis["activation_pics"][i].axes.set_xlabel("Color Range:\n0 to 1", fontsize=8.5)     # Never changes, sigmoid and the scaled pixels always give 0 to 1
    vis["activation_key"].set_visible(True)

    # a[0] is the image's pixels, so the image can be drawn from it
    vis["image_pic"].set_data(a[0].reshape(vis["image_shape"]))
    vis["image_pic"].set_visible(True)

    # The target is 1 for the correct number, and 0 for all the others
    target = np.zeros((len(a[-1]), 1))
    if answer is not None:
        target[answer] = 1
    vis["target_pic"].set_data(target)

    # The guess is whichever final neuron is the most activated
    guess = np.argmax(a[-1])
    vis["guess_text"].set_text(str(guess))

    # Compare the guess to the correct answer
    vis["answer_text"].set_text("" if answer is None else f"Correct Answer: {answer}")
    if answer is None:
        vis["result_text"].set_text("")
    elif guess == answer:
        vis["result_text"].set_text("Correct!")
        vis["result_text"].set_color("green")
    else:
        vis["result_text"].set_text("Wrong!")
        vis["result_text"].set_color("red")


# ------------------------------------
# UPDATE THE LAST IMAGE OF THE BATCH, for training, only works if {num_steps} was given to create_visualizer
# ------------------------------------
# {a}            activations of the last image, for every layer
# {target}       what the final activations should have been
# {error}        squared error of each final neuron
# {cost}         average of {error}
# {batch_size}   number of images in the batch, only used in the note
def update_last_image(vis, a, target, error, cost, batch_size):
    show_image(vis, a, np.argmax(target))

    last = len(a) - 1
    vis["image_cost_text"].set_text(f"Cost of This Image\n= Average of (a[{last}] - y)²\n= {np.sum(error):.4f} / {len(error)}\n= {cost:.4f}")

    vis["cost_plot"]["plot_note"].set_text("Why is the cost in the plot often higher\nthan the cost of the example image?\n"
                                           f"The cost in the plot is the average cost of\nall {batch_size} images in the step's batch.  Some\n"
                                           "are guessed wrong, which gives them a\nlarge individual cost and causes the\naverage for the batch to go up.")
    vis["note_text"].set_text(f"Showing only the last image\nof the {batch_size} images in this\nstep's batch.  The gradients of\n"
                              f"all {batch_size} images are averaged\ntogether to update the\nweights and biases.")
    refresh(vis)


# ------------------------------------
# WAIT BEFORE MOVING ON, use this in place of plt.pause
# ------------------------------------
# Waits {seconds}, then moves on by itself, unless the user pressed space to pause.
# If {stop} is True it pauses right away, and only moves on once the user presses space.
def wait(vis, seconds, stop=False):
    window = vis["fig"].number

    # If the user closed the window there is nothing to wait for
    if not plt.fignum_exists(window):
        return

    if stop:
        vis["paused"] = True
    else:
        vis["pause_text"].set_text("Press Space to Pause")
        plt.pause(seconds)

    # Stay here until space is pressed again, or the window is closed
    if vis["paused"]:
        vis["pause_text"].set_text("PAUSED, Press Space to Continue")
        while vis["paused"] and plt.fignum_exists(window):
            plt.pause(0.05)


# ------------------------------------
# BROWSE FINISHED RESULTS with the left and right arrow keys, call this once after the main loop
# ------------------------------------
# {all_a}     list with one entry per image, each entry is that image's full {a} (every layer's activations)
# {answers}   list with the correct number for each image
# {start}     where in the data the first image came from, only used to show the image number
# The script stays on this function until the user closes the window
def browse_results(vis, all_a, answers, start=0):
    vis["position"] = 0                     # Which image is on screen, 0 is the first one tested
    total = len(all_a)                      # Number of images tested

    # Count how many guesses were correct
    correct = 0
    for p in range(total):
        if np.argmax(all_a[p][-1]) == answers[p]:
            correct = correct + 1

    # Show the overall score of this parameter set at the top of the window
    vis["main"].text(0.5, 0.895, f"Trained Network's Accuracy Score: {correct / total:.2%}", fontsize=14, ha="center")
    vis["main"].text(0.5, 0.86, f"Guessed {correct} of {total} Test Images Correctly Using Its Trained Weights and Biases", fontsize=9, ha="center", color="dimgray")

    def show_current():
        p = vis["position"]
        vis["pause_text"].set_text(f"Image {p + 1} of {total}   (n = {start + p})\nUse Left / Right Arrow Keys")
        update_activations(vis, all_a[p], answers[p])

    # Runs every time a key is pressed while this window is selected
    def on_arrow(event):
        p = vis["position"]
        # % wraps around, so going right from the last image leads back to the first
        if event.key == "right":
            p = (p + 1) % total
        elif event.key == "left":
            p = (p - 1) % total
        else:
            return                          # Some other key, do nothing
        vis["position"] = p
        show_current()

    vis["fig"].canvas.mpl_connect("key_press_event", on_arrow)
    show_current()
    plt.show()
