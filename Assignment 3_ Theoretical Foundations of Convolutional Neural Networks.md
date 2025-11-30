# Assignment 3: Theoretical Foundations of Convolutional Neural Networks

## 1. Introduction

This document provides a detailed theoretical explanation of the core mechanisms that enable a Convolutional Neural Network (CNN) to learn and perform classification, specifically focusing on the concepts requested in the assignment: the forward pass, backpropagation, and gradient descent. The discussion is contextualized by the provided CNN model structure, which is designed for image classification, such as leaf disease detection.

## 2. The Forward Pass

The **forward pass** is the process of feeding the input data (in this case, an image) through the neural network, layer by layer, to produce an output prediction. It is a sequence of matrix multiplications and non-linear transformations.

### 2.1. Convolution

The **convolutional layer** is the fundamental building block of a CNN, responsible for extracting features from the input image.

**What is happening in Convolution:**
A convolution operation involves sliding a small matrix, called a **filter** (or kernel), over the input image. The filter contains a set of learnable weights. At each position, the filter performs an element-wise multiplication with the corresponding patch of the input image and sums the results, adding a bias term. This sum forms a single pixel in the output, known as a **feature map** (or activation map).

The key parameters are:
*   **Filter Size:** The dimensions of the kernel (e.g., 8x8 in the modified code).
*   **Depth:** The number of filters, which determines the depth of the output feature map (e.g., 2 filters in the modified code). Each filter learns to detect a different feature, such as edges, textures, or specific color patterns.
*   **Stride:** The number of pixels the filter shifts at each step. A stride of 1 means the filter moves one pixel at a time.
*   **Padding:** Adding zero-value pixels around the input image to control the spatial size of the output. The modified code uses 'valid' padding, meaning no padding is added.

For an 8x8 input image and an 8x8 filter with a stride of 1 and 'valid' padding, the output feature map size is calculated as:
$$
\text{Output Size} = \left(\frac{I - F}{S}\right) + 1
$$
Where $I$ is the input size (8), $F$ is the filter size (8), and $S$ is the stride (1). This results in an output size of $(8 - 8)/1 + 1 = 1$. Thus, the output of the single convolutional layer is a **1x1x2** tensor, where 2 is the number of filters.

### 2.2. Activation Function

After the convolution operation, an **activation function** is applied element-wise to the feature map.

**What is happening in the Activation Function:**
The primary role of the activation function is to introduce **non-linearity** into the network. Without non-linearity, the entire network would simply be a series of linear transformations, regardless of the number of layers, limiting its ability to learn complex patterns.

The Rectified Linear Unit (**ReLU**) is the most common choice, as used in the code (`activation='relu'`). It is defined as:
$$
f(x) = \max(0, x)
$$
ReLU converts all negative values in the feature map to zero and keeps all positive values unchanged. This process helps the model train faster and focuses the network on the most relevant positive features extracted by the filters.

### 2.3. Max Pooling

**Max pooling** is a down-sampling operation typically performed after the activation function.

**What is happening in Max Pooling:**
Max pooling reduces the spatial dimensions (width and height) of the feature map, which serves two main purposes:
1.  **Dimensionality Reduction:** It reduces the number of parameters and computations in the network, which helps to control overfitting.
2.  **Feature Invariance:** It makes the detected features more robust to small translations or distortions in the input image.

The operation involves sliding a window (e.g., 2x2) over the feature map and selecting the maximum value within that window to represent the entire region. In the modified code, the single 8x8 Conv2D layer produces a 1x1 output, which is the smallest possible spatial dimension. Therefore, a Max Pooling layer is redundant and was removed, as the feature map is already maximally condensed.

### 2.4. Loss Calculation

After the features are processed through the layers, they are flattened into a 1D vector and passed through **Dense** (fully connected) layers for final classification. The final layer uses the **Softmax** activation function, which converts the raw output scores into a probability distribution over the classes.

**How is Loss being calculated?**
The **loss function** (or cost function) quantifies the difference between the network's predicted probability distribution and the true label (ground truth). The goal of training is to minimize this loss.

The code uses **Sparse Categorical Cross-Entropy** (`loss='sparse_categorical_crossentropy'`). This loss function is appropriate when the true labels are integers (sparse) and the model outputs a probability distribution (categorical).

The cross-entropy loss for a single prediction is calculated as:
$$
L = - \sum_{i=1}^{C} y_i \log(\hat{y}_i)
$$
Where $C$ is the number of classes, $y_i$ is 1 if the true class is $i$ and 0 otherwise (since the label is sparse, this simplifies to just the probability of the true class), and $\hat{y}_i$ is the predicted probability for class $i$. In essence, the loss is the negative logarithm of the predicted probability for the correct class. A high predicted probability for the correct class results in a low loss, and vice versa.

## 3. The Backward Pass: Learning and Optimization

The backward pass is the mechanism by which the network adjusts its internal parameters (weights and biases) to reduce the calculated loss. This process is driven by **backpropagation** and **gradient descent**.

### 3.1. Backpropagation

**Backpropagation** (short for "backward propagation of errors") is the algorithm used to efficiently calculate the gradient of the loss function with respect to every weight and bias in the network.

**What is happening in Backpropagation:**
1.  **Error Calculation:** The process starts at the output layer, where the loss is calculated.
2.  **Error Propagation:** The error (loss) is then propagated backward through the network, layer by layer, from the output to the input.
3.  **Gradient Computation:** At each layer, the **chain rule** of calculus is applied to determine the contribution of each weight and bias to the total loss. This contribution is the **gradient** ($\frac{\partial L}{\partial w}$), which indicates the direction and magnitude of change required for a parameter to reduce the loss.

For example, the gradient for a weight $w$ in a layer is calculated by multiplying the local gradient of that layer by the gradient of the subsequent layers (the error signal coming from the back). This ensures that the error signal is correctly distributed to all preceding layers.

### 3.2. Gradient Descent

**Gradient descent** is the optimization algorithm that uses the gradients calculated by backpropagation to update the network's parameters.

**How does the Gradient Descent work?**
The gradient is a vector that points in the direction of the **steepest ascent** of the loss function. To minimize the loss, gradient descent takes a step in the opposite direction (the steepest descent).

The update rule for a parameter (weight $w$ or bias $b$) is:
$$
\text{New Parameter} = \text{Old Parameter} - \alpha \times \frac{\partial L}{\partial \text{Parameter}}
$$
Where:
*   $\frac{\partial L}{\partial \text{Parameter}}$ is the gradient calculated by backpropagation.
*   $\alpha$ is the **learning rate**, a hyperparameter that controls the size of the step taken. A small learning rate leads to slow but precise convergence, while a large learning rate can cause the optimization to overshoot the minimum.

The code uses the **Adam optimizer** (`optimizer='adam'`), which is an advanced variant of stochastic gradient descent (SGD). Adam adapts the learning rate for each parameter individually, based on the past gradients, making the optimization process more efficient and robust.

### 3.3. How are Weights and Biases updated?

**Weights** are the parameters that determine the strength of the connection between neurons, while **biases** are constants added to the weighted sum of inputs, allowing the activation function to shift. Both are crucial for the model's ability to learn complex functions.

**The Update Process:**
1.  **Batch Processing:** The training data is processed in batches (e.g., `batch_size=32`).
2.  **Forward Pass:** A batch of data is passed forward, and the loss is calculated.
3.  **Backward Pass:** Backpropagation calculates the average gradient for every weight and bias across all samples in the batch.
4.  **Optimization:** The Adam optimizer uses these gradients to compute the final update vector.
5.  **Parameter Update:** The weights and biases are updated according to the gradient descent rule.

This entire process (forward pass, loss calculation, backpropagation, and parameter update) is repeated for a specified number of **epochs** (`epochs=1` in the modified code). Over many epochs, the weights and biases gradually converge to values that minimize the loss function, thereby improving the model's accuracy.

## 4. Conclusion

The CNN operates through a continuous cycle of prediction and correction. The **forward pass** extracts features and generates a prediction, which is evaluated by the **loss function**. The error is then efficiently distributed backward through the network via **backpropagation**, which calculates the necessary adjustments (gradients) for every parameter. Finally, the **gradient descent** algorithm, managed by the Adam optimizer, uses these gradients to update the **weights and biases**, ensuring the model progressively learns to classify the leaf diseases with higher accuracy.

***

## References

[1] TensorFlow Documentation. *Keras API reference*. https://www.tensorflow.org/api_docs/python/tf/keras
[2] Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
[3] Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). *Learning representations by back-propagating errors*. Nature, 323(6088), 533–536.
[4] Kingma, D. P., & Ba, J. (2014). *Adam: A Method for Stochastic Optimization*. arXiv preprint arXiv:1412.6980.
