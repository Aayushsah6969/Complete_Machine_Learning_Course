# **Project theory: Plant Water Requirement Prediction using an ANN**

I checked your notebook. You're building a small Artificial Neural Network (ANN) that predicts whether a plant needs watering based on three environmental conditions.

The project is a practical example of binary classification using a Multi-Layer Perceptron (MLP). It connects the ANN concepts you've been learning with an actual prediction task.

## **1. What is the project about?**

Imagine an automated plant-watering system.

A plant's water requirement depends on factors such as soil moisture, temperature, and sunlight. Instead of manually deciding when to water the plant, we train a neural network to make that decision.

Your model receives three inputs:

| Input feature  | Meaning                                  |
| -------------- | ---------------------------------------- |
| Soil moisture  | How much moisture is present in the soil |
| Temperature    | Environmental temperature                |
| Sunlight hours | Duration of sunlight exposure            |

The model produces one output:

- `1` — The plant needs water.
- `0` — The plant does not need water.

This is called binary classification because the model predicts one of two possible classes.

**Important:** Your notebook uses a small, manually created dataset with 15 records. It is a learning experiment, not a validated real-world plant-watering system.

## **2. Understanding the dataset**

Your notebook creates this dataset:

| Soil moisture | Temperature | Sunlight | Needs water |
| ------------- | ----------- | -------- | ----------- |
| 0.10          | 15          | 5        | 1           |
| 0.15          | 16          | 6        | 1           |
| 0.20          | 17          | 7        | 1           |
| 0.25          | 18          | 8        | 1           |
| 0.30          | 19          | 9        | 1           |
| 0.35          | 20          | 10       | 0           |
| ...           | ...         | ...      | ...         |
| 0.80          | 29          | 19       | 0           |

The dataset contains 15 observations.

Notice that soil moisture, temperature, and sunlight all increase together. The target changes from `1` to `0` after the fifth observation.

This is a very simple dataset, which makes it useful for learning how neural networks work.

However, it also means the model has very limited information to learn from.

## **3. What is an ANN?**

An Artificial Neural Network is a machine learning model inspired loosely by the way biological neurons communicate.

It consists of interconnected artificial neurons arranged in layers.

Each neuron performs two operations:

1. Calculates a weighted sum of its inputs.
2. Applies an activation function to that sum.

The mathematical representation is:

\\[ z = \sum\_{i=1}^{n} w_i x_i + b \\]

\\[ a = f(z) \\]

Where:

- \\(x_i\\) = input values
- \\(w_i\\) = weights learned by the model
- \\(b\\) = bias
- \\(f\\) = activation function
- \\(a\\) = output of the neuron

The weights determine how important each input is to the prediction.

The bias allows the neuron to adjust its output independently of the input values.

## **4. Understanding your model architecture**

Your notebook defines an ANN with three input features, two hidden layers, and one output neuron.

YOUR NEURAL NETWORK

Conceptual illustration of the architecture defined in the notebook.

Your architecture is:

```
Input layer:   3 features
Hidden layer:  8 neurons, ReLU
Hidden layer:  4 neurons, ReLU
Output layer:  1 neuron, Sigmoid
```

Each layer transforms the information received from the previous layer.

The hidden layers allow the network to learn relationships between inputs that a single artificial neuron might not capture.

### **Why use ReLU in the hidden layers?**

ReLU stands for Rectified Linear Unit.

\\[ \operatorname{ReLU}(z)=\max(0,z) \\]

It returns zero for negative inputs and returns the input itself for positive inputs.

For example:

- ReLU(-3) = 0
- ReLU(5) = 5

ReLU introduces non-linearity into the network. Without a suitable nonlinear activation function, stacking multiple dense layers would effectively behave like a single linear transformation.

### **Why use Sigmoid in the output layer?**

Your task is binary classification.

The sigmoid function converts the final output into a value between 0 and 1:

\\[ \sigma(z)=\frac{1}{1+e^{-z}} \\]

For example, if the network outputs 0.85, we can interpret this as an estimated probability of 85% for the positive class.

Using a threshold of 0.5:

- Output ≥ 0.5 → Predict `1`
- Output < 0.5 → Predict `0`

This is why sigmoid is commonly used for binary classification.

## **5. Data preprocessing**

Before training, your notebook performs two important operations.

### **Feature scaling**

Your input features have different numerical ranges.

For example:

- Soil moisture: 0.10 to 0.80
- Temperature: 15 to 29
- Sunlight: 5 to 19

Feature scaling transforms these values into a common range.

Your code uses Min-Max normalization:

\\[ x\_{\text{scaled}}= \frac{x-x\_{\min}}{x\_{\max}-x\_{\min}} \\]

The resulting values lie approximately between 0 and 1.

This helps prevent features with larger numerical values from dominating the learning process simply because of their scale.

### **Train-test split**

Your notebook uses:

```
train_test_split(    x_scaled,    y,    test_size=0.25,    random_state=42,    stratify=y)
```

This divides the dataset into:

- Training set: 75% of the data
- Test set: 25% of the data

The training set is used to learn the model's weights.

The test set is used to evaluate how well the model performs on data it has not trained on.

`stratify=y` attempts to preserve the proportion of positive and negative examples in both sets.

`random_state=42` makes the split reproducible.

## **6. How does the model learn?**

This is the most important theoretical part of your project.

Training involves four major steps.

**1. Forward propagation**

Inputs pass through the network to produce predictions.

**2. Loss calculation**

Compare predictions with the actual labels.

**3. Backpropagation**

Calculate how each weight contributed to the error.

**4. Weight update**

Use the gradients to adjust the weights and reduce the loss.

This cycle repeats throughout training.

### **Step 1: Forward propagation**

The model receives the three input features and calculates a prediction.

Each neuron performs a weighted sum followed by its activation function.

The output layer produces a probability for whether the plant needs water.

### **Step 2: Loss function**

Your model uses Binary Cross-Entropy (BCE).

It measures how different the predicted probability is from the actual label.

\\[ L=-\left[y\log(p)+(1-y)\log(1-p)\right] \\]

Where:

- \\(y\\) = actual label (0 or 1)
- \\(p\\) = predicted probability

If the actual label is 1 and the model predicts 0.95, the loss is small.

If the actual label is 1 and the model predicts 0.05, the loss is large.

The objective of training is to minimize this loss.

### **Step 3: Backpropagation**

Backpropagation calculates the gradients of the loss with respect to the model's weights.

In simple terms, it determines how much each weight contributed to the prediction error.

These gradients are calculated using the chain rule of calculus.

### **Step 4: Weight updates**

Your model uses Stochastic Gradient Descent (SGD).

The basic update rule is:

\\[ w\_{\text{new}}=w\_{\text{old}}-\eta\frac{\partial L}{\partial w} \\]

Here, \\(\eta\\) is the learning rate.

The learning rate controls how much the weights change during each update.

SGD uses the gradients from the training batches to update the weights.

The process repeats until the model has completed the specified number of epochs.

## **7. Understanding your training configuration**

Your notebook uses the following settings:

| Parameter     | Value                |
| ------------- | -------------------- |
| Optimizer     | SGD                  |
| Loss function | Binary Cross-Entropy |
| Metric        | Accuracy             |
| Epochs        | 100                  |
| Batch size    | 4                    |

An epoch means one complete pass through the training dataset.

Your training set contains 11 observations. With a batch size of 4, each epoch requires 3 batches.

The model updates its weights after processing each batch.

This means your model performs approximately 300 weight-update steps over 100 epochs.

## **8. Understanding the training results**

Your notebook's saved training history shows the following results:

| Metric              | Final value |
| ------------------- | ----------- |
| Training accuracy   | 63.64%      |
| Training loss       | 0.6643      |
| Validation accuracy | 75%         |
| Validation loss     | 0.6314      |

The training loss decreases over time, which means the model is learning something from the data.

However, the training accuracy remains at approximately 63.64%.

This is an important observation.

Your model is improving its predicted probabilities, but it is not consistently crossing the 0.5 classification threshold to make more correct predictions.

Also, the validation accuracy of 75% is based on only four test observations. One additional correct prediction would change it by 25 percentage points.

Therefore, these results are not sufficient to conclude that the model generalizes well.

## **9. What are the limitations of this project?**

There are three important limitations to understand.

**First, the dataset is very small.** Fifteen observations are insufficient to train a reliable real-world prediction model.

**Second, the features are perfectly correlated.** Soil moisture, temperature, and sunlight all increase together in your dataset. This makes it difficult to determine which feature actually influences the prediction.

**Third, the labels follow a simple pattern.** The model is learning from manually defined labels rather than real plant-watering observations.

For a real application, you would need a larger dataset collected from actual plants, with measurements of soil moisture, temperature, sunlight, and the true watering requirements.
