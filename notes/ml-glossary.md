---
title: ML glossary
tags:
  - ml
  - glossary
  - zero-to-hero
---
# ML glossary

ML/MLSys terms explained crystal clear.

### Core flow of training

```
Forward pass:       inputs + weights → activations → predictions → loss
Backward pass:       loss → gradients throughout the computation
Gradient descent:   use the weight gradients to update the weights
```

### Loss and loss function

A **loss** is a number arranged so that lower values mean better predictions. A **loss function** calculates that number from the prediction and the target. Training adjusts the parameters to reduce the loss.

For a numerical prediction, squared error is $L=(\hat y-y)^2$. For next-character prediction, makemore uses the negative log probability assigned to the correct character. Loss also captures confidence: two predictions can select the same character but have different losses because they assign it different probabilities.

See [[#Negative log likelihood]] and [[#Cross-entropy]].

### Forward pass

The forward pass means **evaluating the mathematical expression with the current inputs and weights**.

For a single neuron, that might be:

$$
z=wx+b,\qquad h=\tanh(z)
$$

You multiply the input $x$ by the weight $w$, add the bias $b$, and apply tanh. Each operation produces an actual number.

In makemore, the forward pass takes character inputs through embeddings and hidden layers to produce scores for the next character. During training, it continues through the loss calculation.

Its question is: **“With these inputs and these weights, what does the network predict, and how good is that prediction?”**

Generating text also uses forward passes. It does not require calculating gradients.

### Grad (Gradient)

A node’s `.grad` stores **the derivative of the final scalar output with respect to that node**. During training, that final output is usually the loss:

$$
w.\mathrm{grad}=\frac{\partial L}{\partial w}
$$

This can be read as:

> **“If I increase this weight a tiny amount, how much does the loss change?”**

Suppose `w.grad = 3`. This means increasing $w$ by $0.001$ would increase the loss by approximately $0.003$.

- A positive gradient means increasing the weight locally increases loss.
- A negative gradient means increasing the weight locally decreases loss.
- A zero gradient means it doesn't impact the loss in any way. So increasing or decreasing doesn't change the loss.

The gradient is a **local sensitivity**, evaluated at the current values. It is not the weight itself or the amount by which you must change the weight.

Strictly, one weight has a partial derivative; the collection of these derivatives is the gradient. A weight tensor’s `.grad` has the same shape as the tensor. [Micrograd, 03:43](https://www.youtube.com/watch?v=VMj-3S1tku0&t=223s), [makemore 1, 1:40:07](https://www.youtube.com/watch?v=PaCmpygFfXo&t=6007s).

### Gradient descent

Gradient descent means **repeatedly adjusting the weights in the direction opposite to the loss gradient**:

$$
w_{\text{new}}=w_{\text{old}}-\eta\frac{\partial L}{\partial w}
$$

Here, $\eta$ is the learning rate, which controls the step size.

If `w = 2`, `w.grad = 3`, and the learning rate is `0.1`:

```
new weight = 2 − 0.1 × 3 = 1.7
```

We decrease this weight because its positive gradient says increasing it would increase the loss.

Then we run another forward pass, calculate fresh gradients, and update again. The gradients change as the weights change.

Karpathy emphasizes that too large a step can overshoot and make training unstable. In makemore, he usually calculates gradients on random minibatches. This is stochastic gradient descent. [Micrograd, 2:01:49](https://www.youtube.com/watch?v=VMj-3S1tku0&t=7309s), [makemore 2, 43:48](https://www.youtube.com/watch?v=TCH_1BHY58I&t=2628s).

### Chain rule

The chain rule tells you **how to combine sensitivities through a sequence of operations**.

Suppose $x$ affects $u$, and $u$ affects $L$:

$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial u} \frac{\partial u}{\partial x}
$$

If a tiny increase in $x$ makes $u$ increase twice as much, and increasing $u$ makes $L$ increase three times as much, then $L$ changes six times as much as $x$.

Karpathy’s recipe at each operation is:

**The gradient arriving from the output × the operation’s local derivative.**

For multiplication, $u=ab$:

$$
\frac{\partial L}{\partial a} = \frac{\partial L}{\partial u}\,b
$$

The local derivative with respect to $a$ is the other input, $b$.

When a value affects the result through multiple paths, **add the contributions from those paths**. For $u=a+a$, both uses contribute, so $du/da=2$. This explains why micrograd accumulates gradients with `+=`. [Micrograd, 42:05](https://www.youtube.com/watch?v=VMj-3S1tku0&t=2525s), [gradient accumulation, 1:25:00](https://www.youtube.com/watch?v=VMj-3S1tku0&t=5100s).

### Tanh

Tanh, or hyperbolic tangent, is **a nonlinear activation function that smoothly squashes an input between −1 and +1**.

$$
\tanh(z)=\frac{e^{2z}-1}{e^{2z}+1}
$$

Some values make its shape concrete:

|Input|Tanh output|
|---|---|
|−3|approximately −0.995|
|0|0|
|1|approximately 0.762|
|3|approximately 0.995|

Around zero, changing the input noticeably changes the output. At large positive or negative inputs, the curve becomes almost flat. This is **saturation**.

Its local derivative is especially convenient. If $h=\tanh(z)$:

$$
\frac{dh}{dz}=1-h^2
$$

Therefore, its backward calculation is:

$$
\frac{\partial L}{\partial z} = \frac{\partial L}{\partial h}(1-h^2)
$$

If $h=0.99$, the multiplier is only $0.0199$. Very little gradient passes through.

This is why Karpathy scrutinizes saturated tanh activations in makemore part 3: the output can be large while the gradient reaching earlier weights is tiny. [Micrograd, 54:26](https://www.youtube.com/watch?v=VMj-3S1tku0&t=3266s), [makemore 3, 16:17](https://www.youtube.com/watch?v=P6sfmUTpUmc&t=977s).

### Softmax

Softmax **turns a vector of arbitrary scores into a probability distribution**.

The scores are called **logits**. They can be positive or negative:

$$
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}
$$

Karpathy explains this as exponentiating the logits to get positive “counts,” then normalizing those counts.

For example:

```
logits:          [0, log(3)]
exponentiate:    [1, 3]
divide by total: [0.25, 0.75]
```

The outputs are positive and sum to one. In makemore, they are probabilities for each possible next character.

Unlike tanh, softmax connects the alternatives: **each probability depends on all the scores**, because they share the denominator.

Softmax produces the probabilities. Sampling chooses a character from them. The loss measures how much probability the model gave the correct character. Those are separate operations.

For numerical stability, Karpathy subtracts the largest logit before exponentiating. That leaves the probabilities unchanged. [Makemore 1, 1:27:32](https://www.youtube.com/watch?v=PaCmpygFfXo&t=5252s), [makemore 2, 36:47](https://www.youtube.com/watch?v=TCH_1BHY58I&t=2207s).

### Backward pass

The backward pass means **working backward through the computation graph to calculate gradients using the chain rule**.

Start at the loss:

$$
\frac{\partial L}{\partial L}=1
$$

Then calculate its sensitivity to the preceding values, their preceding values, and eventually the weights.

Each operation uses its local derivative to turn its output’s gradient into its inputs’ gradients. Contributions accumulate wherever a value was used more than once.

In PyTorch:

```
loss.backward()
```

performs this calculation.

**Calling `backward()` computes gradients; the subsequent update changes the weights.**

Makemore part 4 makes this explicit by replacing `loss.backward()` with handwritten calculations. Before a fresh ordinary training step, gradients must also be cleared, because backward calculations accumulate them. [Micrograd, 03:13](https://www.youtube.com/watch?v=VMj-3S1tku0&t=193s), [makemore 4, 08:23](https://www.youtube.com/watch?v=q8SA3rM6ckI&t=503s).

### Activation

An activation is **a neuron’s computed output for a particular input**.

Keep these three things separate:

|Term|Example|Meaning|
|---|---|---|
|Preactivation|$z=wx+b$|The value before the activation function|
|Activation function|$\tanh$|The function applied to that value|
|Activation|$h=\tanh(z)$|The resulting output value|

If $z=1$, the activation function is tanh and the activation is approximately $0.762$.

Weights are learned parameters. Activations are values produced when examples pass through the network. Different examples generally produce different activations.

The nonlinear activation function lets stacked layers express more complicated relationships. Stacking only affine transformations, such as $Wx+b$, would still give one overall affine transformation.

Karpathy also uses “activations” more broadly for intermediate forward-pass values when discussing their statistics. In his tanh MLP, `hpreact` and `h` make the distinction explicit. [Micrograd, 53:23](https://www.youtube.com/watch?v=VMj-3S1tku0&t=3203s), [makemore 3, 23:17](https://www.youtube.com/watch?v=P6sfmUTpUmc&t=1397s).

## Calculus and gradients

### Derivative / partial derivative

A derivative measures the local rate of change of one value with respect to another. If $y=f(x)$, then $dy/dx$ answers: if $x$ increases a tiny amount, how does $y$ change?

For $y=x^2$, the derivative is $2x$. At $x=3$, increasing $x$ by $0.001$ increases $y$ by approximately $0.006$.

A partial derivative applies when a function has several independent inputs. For $L=L(w,b)$, $\partial L/\partial w$ varies $w$ while holding $b$ fixed. Values downstream of $w$ still change through their dependencies. The gradient collects these partial derivatives.

### Computation graph

A computation graph records the values, operations, and dependencies used to evaluate an expression. For $u=ab$ and $L=u+c$, it records that $u$ depends on $a$ and $b$, and $L$ depends on $u$ and $c$.

The forward pass evaluates these operations. Backpropagation visits them in reverse dependency order. Micrograd makes this graph visible; PyTorch records the same kinds of dependencies when gradient tracking is enabled.

### Local derivative

A local derivative describes an operation's output sensitivity to one of its immediate inputs. For $u=ab$, $\partial u/\partial a=b$. For $u=a+b$, $\partial u/\partial a=1$.

This differs from $\partial L/\partial a$, which measures the effect on the final loss. The chain rule combines the local derivative with the gradient arriving from later operations:

$$
\frac{\partial L}{\partial a}=\frac{\partial L}{\partial u}\frac{\partial u}{\partial a}
$$

### Backpropagation

Backpropagation is the algorithm that calculates gradients by applying the chain rule backward through the computation graph. It reuses intermediate results and adds contributions when a value affects the loss along multiple paths.

The backward pass is the execution of this algorithm. `loss.backward()` calculates gradients; a subsequent optimizer update changes the parameters. Makemore part 4 implements tensor backpropagation by hand to expose what that call does.

Sources: [micrograd, chain rule at 42:05](https://www.youtube.com/watch?v=VMj-3S1tku0&t=2525s), [makemore 4, manual backward pass](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part4_backprop.ipynb).

## Parameters and architecture

### Parameter

A parameter is a number the model learns through training. In makemore, parameters include weights, biases, embedding-table entries, and BatchNorm's learned scale and shift.

Parameters influence the forward computation, receive gradients, and change during an update. Inputs and activations are values processed or produced by the model; they are not its learned parameters. A tensor can contain many scalar parameters.

### Weight

A weight is a learned multiplier controlling how an input contributes to a neuron's output. In $z=w_1x_1+w_2x_2+b$, the weights are $w_1$ and $w_2$.

A layer collects these weights into a matrix $W$. The weight value determines the current computation; its gradient tells us how a small change to that value would affect the loss.

### Bias

A bias is a learned additive value. In $z=wx+b$, $b$ shifts the preactivation without multiplying the input.

For example, with $x=0$, the preactivation is still $b$. Each output neuron typically has its own bias. In makemore part 3, Karpathy removes a linear layer's bias when BatchNorm immediately follows it because the batch-centering operation cancels that bias.

### Preactivation

A preactivation is the value entering a nonlinear activation function. For $z=wx+b$ and $h=\tanh(z)$, $z$ is the preactivation and $h$ is the activation.

Karpathy calls this `hpreact` in his MLP. Its scale matters: a very large positive or negative preactivation drives tanh into a flat tail and reduces the gradient passing through it.

### Activation function / nonlinearity

An activation function is a nonlinear function applied to a neuron's preactivation. Tanh is the main example in these lectures; Karpathy also discusses ReLU and sigmoid.

The function is the transformation; the activation is the output value it produces. Nonlinearities let stacked layers represent relationships that cannot be represented by one affine transformation. Without them, a stack of layers of the form $xW+b$ collapses into one affine transformation.

### Embedding

An embedding is a learned vector representing an item such as a character. Makemore stores one vector per character in a table $C$.

If character ID 5 is an input, `C[5]` retrieves its vector. Those numbers start with an initialization and change during training. For a context of several characters, the model retrieves several embedding vectors and combines them before making its prediction.

### Linear layer

A linear layer in Karpathy's code computes:

$$
y=xW+b
$$

It mixes the input features into output values using learned weights and biases. For a batch with shape $(B,D)$ and weights with shape $(D,H)$, the output has shape $(B,H)$.

The name follows neural-network library conventions. With a bias, the transformation is technically affine. A linear layer alone does not include a nonlinear activation function.

### Hidden layer

A hidden layer computes intermediate representations between the model's input and its final output. In makemore's MLP, the hidden layer combines the context's embeddings and applies tanh.

Its neurons do not directly represent the final character probabilities. Their activations supply features to the output layer, which produces the logits.

### MLP / multilayer perceptron

An MLP is a neural network built from fully connected layers with nonlinear activation functions between them. Fully connected means each output neuron in a layer receives all of that layer's input features.

Makemore part 2 uses character embeddings, a hidden tanh layer, and an output linear layer. The output layer produces one logit per possible next character. Softmax turns those logits into probabilities.

Sources: [micrograd, neuron at 53:23](https://www.youtube.com/watch?v=VMj-3S1tku0&t=3203s), [makemore 2, MLP architecture at 07:24](https://www.youtube.com/watch?v=TCH_1BHY58I&t=444s), [makemore 3 notebook](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part3_bn.ipynb).

## Predictions and losses

### Target / label

A target or label is the correct answer supplied by a training example. In makemore, the inputs are preceding characters and the target is the character that actually follows them.

For example, the context `emm` can have target `a`. The model predicts a distribution over characters; the target tells the loss function which character's probability to evaluate. The target is observed training data, not something the model learns as a parameter.

### Logit

A logit is an unrestricted score produced by the network for a possible answer, before softmax converts the scores into probabilities. Logits can be negative or positive and do not need to sum to one.

Makemore produces 27 logits per example: one for each letter and one for the special dot character. A larger logit gives that outcome a larger probability relative to its alternatives. Adding the same constant to all logits leaves the softmax probabilities unchanged.

### Negative log likelihood

In makemore, negative log likelihood measures how little probability the model assigns to the observed correct next character:

$$
L=-\log p_y
$$

Here $p_y$ is the predicted probability of the target character. If $p_y=0.9$, the loss is approximately $0.105$. If $p_y=0.1$, it is approximately $2.303$. These use the natural logarithm.

Karpathy averages this loss over examples. Minimizing it encourages the model to assign high probabilities to the observed targets.

### Cross-entropy

Cross-entropy compares a target distribution with a predicted probability distribution:

$$
H(q,p)=-\sum_i q_i\log p_i
$$

For makemore's single correct character, the target distribution has probability 1 at that character and 0 elsewhere. The expression therefore reduces to $-\log p_y$, the same negative-log-likelihood loss.

In Karpathy's code, `F.cross_entropy(logits, targets)` combines the log-softmax and loss calculation efficiently and with numerical stability. It takes logits directly; do not first pass softmax probabilities into this call.

For a single example, its logit gradient is $\partial L/\partial z_i=p_i-\mathbf{1}[i=y]$. For a batch-mean loss, divide each example's contribution by the batch size.

### Sampling

Sampling means randomly drawing an outcome according to the model's predicted probabilities. If two characters have probabilities $0.25$ and $0.75$, repeated draws tend to choose the second three times as often as the first.

Karpathy uses `torch.multinomial` to sample a next character, adds it to the context, and repeats until the dot character ends the name. Sampling differs from always choosing the most probable character. It generates text after a forward pass and does not itself update parameters.

Sources: [makemore 1, softmax at 1:27:32](https://www.youtube.com/watch?v=PaCmpygFfXo&t=5252s), [makemore 2, cross-entropy at 33:01](https://www.youtube.com/watch?v=TCH_1BHY58I&t=1981s), [makemore 2, sampling at 1:14:00](https://www.youtube.com/watch?v=TCH_1BHY58I&t=4440s).

## Tensors and data

### Tensor

A tensor is an array of numbers with some number of dimensions. A scalar is zero-dimensional, a vector is one-dimensional, and a matrix is two-dimensional.

Micrograd operates on individual scalars. Makemore packages numbers into tensors so the computer can perform many operations efficiently together. The same differentiation principles still apply; a tensor's gradient contains the partial derivative for each element.

### Shape / dimension / axis

A tensor's shape gives the length of each axis. A tensor with shape $(32,27)$ has two axes: 32 examples and 27 class scores per example.

In PyTorch, `dim=0` means the first axis and `dim=1` means the second. Reducing with `.sum(dim=1)` adds across each example's 27 scores. Keeping track of axes is essential because the same operation on a different axis can run successfully but calculate the wrong result.

The word dimension can mean the number of axes, an axis index, or a vector's number of features. Use the shape and surrounding context to distinguish these meanings.

### Batch / minibatch

A batch is a group of examples processed together. A minibatch is a subset of the training set used for one forward pass, backward pass, and parameter update.

Makemore often uses 32 examples per minibatch. Its gradient is the gradient of that minibatch's loss, which estimates the full training-set loss gradient. Different minibatches give different estimates. Taking many inexpensive updates can be more useful than calculating the full-dataset gradient for every update.

### Context window

The context window is the preceding input sequence available for a prediction. In makemore, `block_size=3` means the model receives three character positions to predict the next character. Dots pad the beginning of a name.

Increasing the window gives the model access to more history. Part 5 increases it to eight characters, then combines that history through a deeper hierarchy.

### Receptive field

A receptive field is the set of input positions that can influence a particular activation or output through the architecture.

In part 5's hierarchy, the first stage combines two neighboring characters, the next combines representations covering four, and the next covers eight. The context window specifies what input is supplied; the receptive field specifies which positions a particular computed value can depend on.

Sources: [makemore 1 notebook](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part1_bigrams.ipynb), [makemore 2, minibatches at 41:54](https://www.youtube.com/watch?v=TCH_1BHY58I&t=2514s), [makemore 5, hierarchy at 18:10](https://www.youtube.com/watch?v=t3YJ5hKiMQ0&t=1090s).

## Training and evaluation

### Learning rate

The learning rate controls the size of a parameter update. In gradient descent, the update is $-\eta\nabla L$.

For a weight gradient of 3, a learning rate of $0.1$ changes the weight by $-0.3$. A rate that is too small can make progress slow; one that is too large can overshoot and destabilize training. Karpathy experiments with learning rates and reduces them later in training to take smaller steps.

### Initialization

Initialization chooses parameter values before training starts. Karpathy usually initializes weights randomly and scales them to control the size of the resulting activations.

In part 3, overly large weights create extreme logits and saturated tanh outputs. Scaling the weights improves the initial prediction confidence and gradient flow. Initialization is the starting point; subsequent gradient-based updates learn the parameters.

### Saturation

Saturation means an activation function is operating in an almost-flat region. For tanh, large positive or negative preactivations produce outputs close to $+1$ or $-1$.

At $h=0.99$, tanh's local derivative $1-h^2$ is only $0.0199$. Input changes barely affect the output, so gradients passing through the function shrink. A large activation value can therefore accompany a tiny local derivative.

### Vanishing gradients

Vanishing gradients become very small as they propagate backward through the network. Repeated multiplication by small local derivatives can make the gradients reaching earlier layers tiny.

Saturated tanh is one cause discussed by Karpathy. The consequence is small parameter updates in the affected layers, which can slow or stall learning. The term describes gradient behavior, not necessarily small activation values.

### Exploding gradients

Exploding gradients grow very large during backpropagation, often through repeated multiplication by large factors. With a fixed learning rate, large gradients can produce huge parameter updates and unstable training.

Distinguish this from a learning rate that is too large: update size depends on both the learning rate and the gradient. Karpathy monitors activation, gradient, and update statistics to understand these problems.

### Batch normalization / BatchNorm

During training, BatchNorm centers and scales intermediate values using statistics calculated across the batch, then applies a learned scale and shift:

$$
\hat x=\frac{x-\mu_{\text{batch}}}{\sqrt{\sigma^2_{\text{batch}}+\epsilon}},\qquad y=\gamma\hat x+\beta
$$

The goal in these lectures is to control activation statistics and make optimization easier. The scale $\gamma$ and shift $\beta$ learn through gradients. Running estimates of the mean and variance update separately and are used at evaluation time.

BatchNorm makes an example's training-time output depend on the other examples in its batch. This is why Karpathy stresses training versus evaluation mode and fixes the axes used for batch statistics in part 5.

### Training split

The training split contains the examples used to calculate gradients and learn the model's parameters. A training loss measures performance on these examples.

Good training performance alone does not show that the model predicts unseen examples well. In makemore, Karpathy splits the original names before constructing their character-level examples, keeping names separate across splits.

### Validation / dev split

The validation or development split contains held-out examples used to compare model settings and guide development. Karpathy uses it to choose settings such as hidden-layer size and context length.

Its examples do not supply ordinary parameter-update gradients. However, repeatedly choosing a model based on validation results still uses information from this split. It is therefore distinct from the final test set.

### Test split

The test split is held out for a final assessment after model choices have been made. Karpathy advises evaluating it sparingly.

If you repeatedly change the model based on test results, the test set starts influencing development and no longer provides the same independent assessment.

### Overfitting

Overfitting means fitting the training data better than the model generalizes to unseen data. In these lectures, a much lower training loss than validation loss is evidence to investigate overfitting.

Karpathy deliberately fits a small collection of examples to check that training works. That can be a useful debugging exercise, but it does not establish good performance on new names.

### Generalization

Generalization is the model's ability to make useful predictions on examples it did not learn its parameters from. Validation and test performance help assess it.

For makemore, the question is whether patterns learned from training names also predict the next characters in held-out names. Producing a new name by sampling is not, by itself, sufficient evidence of good generalization.

### Hyperparameter

A hyperparameter is a model or training setting chosen outside ordinary gradient-based parameter learning. Examples here include embedding size, hidden-layer width, context length, batch size, and learning rate.

Weights are parameters updated during training. The number of hidden neurons is a hyperparameter defining the model being trained. Karpathy compares settings using validation performance.

Sources: [micrograd, learning rate at 2:07:50](https://www.youtube.com/watch?v=VMj-3S1tku0&t=7670s), [makemore 2, data splits at 54:36](https://www.youtube.com/watch?v=TCH_1BHY58I&t=3276s), [makemore 3 notebook](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part3_bn.ipynb), [makemore 5 notebook](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part5_cnn1.ipynb).

## One complete training step

To connect the terms, take one neuron with $x=2$, $w=0.5$, $b=0$, and target $y=0$:

$$
z=wx+b,\qquad h=\tanh(z),\qquad L=(h-y)^2
$$

|Stage|What happens|
|---|---|
|Forward pass|$z=1,\ h\approx0.7616,\ L\approx0.5800$|
|Backward pass|The chain rule gives $w.\mathrm{grad}=2(h-y)(1-h^2)x\approx1.2794$|
|Gradient descent|With learning rate $0.1$, update $w\approx0.3721$ and $b\approx-0.0640$|
|Next forward pass|Recalculate with the updated parameters: $L\approx0.3500$|

Here, **$h$ is an activation, tanh is its activation function, `.grad` is a sensitivity, backpropagation calculates that sensitivity, and gradient descent uses it to improve the prediction.**

### gate

A **gate is a learned, data-dependent multiplier** that controls how much information may pass: $y=g(x)\odot z$, where $z$ is some signal and $g(x)$ is computed from the current input.

For example, a sigmoid gate outputs values in $[0,1]$: $g=0$ means “block this feature” and $g=1$ means “pass it,” and $g=0.3$ means “keep 30%.” 

In the context of GDN (Gated DeltaNet), there are multiple gates:
- $\alpha$ gates: how much old memory should survive
- $\beta$ gates: how strongly new information should modify existing memory
- final SiLU gate: scales each output feature
