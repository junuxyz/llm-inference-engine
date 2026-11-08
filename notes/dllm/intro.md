several advantages: generation can trade off speed and quality by using fewer or more steps, mistakes can be corrected along the way, and every step attends to bidirectional context.



https://kuleshov-group.github.io/blog/blog/2026/how-to-build-a-diffusion-language-model/


The central concept underlying diffusion models is **denoising**. Instead of painting an image in one shot, a diffusion model produces images step by step, starting from pure random noise and removing a little of it at every step until a coherent image emerges. Generating an image through many small steps turns out to be far simpler than producing it all at once, and this is what makes diffusion models so effective.


forward process -> reverse process

mixing in a growing amount of random **Gaussian noise** at each step, until the image dissolves into pure static.

The reverse process is where the actual learning happens. We train a model to transform noise into images by following the steps produced by the forward process in reverse.

## Simple Masked Diffusion Models

The easiest way to understand masked diffusion is as an **unmasking transformer**. We train the model by taking clean sequences, masking a random fraction of their tokens, and asking a bidirectional transformer to fill in the blanks. If you know BERT, this is essentially BERT with a randomized masking rate — but unlike BERT, the resulting model is generative. You can think of masked diffusion as a _generative BERT_.
