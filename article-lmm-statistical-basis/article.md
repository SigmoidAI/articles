# Statistical basis of LLM

## Abstract

Large language models (LLMs) are widely used tools that can appear to reason and understand language, yet their behavior is ultimately grounded in mathematics rather than cognition. This paper examines the statistical basis of LLMs, starting with an overview of their core architectural components — including the embedding layer, feed-forward network, attention mechanism, and, in some cases, recurrent layers — before focusing on the statistical principles that drive how these models learn and generate text. Particular attention is given to cross-entropy loss, the primary metric used to measure and improve a model's next-token predictions during training, and to perplexity, a related metric that expresses prediction uncertainty in a more interpretable form. The paper concludes that despite their fluent, human-like output, LLMs function as statistical systems: their architecture computes probability distributions over possible next tokens, and their training process is fundamentally a large-scale optimization problem rooted in probability theory.

## Introduction

Large language models (LLMs) are a category of deep learning models trained on immense amounts of data, making them capable of understanding and generating natural language [1]. LLMs are popular tools and it feels like they have their own reasoning. However, they work purely on mathematics - more specifically, statistics and probability.

## LLM components

LLM consists of multiple components in order to recognise the prompt given and predict the best response possible [2].


### The Embedding Layer

The first layer is the embedding layer. Its main purpose is to transform words, known as tokens, into numerical representations that enable the model to process language mathematically. This helps the model identify semantic and syntactic relationships between words inside a dense vector space it uses.

### Feed Forward Network

Next level is the feedforward network (FFN) layer.

The Feed-Forward Network (FFN) processes each token independently after the self-attention layer [3]. While self-attention allows tokens to exchange information, the FFN refines and enriches each token’s representation using the same network for every token.

It consists of two linear layers with a non-linear activation function (usually GELU) in between, as shown in the picture below.

![FFN structure](image.png)

- Expansion: increases the token’s dimensionality, typically to about 4× the embedding size, giving the model more space to learn complex patterns.
- GELU activation: introduces non-linearity and helps the model filter and transform the learned features.
- Projection: reduces the representation back to the original embedding dimension so it can be combined with the input through a residual connection.

In short, self-attention mixes information between tokens, while the FFN processes and enriches each token’s representation individually.

### The recurrent layer

A Recurrent Neural Network (RNN) is a type of deep neural network designed to process sequential or time-series data [4]. It uses information from previous inputs to make predictions or decisions based on the current sequence.

Not all LLMs use recurrent layers, but those that do benefit from their ability to process sequential data. Recurrent architectures such as Long Short-Term Memory (LSTM) and Gated Recurrent Units (GRUs) have a kind of memory that allows them to remember information from previous elements in a sequence. This helps the model maintain continuity and context as it processes the data.

### The attention mechanism

The attention mechanism allows the model to focus on the parts of the input that are most relevant to the current task [2]. It assigns different weights to each part of the input based on their importance, allowing the model to focus on relevant information while giving less attention to less important parts. This helps the model understand context and relationships between words, even when they are far apart in a sequence.

### Transformers

Transformers are a type of neural network designed to work with sequences, especially text [5]. Unlike RNNs, they can process many tokens at the same time instead of processing them one by one.

A Transformer mainly consists of:

- Embeddings – convert tokens into numerical vectors.
Positional information – tells the model where each token is in the sequence.
- Self-attention – allows each token to look at other tokens and understand how they are related.
- Feed-forward network – processes each token individually and makes its representation richer.
Residual connections and LayerNorm – help the model learn and keep information stable.
- Output layer – uses the processed information to predict the next token.

In simple terms, self-attention helps the model understand the context of each token, while the feed-forward network improves its representation. These steps are repeated through multiple layers to build a better understanding of the text.

## Statistics

Statistics and probability play an important role in how LLMs learn to generate text. During training, the model's main goal is to predict the next token based on the tokens that came before it. The model produces a probability for each possible token, and the correct next token is used to measure how accurate the prediction was.

### Cross-Entropy Loss

Cross-entropy loss is used to measure how well the model predicts the correct token [6]. After the model produces probabilities for all possible tokens, the probability assigned to the correct token is used to calculate the loss:

$$
Loss = -\log(P)
$$

where \(P\) is the probability assigned to the correct token. A high probability for the correct token results in a low loss, while a low probability results in a high loss. This encourages the model to assign higher probabilities to correct predictions during training.

For example, if the model assigns a 99% probability to the correct token, the loss is very small. If it assigns only 0.1%, the loss becomes much larger. This allows the model to measure how wrong its predictions are and update its parameters during training.

### Perplexity

Perplexity is another metric used to evaluate language models [6]. It is calculated from the cross-entropy loss:

$$
PPL = e^{Loss}
$$

It can be understood as a measure of how uncertain the model is when predicting the next token. A lower perplexity generally means that the model is more confident and accurate in its predictions, while a higher perplexity means that the model is more uncertain.

For example, a perplexity of 50 can be roughly understood as the model being as uncertain as if it had to choose between 50 equally likely options. Therefore, as the model learns and its loss decreases, its perplexity also decreases.

However, perplexity does not fully describe a model's overall quality. A model can achieve a low perplexity by predicting common tokens well while still having difficulties with rare or more complex information.

Together, cross-entropy loss measures how wrong the model's predictions are, while perplexity provides a more intuitive way to describe the model's uncertainty.

## Conclusion

This paper examined how large language models generate coherent text, covering both their architecture — embedding layers, feed-forward networks, attention mechanisms, and, where used, recurrent layers, combined through transformers — and the statistical objective that drives them: predicting the next token as accurately as possible. Cross-entropy loss formalizes this objective, while perplexity offers a more interpretable way to describe the resulting uncertainty.

These findings support the paper's central claim: despite their apparent fluency, LLMs are fundamentally statistical systems, computing probability distributions over possible next tokens rather than reasoning the way humans do. This distinction matters in practice, since a model's output reflects statistical likelihood rather than verified truth.

## References

1. https://www.ibm.com/think/topics/large-language-models
2. https://www.servicenow.com/ai/what-is-llm.html#what-are-key-llm-components
3. https://sampathkumaran.medium.com/llms-simplified-feed-forward-network-ffn-24ec761e664a
4. https://www.ibm.com/think/topics/recurrent-neural-networks
5. https://medium.com/@naveen.mansur/mathbehindllm-1ceb372edc1c
6. https://medium.com/@wasowski.jarek/anatomy-of-a-100-million-invoice-pre-training-41b51859b020