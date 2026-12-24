# DL PR 6: Opening the Transformer

Attention, Encoder, Decoder and Inference with pretrained Hugging Face models (Red & White Skill Education, Deep Learning). No model is trained or fine-tuned.

## Models used

| Hugging Face model ID | Architecture | Used for |
|---|---|---|
| `distilbert-base-uncased-finetuned-sst-2-english` | Encoder-only | Sentiment, attention inspection, positions, LayerNorm |
| `distilbert-base-uncased` | Encoder-only | Fill-mask |
| `gpt2` | Decoder-only | Causal mask, text generation, inference |
| `t5-small` | Encoder-decoder | Cross-attention, translation, summarisation |

**Data:** 200 reviews from `stanfordnlp/imdb` (test split, seed 42) and 3 text passages.

## Concepts

**Self-attention.** Every token is turned into a Query, a Key and a Value. The Query of one token is compared with the Keys of all tokens, and the scores are divided by sqrt(d_k) before softmax so that it does not saturate. The new token vector is the weighted average of the Values. It was built in NumPy and checked against layer 0, head 0 of DistilBERT.

**Multi-head attention.** One head can focus on only one kind of relation. DistilBERT splits 768 features into 12 heads of 64, so each head can learn a different pattern. The heads are then joined and mixed, at about the same cost as one big head.

**Positional encoding.** Self-attention on its own ignores word order. Adding a position vector makes the same word different at different places. The original Transformer uses sines and cosines, DistilBERT learns 512 position vectors and T5 uses relative position biases.

**Layer normalization.** LayerNorm normalises the features of each token separately, then applies a learned scale (gamma) and shift (beta). Unlike BatchNorm, it does not depend on the batch size, other sentences or padding.

**Masked attention.** A language model must not see future words. A mask of -infinity above the diagonal is added before softmax, so those weights become zero. GPT-2 works this way, while DistilBERT looks in both directions.

**Cross-attention.** Queries come from the decoder, and Keys and Values come from the encoder output. This lets T5 look at the English sentence while it writes the French one.

**Inference.** A decoder generates one token at a time and feeds it back as input. Greedy, beam search and sampling choose that token in different ways. The KV-cache stores old Keys and Values so they are not computed again.

## Plots

![NumPy self-attention weights](plots/attention_scratch.png)
*Self-attention from scratch: every row sums to 1.*

![DistilBERT attention heads](plots/attention_heads.png)
*Six real DistilBERT heads showing different attention patterns.*

![Sinusoidal positional encoding](plots/positional_encoding.png)
*Sinusoidal encoding: each position (row) has its own pattern.*

![Causal mask](plots/causal_mask.png)
*Masked self-attention: nothing above the diagonal.*

![T5 cross-attention](plots/cross_attention.png)
*Cross-attention: French output tokens (rows) over English input tokens (columns).*

![Accuracy vs truncation length](plots/truncation_accuracy.png)
*Accuracy at max_length 64, 128, 256 and 512.*

![Time vs input length](plots/time_vs_length.png)
*Time of one DistilBERT forward pass as the input gets longer.*

## Evaluation results and measured disadvantages

<!-- RESULTS START -->
Run the notebook to fill this section with the measured results.
<!-- RESULTS END -->

## How to run

```bash
pip install -r requirements.txt jupyter
jupyter nbconvert --to notebook --execute --inplace DL_PR6.ipynb
jupyter nbconvert --to html DL_PR6.ipynb
```

## Files

- `DL_PR6.ipynb`: all 6 tasks
- `DL_PR6.html`: exported notebook
- `plots/`: saved figures
- `requirements.txt`: library versions

## Video

Video link: _paste your Google Drive or YouTube (Unlisted) link here_
