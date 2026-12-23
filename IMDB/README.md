# DL PR 5: Sentiment Analysis with RNN, LSTM and GRU

Binary sentiment classification (positive / negative) of movie reviews using a Many-to-One recurrent network in TensorFlow / Keras.

**Red & White Skill Education | Deep Learning | Practical Report 5**

## Dataset
[IMDB Dataset of 50K Movie Reviews (Kaggle)](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews): 50,000 reviews, 25,000 positive and 25,000 negative. The CSV is not included in this repository; download it from the link.

**Citation:** Andrew L. Maas, Raymond E. Daly, Peter T. Pham, Dan Huang, Andrew Y. Ng and Christopher Potts. *Learning Word Vectors for Sentiment Analysis.* Proceedings of ACL 2011.

## Preprocessing
1. Removed duplicate reviews before splitting, to avoid data leakage.
2. Lowercased the text, removed HTML tags and every character except letters and apostrophes, and collapsed spaces. Stop-words are kept because words like *not* change the meaning.
3. Split 80/20 (stratified, `random_state=42`).
4. Fitted `Tokenizer(num_words=10000, oov_token='<OOV>')` on the training texts only.
5. Pre-padded and pre-truncated to MAXLEN (about the 90th percentile of review length).

![Review length distribution](plots/length_distribution.png)

## RNN
A Recurrent Neural Network reads one word at a time and keeps a hidden state that summarises what it has read: `h(t) = tanh(Wxh·x(t) + Whh·h(t-1) + b)`. The same weights are reused at every step, so the parameter count does not depend on review length. During backpropagation through time the gradient is multiplied again and again, so it tends to vanish and the network forgets early words.

![Manual RNN forward pass](plots/rnn_forward_heatmap.png)

## LSTM
Long Short-Term Memory adds a cell state that works as a protected memory path, controlled by three gates. The forget gate decides what to remove, the input gate decides what to write and the output gate decides what to reveal. Because the cell state is updated by addition and element-wise multiplication, gradients can travel across many more time steps.

## GRU
The Gated Recurrent Unit is a simpler gated cell with no separate cell state. Its update gate decides how much old memory to keep and its reset gate decides how much of the past to use for the new candidate. It has about three quarters of the LSTM's recurrent parameters.

## Gradient Flow
![Gradient norm per time step](plots/gradient_norms_all_cells.png)

*Gradient size at each time step for SimpleRNN, LSTM and GRU (log scale). A curve that falls towards step 1 means early words have little effect on learning.*

## Training Curves
![Training curves](plots/training_curves_rnn_lstm_gru.png)

## Results
<!-- RESULTS_START -->
_Run the notebook to fill this table._
<!-- RESULTS_END -->

![Results table](plots/results_table.png)

![ROC curves](plots/roc_curves.png)

![Accuracy by review length](plots/accuracy_by_length.png)

## Recommendation
<!-- RECOMMENDATION_START -->
_Run the notebook to fill this section._
<!-- RECOMMENDATION_END -->

## Tools Used
Python 3, TensorFlow / Keras, scikit-learn, pandas, NumPy, Matplotlib, Seaborn, Jupyter Notebook.

## How to Run
1. `pip install -r requirements.txt`
2. Put `IMDB Dataset.csv` in this folder.
3. Open `DL_PR5.ipynb` and choose **Restart & Run All** (a GPU is recommended).
4. Export to HTML: `jupyter nbconvert --to html DL_PR5.ipynb`
