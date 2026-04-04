"""Synthetic benchmark corpus for HuRag vs Baseline RAG comparison.

The corpus covers machine-learning topics with explicit concept relationships so
graph-based retrieval (HuRag Full) has an observable advantage over pure vector
search on multi-hop questions.

Graph structure (simplified):
    neural_network ─ENABLES──► backpropagation
    backpropagation ─USES────► gradient_descent
    loss_function ──PART_OF──► backpropagation
    activation_function─PART_OF► neural_network
    learning_rate ──PART_OF──► gradient_descent
    transformer ────IS_A─────► neural_network
    overfitting ────RELATED_TO► neural_network
    regularization ─PREVENTS─► overfitting

PageIndex hierarchical test corpus (added 2026-04):
  A synthetic "Deep Learning Practitioner's Guide" document with a clear
  section / subsection hierarchy.  These passages are designed to exercise
  PageIndex's tree-navigation advantage:

  Chapter 1 — Introduction to Deep Learning          (p_dl_intro)
  Chapter 2 — Neural Architectures
      §2.1   Multi-Layer Perceptrons                 (p_dl_mlp)
      §2.2   Convolutional Neural Networks           (p_dl_cnn)
      §2.3   Recurrent Neural Networks               (p_dl_rnn)
  Chapter 3 — Training Methodology
      §3.1   Optimisation Methods                    (p_dl_optimization)
      §3.2   Regularisation Techniques               (p_dl_regularization)
  Chapter 4 — Model Evaluation
      §4.0   Evaluation Overview                     (p_dl_evaluation)
      §4.1   Evaluation Metrics                      (p_dl_metrics)
      §4.2   Cross-Validation                        (p_dl_crossval)

  Hierarchical questions target specific sections / subsections so that a
  retriever which understands structure (PageIndex) can navigate directly to
  the right node rather than relying on surface similarity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class CorpusPassage:
    """A single text passage in the benchmark corpus."""

    id: str
    title: str
    text: str
    # Concept labels that should become graph nodes
    concepts: List[str] = field(default_factory=list)
    # (subject, predicate, object, confidence) tuples
    relationships: List[tuple] = field(default_factory=list)
    importance_score: float = 0.7


@dataclass
class BenchmarkQuestion:
    """A benchmark query with ground-truth relevant passage IDs."""

    id: str
    query: str
    # Passage IDs that are relevant, ordered by decreasing relevance
    relevant_ids: List[str] = field(default_factory=list)
    # Passage IDs that should NOT appear in results (true negatives)
    irrelevant_ids: List[str] = field(default_factory=list)
    # Whether this question requires multi-hop graph traversal to be answered well
    requires_graph: bool = False


# ---------------------------------------------------------------------------
# Corpus passages
# ---------------------------------------------------------------------------

CORPUS_PASSAGES: List[CorpusPassage] = [
    CorpusPassage(
        id="p_neural_network",
        title="Introduction to Neural Networks",
        text=(
            "A neural network is a computational model inspired by the brain. "
            "It consists of layers of interconnected neurons (perceptrons). "
            "Each neuron receives weighted inputs, applies an activation function, "
            "and passes the result to the next layer. Neural networks learn by "
            "adjusting their weights during training to minimise a loss function. "
            "Deep neural networks with many hidden layers can learn complex patterns "
            "from data, making them the backbone of modern machine learning."
        ),
        concepts=["neural network", "perceptron", "machine learning", "hidden layer", "weights"],
        relationships=[
            ("neural network", "ENABLES", "backpropagation", 0.9),
            ("neural network", "USES", "activation function", 0.9),
            ("neural network", "IS_A", "machine learning", 0.8),
        ],
        importance_score=0.9,
    ),
    CorpusPassage(
        id="p_backpropagation",
        title="Backpropagation Algorithm",
        text=(
            "Backpropagation is the algorithm used to train neural networks. "
            "It works by propagating the error signal backwards through the network "
            "using the chain rule of calculus to compute gradients. "
            "For each layer the partial derivative of the loss with respect to the "
            "weights is calculated, allowing gradient descent to update the weights. "
            "Backpropagation is computationally efficient because it reuses intermediate "
            "values computed during the forward pass."
        ),
        concepts=["backpropagation", "chain rule", "gradient", "loss function", "partial derivative"],
        relationships=[
            ("backpropagation", "USES", "gradient descent", 0.95),
            ("backpropagation", "COMPUTES", "loss function", 0.9),
            ("backpropagation", "USES", "chain rule", 0.9),
        ],
        importance_score=0.95,
    ),
    CorpusPassage(
        id="p_gradient_descent",
        title="Gradient Descent Optimization",
        text=(
            "Gradient descent is an iterative optimisation algorithm used to minimise "
            "a loss function. At each step the parameters are updated in the direction "
            "opposite to the gradient: θ ← θ − η∇L(θ), where η is the learning rate. "
            "Variants include stochastic gradient descent (SGD), mini-batch SGD, Adam, "
            "and RMSProp. The learning rate controls step size and critically affects "
            "convergence speed and stability."
        ),
        concepts=["gradient descent", "optimisation", "learning rate", "SGD", "Adam"],
        relationships=[
            ("gradient descent", "CONTROLLED_BY", "learning rate", 0.95),
            ("gradient descent", "MINIMISES", "loss function", 0.9),
            ("gradient descent", "VARIANT_OF", "optimisation", 0.8),
        ],
        importance_score=0.9,
    ),
    CorpusPassage(
        id="p_overfitting",
        title="Overfitting and Regularisation",
        text=(
            "Overfitting occurs when a model learns the training data too well, "
            "including its noise, and therefore generalises poorly to unseen data. "
            "Regularisation techniques reduce overfitting by adding a penalty term to "
            "the loss function (L1/L2 regularisation), randomly dropping neurons during "
            "training (dropout), or stopping training early. Monitoring validation loss "
            "alongside training loss is the primary diagnostic for overfitting."
        ),
        concepts=["overfitting", "regularisation", "dropout", "generalisation", "validation loss"],
        relationships=[
            ("overfitting", "RELATED_TO", "neural network", 0.85),
            ("regularisation", "PREVENTS", "overfitting", 0.95),
            ("dropout", "IS_A", "regularisation", 0.9),
        ],
        importance_score=0.8,
    ),
    CorpusPassage(
        id="p_transformer",
        title="Transformer Architecture",
        text=(
            "The Transformer is a neural network architecture introduced in the paper "
            "'Attention Is All You Need' (Vaswani et al., 2017). It replaces recurrence "
            "with multi-head self-attention mechanisms, allowing the model to attend to "
            "all positions of the input simultaneously. Transformers consist of stacked "
            "encoder and decoder blocks and underpin large language models such as GPT "
            "and BERT. The self-attention mechanism computes attention scores for each "
            "pair of tokens, capturing long-range dependencies efficiently."
        ),
        concepts=["transformer", "self-attention", "encoder", "decoder", "language model"],
        relationships=[
            ("transformer", "IS_A", "neural network", 0.95),
            ("transformer", "USES", "self-attention", 0.98),
            ("self-attention", "PART_OF", "transformer", 0.98),
        ],
        importance_score=0.9,
    ),
    CorpusPassage(
        id="p_loss_functions",
        title="Loss Functions in Deep Learning",
        text=(
            "A loss function (also called cost function or objective function) measures "
            "how far the model's predictions are from the true labels. Common loss "
            "functions include mean-squared error (MSE) for regression, cross-entropy "
            "loss for classification, and hinge loss for SVMs. The choice of loss "
            "function directly affects what backpropagation optimises. The loss surface "
            "topology influences how gradient descent navigates to a minimum."
        ),
        concepts=["loss function", "cross-entropy", "mean squared error", "cost function"],
        relationships=[
            ("loss function", "PART_OF", "backpropagation", 0.9),
            ("loss function", "GUIDES", "gradient descent", 0.9),
            ("cross-entropy", "IS_A", "loss function", 0.9),
        ],
        importance_score=0.85,
    ),
    CorpusPassage(
        id="p_activation_functions",
        title="Activation Functions",
        text=(
            "Activation functions introduce non-linearity into neural networks, enabling "
            "them to learn complex mappings. ReLU (Rectified Linear Unit) is the most "
            "commonly used activation function: f(x) = max(0, x). Sigmoid maps inputs "
            "to (0,1) and is used in binary classification output layers. Tanh maps to "
            "(-1,1) and is zero-centred. Softmax converts logits to a probability "
            "distribution over classes. Without non-linear activations a deep neural "
            "network collapses to a single linear transformation."
        ),
        concepts=["activation function", "ReLU", "sigmoid", "softmax", "non-linearity"],
        relationships=[
            ("activation function", "PART_OF", "neural network", 0.95),
            ("ReLU", "IS_A", "activation function", 0.95),
            ("sigmoid", "IS_A", "activation function", 0.9),
        ],
        importance_score=0.8,
    ),
    CorpusPassage(
        id="p_learning_rate",
        title="Learning Rate and Scheduling",
        text=(
            "The learning rate η is the most important hyperparameter for gradient "
            "descent. Too large a learning rate causes the optimiser to overshoot "
            "minima; too small leads to slow convergence or getting stuck in local "
            "minima. Learning rate schedulers dynamically adjust η during training: "
            "step decay, cosine annealing, and warm-up schedules are popular choices. "
            "Adaptive optimisers such as Adam maintain per-parameter learning rates, "
            "reducing sensitivity to the global learning rate setting."
        ),
        concepts=["learning rate", "cosine annealing", "warm-up", "hyperparameter", "adaptive optimiser"],
        relationships=[
            ("learning rate", "PART_OF", "gradient descent", 0.95),
            ("learning rate", "AFFECTS", "convergence", 0.9),
            ("Adam", "ADAPTS", "learning rate", 0.9),
        ],
        importance_score=0.8,
    ),
    CorpusPassage(
        id="p_sql_databases",
        title="SQL and Relational Databases",
        text=(
            "SQL (Structured Query Language) is the standard language for managing "
            "relational databases. Core SQL commands include SELECT for retrieving data, "
            "INSERT for adding rows, UPDATE for modifying existing rows, and DELETE for "
            "removing rows. Relational databases organise data in tables with rows and "
            "columns. Foreign keys enforce referential integrity between tables. Indexes "
            "speed up query execution by allowing the database engine to avoid full "
            "table scans."
        ),
        concepts=["SQL", "relational database", "SELECT", "index", "foreign key"],
        relationships=[
            ("SQL", "QUERIES", "relational database", 0.95),
            ("index", "OPTIMISES", "SQL", 0.9),
            ("foreign key", "ENFORCES", "referential integrity", 0.85),
        ],
        importance_score=0.7,
    ),
    CorpusPassage(
        id="p_python_basics",
        title="Python Programming Fundamentals",
        text=(
            "Python is a high-level, dynamically-typed programming language widely used "
            "in data science and machine learning. Functions are defined with the `def` "
            "keyword and support default arguments, *args, and **kwargs. Classes use "
            "object-oriented programming with `__init__` constructors and method "
            "inheritance. Python's `numpy`, `pandas`, and `scikit-learn` libraries form "
            "the foundation of the ML ecosystem. List comprehensions and generator "
            "expressions provide concise iteration patterns."
        ),
        concepts=["Python", "function", "class", "numpy", "machine learning"],
        relationships=[
            ("Python", "USED_FOR", "machine learning", 0.8),
            ("numpy", "PART_OF", "Python", 0.8),
        ],
        importance_score=0.6,
    ),
]

# ---------------------------------------------------------------------------
# Benchmark questions
# ---------------------------------------------------------------------------

BENCHMARK_QUESTIONS: List[BenchmarkQuestion] = [
    BenchmarkQuestion(
        id="q_backprop",
        query="What is backpropagation and how does it compute gradients?",
        relevant_ids=["p_backpropagation", "p_neural_network", "p_gradient_descent", "p_loss_functions"],
        irrelevant_ids=["p_sql_databases", "p_python_basics"],
        requires_graph=False,
    ),
    BenchmarkQuestion(
        id="q_gradient",
        query="How does gradient descent optimise a neural network during training?",
        relevant_ids=["p_gradient_descent", "p_backpropagation", "p_learning_rate", "p_neural_network"],
        irrelevant_ids=["p_sql_databases", "p_transformer"],
        requires_graph=True,  # p_learning_rate is a hop away from p_gradient_descent via learning_rate→PART_OF→gradient_descent
    ),
    BenchmarkQuestion(
        id="q_overfitting",
        query="What causes overfitting and which techniques prevent it?",
        relevant_ids=["p_overfitting", "p_neural_network"],
        irrelevant_ids=["p_sql_databases", "p_transformer"],
        requires_graph=False,
    ),
    BenchmarkQuestion(
        id="q_transformer",
        query="Explain the transformer architecture and the self-attention mechanism.",
        relevant_ids=["p_transformer", "p_neural_network", "p_activation_functions"],
        irrelevant_ids=["p_sql_databases", "p_python_basics"],
        requires_graph=True,  # p_activation_functions is a graph-hop away via activation_function→PART_OF→neural_network
    ),
    BenchmarkQuestion(
        id="q_sql",
        query="What SQL commands are used for querying and modifying database tables?",
        relevant_ids=["p_sql_databases"],
        irrelevant_ids=[
            "p_neural_network", "p_backpropagation", "p_gradient_descent",
            "p_transformer", "p_overfitting",
        ],
        requires_graph=False,
    ),
    BenchmarkQuestion(
        id="q_end_to_end",
        query="How are loss functions, backpropagation, and gradient descent connected in deep learning training?",
        relevant_ids=[
            "p_loss_functions", "p_backpropagation", "p_gradient_descent",
            "p_neural_network", "p_learning_rate",
        ],
        irrelevant_ids=["p_sql_databases", "p_python_basics"],
        requires_graph=True,  # multi-hop: loss→backprop→gradient_descent→learning_rate
    ),
]

# ---------------------------------------------------------------------------
# PageIndex hierarchical corpus — "Deep Learning Practitioner's Guide"
# ---------------------------------------------------------------------------
# These passages simulate a structured document where each entry corresponds
# to a labelled chapter / section.  PageIndex can navigate the tree to the
# right section directly; flat vector search must rely on surface similarity.

HIERARCHICAL_PASSAGES: List[CorpusPassage] = [
    # ── Chapter 1: Introduction ──────────────────────────────────────────────
    CorpusPassage(
        id="p_dl_intro",
        title="Chapter 1: Introduction to Deep Learning",
        text=(
            "Deep learning is a subfield of machine learning based on artificial "
            "neural networks with multiple processing layers. This guide covers the "
            "fundamental concepts, architectures, and practical techniques used by "
            "deep learning practitioners. The subsequent chapters walk through "
            "neural architectures (Chapter 2), training methodology (Chapter 3), "
            "and model evaluation (Chapter 4). Mastering these topics provides a "
            "solid foundation for building state-of-the-art models."
        ),
        concepts=["deep learning", "neural network", "guide", "overview",
                  "machine learning", "architecture", "training", "evaluation"],
        relationships=[
            ("deep learning", "IS_A", "machine learning", 0.95),
            ("deep learning", "COVERS", "neural architectures", 0.9),
            ("deep learning", "COVERS", "training methodology", 0.9),
        ],
        importance_score=0.7,
    ),

    # ── Chapter 2 §2.1: MLPs ────────────────────────────────────────────────
    CorpusPassage(
        id="p_dl_mlp",
        title="Section 2.1: Multi-Layer Perceptrons",
        text=(
            "A Multi-Layer Perceptron (MLP) is the simplest form of feedforward "
            "deep neural network.  It consists of an input layer, one or more "
            "hidden layers of fully-connected neurons, and an output layer. "
            "Each neuron applies a linear transformation followed by a non-linear "
            "activation function.  MLPs are universal function approximators: "
            "given enough neurons and depth, they can approximate any continuous "
            "function.  Training uses backpropagation with stochastic gradient "
            "descent to minimise a task-specific loss function."
        ),
        concepts=["MLP", "multi-layer perceptron", "feedforward", "fully-connected",
                  "hidden layer", "universal approximator", "backpropagation"],
        relationships=[
            ("MLP", "IS_A", "neural network", 0.95),
            ("MLP", "USES", "backpropagation", 0.9),
            ("MLP", "USES", "activation function", 0.9),
        ],
        importance_score=0.8,
    ),

    # ── Chapter 2 §2.2: CNNs ────────────────────────────────────────────────
    CorpusPassage(
        id="p_dl_cnn",
        title="Section 2.2: Convolutional Neural Networks",
        text=(
            "Convolutional Neural Networks (CNNs) are specialised architectures "
            "designed for spatially-structured data such as images and audio. "
            "The key operation is convolution: a small learnable filter slides "
            "across the input, producing feature maps that capture local patterns. "
            "Pooling layers downsample spatial dimensions, making representations "
            "progressively more abstract.  CNNs leverage weight sharing and local "
            "connectivity to drastically reduce parameter count versus fully-connected "
            "networks of equivalent capacity.  Landmark CNN architectures include "
            "LeNet, AlexNet, VGGNet, ResNet, and EfficientNet."
        ),
        concepts=["CNN", "convolutional", "convolution", "filter", "feature map",
                  "pooling", "weight sharing", "ResNet", "image recognition"],
        relationships=[
            ("CNN", "IS_A", "neural network", 0.95),
            ("CNN", "USES", "convolution", 0.98),
            ("CNN", "DESIGNED_FOR", "image recognition", 0.9),
        ],
        importance_score=0.85,
    ),

    # ── Chapter 2 §2.3: RNNs ────────────────────────────────────────────────
    CorpusPassage(
        id="p_dl_rnn",
        title="Section 2.3: Recurrent Neural Networks",
        text=(
            "Recurrent Neural Networks (RNNs) process sequential data by maintaining "
            "a hidden state that is updated at each time step.  Unlike feedforward "
            "networks, RNNs share weights across time, allowing them to handle "
            "variable-length sequences.  Vanilla RNNs suffer from the vanishing "
            "gradient problem, which Long Short-Term Memory (LSTM) and Gated "
            "Recurrent Unit (GRU) architectures address through gating mechanisms. "
            "RNNs are used in natural language processing, speech recognition, "
            "and time-series forecasting.  Transformers have largely superseded "
            "RNNs for NLP tasks due to parallelisation advantages."
        ),
        concepts=["RNN", "recurrent", "LSTM", "GRU", "sequential", "hidden state",
                  "vanishing gradient", "time series", "NLP", "gating"],
        relationships=[
            ("RNN", "IS_A", "neural network", 0.95),
            ("LSTM", "SOLVES", "vanishing gradient", 0.9),
            ("transformer", "SUPERSEDES", "RNN", 0.8),
        ],
        importance_score=0.8,
    ),

    # ── Chapter 3 §3.1: Optimisation ────────────────────────────────────────
    CorpusPassage(
        id="p_dl_optimization",
        title="Section 3.1: Optimisation Methods for Deep Learning",
        text=(
            "Selecting the right optimiser is critical for training deep networks "
            "efficiently.  Stochastic Gradient Descent (SGD) with momentum is still "
            "competitive for vision tasks when combined with a well-tuned learning "
            "rate schedule.  Adaptive optimisers (Adam, AdaGrad, RMSProp) maintain "
            "per-parameter learning rates and are easier to tune for many tasks. "
            "Batch size affects both gradient noise and hardware utilisation: "
            "larger batches produce smoother gradients but may generalise worse. "
            "Gradient clipping prevents exploding gradients in deep or recurrent "
            "networks.  Learning rate warm-up — starting with a small lr and "
            "ramping up — stabilises early training."
        ),
        concepts=["optimisation", "SGD", "Adam", "AdaGrad", "RMSProp", "momentum",
                  "learning rate schedule", "gradient clipping", "batch size", "warm-up"],
        relationships=[
            ("Adam", "IS_A", "optimisation", 0.9),
            ("gradient clipping", "PREVENTS", "exploding gradient", 0.9),
            ("learning rate schedule", "IMPROVES", "training stability", 0.85),
        ],
        importance_score=0.85,
    ),

    # ── Chapter 3 §3.2: Regularisation ──────────────────────────────────────
    CorpusPassage(
        id="p_dl_regularization",
        title="Section 3.2: Regularisation Techniques",
        text=(
            "Regularisation encompasses techniques that reduce overfitting and "
            "improve generalisation.  Weight decay (L2 regularisation) penalises "
            "large weights; Lasso (L1) encourages sparsity.  Dropout randomly "
            "deactivates a fraction of neurons during each training step, acting as "
            "an ensemble of many sub-networks.  Batch Normalisation stabilises "
            "activations and acts as a mild regulariser.  Data augmentation — "
            "random crops, flips, colour jitter — artificially expands the training "
            "set and is especially effective for vision models.  Early stopping "
            "halts training when validation loss stops improving."
        ),
        concepts=["regularisation", "weight decay", "L2", "L1", "dropout",
                  "batch normalisation", "data augmentation", "early stopping", "overfitting"],
        relationships=[
            ("dropout", "PREVENTS", "overfitting", 0.95),
            ("weight decay", "IS_A", "regularisation", 0.9),
            ("batch normalisation", "STABILISES", "training", 0.85),
        ],
        importance_score=0.85,
    ),

    # ── Chapter 4 §4.0: Evaluation Overview ─────────────────────────────────
    CorpusPassage(
        id="p_dl_evaluation",
        title="Chapter 4: Model Evaluation Overview",
        text=(
            "Rigorous model evaluation is essential to avoid over-optimistic "
            "conclusions from training-set performance.  This chapter introduces "
            "the standard evaluation workflow: splitting data into train, validation, "
            "and test sets; choosing appropriate metrics for the task (§4.1); and "
            "applying cross-validation to obtain reliable estimates with limited "
            "data (§4.2).  A model that performs well on the test set but was "
            "indirectly tuned to it (through repeated hyperparameter selection) may "
            "still over-report performance — hold-out test sets must remain unseen "
            "until final evaluation."
        ),
        concepts=["evaluation", "train/val/test split", "metrics", "cross-validation",
                  "test set", "hyperparameter", "overfitting", "generalisation"],
        relationships=[
            ("evaluation", "USES", "metrics", 0.9),
            ("evaluation", "USES", "cross-validation", 0.9),
            ("test set", "MEASURES", "generalisation", 0.85),
        ],
        importance_score=0.8,
    ),

    # ── Chapter 4 §4.1: Metrics ─────────────────────────────────────────────
    CorpusPassage(
        id="p_dl_metrics",
        title="Section 4.1: Evaluation Metrics",
        text=(
            "The choice of evaluation metric must reflect the deployment objective. "
            "For classification tasks, accuracy measures overall correctness but "
            "is misleading on imbalanced datasets; precision, recall, and F1-score "
            "provide a more nuanced picture.  The ROC curve plots true-positive "
            "rate against false-positive rate across thresholds; AUC-ROC summarises "
            "this into a single value.  For regression, mean absolute error (MAE) "
            "and root-mean-squared error (RMSE) are standard.  In natural language "
            "generation, BLEU, ROUGE, and BERTScore are used.  Multi-label tasks "
            "require micro/macro-averaged variants of precision and recall."
        ),
        concepts=["metrics", "accuracy", "precision", "recall", "F1", "ROC", "AUC",
                  "MAE", "RMSE", "BLEU", "ROUGE", "classification", "regression"],
        relationships=[
            ("F1", "COMBINES", "precision and recall", 0.95),
            ("AUC", "SUMMARISES", "ROC curve", 0.9),
            ("BLEU", "MEASURES", "text generation quality", 0.85),
        ],
        importance_score=0.85,
    ),

    # ── Chapter 4 §4.2: Cross-Validation ────────────────────────────────────
    CorpusPassage(
        id="p_dl_crossval",
        title="Section 4.2: Cross-Validation",
        text=(
            "Cross-validation (CV) is a technique for obtaining a more reliable "
            "performance estimate when data is limited.  In k-fold CV the dataset "
            "is partitioned into k equal folds; the model is trained on k-1 folds "
            "and evaluated on the remaining fold, repeating k times and averaging "
            "results.  Stratified k-fold preserves class proportions in each fold. "
            "Leave-one-out CV (LOOCV) is the extreme case with k equal to the "
            "dataset size — expensive but unbiased.  Nested CV separates "
            "hyperparameter search from final performance estimation, preventing "
            "optimism bias.  For time-series data, walk-forward (expanding window) "
            "CV respects temporal ordering."
        ),
        concepts=["cross-validation", "k-fold", "stratified", "LOOCV", "nested CV",
                  "walk-forward", "bias", "variance", "generalisation"],
        relationships=[
            ("k-fold CV", "IS_A", "cross-validation", 0.95),
            ("nested CV", "PREVENTS", "optimism bias", 0.9),
            ("walk-forward CV", "HANDLES", "time-series", 0.9),
        ],
        importance_score=0.8,
    ),
]

# Combined corpus (original + hierarchical)
ALL_CORPUS_PASSAGES: List[CorpusPassage] = CORPUS_PASSAGES + HIERARCHICAL_PASSAGES

# ---------------------------------------------------------------------------
# Hierarchical benchmark questions  (PageIndex-specific)
# ---------------------------------------------------------------------------
# These questions target specific sections / subsections of the "Deep Learning
# Guide" document.  A tree-navigating retriever (PageIndex) can find the right
# section via title/concept reasoning, giving it a structural advantage over
# flat vector search.

HIERARCHICAL_QUESTIONS: List[BenchmarkQuestion] = [
    BenchmarkQuestion(
        id="q_cnn_architecture",
        query="How do convolutional neural networks process images using filters and pooling?",
        relevant_ids=["p_dl_cnn", "p_dl_mlp", "p_dl_intro"],
        irrelevant_ids=["p_dl_crossval", "p_sql_databases", "p_python_basics"],
        requires_graph=False,
    ),
    BenchmarkQuestion(
        id="q_rnn_sequential",
        query="What architecture handles sequential data and solves the vanishing gradient problem?",
        relevant_ids=["p_dl_rnn", "p_dl_mlp"],
        irrelevant_ids=["p_dl_metrics", "p_sql_databases", "p_dl_cnn"],
        requires_graph=False,
    ),
    BenchmarkQuestion(
        id="q_evaluation_metrics",
        query="What metrics are used to evaluate deep learning model performance on classification tasks?",
        relevant_ids=["p_dl_metrics", "p_dl_evaluation"],
        irrelevant_ids=["p_dl_optimization", "p_sql_databases", "p_dl_rnn"],
        requires_graph=False,
    ),
    BenchmarkQuestion(
        id="q_crossval_limited_data",
        query="How does k-fold cross-validation help evaluate models when training data is limited?",
        relevant_ids=["p_dl_crossval", "p_dl_evaluation"],
        irrelevant_ids=["p_dl_cnn", "p_sql_databases", "p_dl_optimization"],
        requires_graph=False,
    ),
    BenchmarkQuestion(
        id="q_dl_training_complete",
        query=(
            "Describe the complete deep learning training pipeline: choosing an "
            "architecture, selecting an optimiser, and preventing overfitting."
        ),
        relevant_ids=[
            "p_dl_intro", "p_dl_mlp", "p_dl_optimization",
            "p_dl_regularization", "p_dl_evaluation",
        ],
        irrelevant_ids=["p_sql_databases", "p_python_basics"],
        requires_graph=True,  # spans three chapters; requires cross-section navigation
    ),
    BenchmarkQuestion(
        id="q_regularization_techniques",
        query="What regularisation techniques prevent overfitting in deep neural networks?",
        relevant_ids=["p_dl_regularization", "p_overfitting", "p_dl_optimization"],
        irrelevant_ids=["p_sql_databases", "p_dl_crossval", "p_dl_rnn"],
        requires_graph=True,  # connects §3.2 with the existing overfitting passage via graph
    ),
]

# All questions (original + hierarchical)
ALL_BENCHMARK_QUESTIONS: List[BenchmarkQuestion] = BENCHMARK_QUESTIONS + HIERARCHICAL_QUESTIONS

# Lookup by id
PASSAGE_BY_ID: Dict[str, CorpusPassage] = {p.id: p for p in ALL_CORPUS_PASSAGES}
QUESTION_BY_ID: Dict[str, BenchmarkQuestion] = {q.id: q for q in ALL_BENCHMARK_QUESTIONS}
