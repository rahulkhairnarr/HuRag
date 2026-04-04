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

# Lookup by id
PASSAGE_BY_ID: Dict[str, CorpusPassage] = {p.id: p for p in CORPUS_PASSAGES}
QUESTION_BY_ID: Dict[str, BenchmarkQuestion] = {q.id: q for q in BENCHMARK_QUESTIONS}
