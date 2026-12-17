# Learn AI in 15 Steps

A guide that follows the "Learn AI in 15 Steps" roadmap. Each step covers what you learn, why it matters, the key topics, a hands-on task, resources and self-check questions. Where the SOC4040 course materials in this repository fit a step, they are linked.

*O'zbekcha variant: [README.md](README.md)*

## Roadmap

```mermaid
flowchart LR
    A[1. Mathematics] --> B[2. Programming] --> C[3. Data] --> D[4. ML basics] --> E[5. Deep Learning]
    E --> F[6. Computer Vision] --> G[7. NLP] --> H[8. Reinforcement Learning] --> I[9. Optimization] --> J[10. Big Data]
    J --> K[11. Cloud & Deployment] --> L[12. Ethics & XAI] --> M[13. Advanced topics] --> N[14. Monitoring] --> O[15. Specialization]
```

| # | Step | Approx. time | Stage |
|---|---|---|---|
| 1 | [Foundations of Mathematics](#1-foundations-of-mathematics) | 4–6 weeks | Foundation |
| 2 | [Programming Skills](#2-programming-skills) | 4–6 weeks | Foundation |
| 3 | [Data Handling and Preprocessing](#3-data-handling-and-preprocessing) | 2–3 weeks | Foundation |
| 4 | [Machine Learning Basics](#4-machine-learning-basics) | 6–8 weeks | Core |
| 5 | [Deep Learning Fundamentals](#5-deep-learning-fundamentals) | 4–6 weeks | Core |
| 6 | [Computer Vision](#6-computer-vision) | 3–4 weeks | Domains |
| 7 | [Natural Language Processing (NLP)](#7-natural-language-processing-nlp) | 4–6 weeks | Domains |
| 8 | [Reinforcement Learning](#8-reinforcement-learning) | 3–4 weeks | Domains |
| 9 | [AI Model Optimization](#9-ai-model-optimization) | 2–3 weeks | Engineering |
| 10 | [Big Data and Distributed Computing](#10-big-data-and-distributed-computing) | 2–3 weeks | Engineering |
| 11 | [Cloud and Deployment](#11-cloud-and-deployment) | 2–3 weeks | Engineering |
| 12 | [Explainability and Ethics in AI](#12-explainability-and-ethics-in-ai) | 1–2 weeks | Responsibility |
| 13 | [Advanced Topics in AI](#13-advanced-topics-in-ai) | 4+ weeks | Going deeper |
| 14 | [AI Model Monitoring and Maintenance](#14-ai-model-monitoring-and-maintenance) | 1–2 weeks | Engineering |
| 15 | [Specializations in AI](#15-specializations-in-ai) | ongoing | Career |

At 10–15 hours a week, steps 1–7 take roughly 6–8 months. The rest is learned mostly on the job and through projects.

**Main advice:** finish every step with a small project and put it on GitHub. Don't move on after reading theory without writing code.

---

## 1. Foundations of Mathematics

**Why it matters:** every ML algorithm is a mathematical formula. Gradient descent is derivatives, a neural network is matrix multiplication, a loss function is probability.

**Key topics**

- **Linear algebra:** vectors, matrices, matrix multiplication, transpose, inverse, dot product, norms ($L_1$, $L_2$), eigenvalues and eigenvectors (for PCA), SVD.
- **Calculus:** derivatives, partial derivatives, gradient, chain rule (the basis of backpropagation), finding a function's minimum.
- **Probability:** conditional probability, Bayes' theorem, random variables, expectation, variance, distributions (normal, Bernoulli, binomial).
- **Statistics:** mean, median, standard deviation, correlation, hypothesis testing, confidence intervals.
- **Optimization:** convex functions, gradient descent, learning rate.

**Key formulas**

$$\text{Gradient descent:}\quad \theta := \theta - \alpha \nabla_\theta J(\theta)$$

$$\text{Bayes:}\quad P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}$$

$$\text{Chain rule:}\quad \frac{dz}{dx} = \frac{dz}{dy}\cdot\frac{dy}{dx}$$

**Hands-on task:** use NumPy and gradient descent to find the minimum of $f(x, y) = x^2 + 3y^2$, and plot the point at each iteration.

**Resources:** 3Blue1Brown — "Essence of Linear Algebra" and "Essence of Calculus"; Khan Academy (statistics and probability); book: *Mathematics for Machine Learning* (Deisenroth et al., free PDF).

**Check yourself**
1. Why does the gradient point in the direction of fastest increase?
2. What is the shape of the product of a $3 \times 2$ and a $2 \times 4$ matrix?
3. A disease test is 99% accurate and 1% of people have the disease. If the test is positive, what is the probability the person is sick? (Answer: ~50%)

---

## 2. Programming Skills

**Why it matters:** Python is the main language of AI. It has libraries for loading data, training models and deploying them.

**Key topics**

- **Python basics:** variables, lists/dicts/sets, functions, classes (OOP), list comprehensions, exception handling, modules and packages.
- **Scientific libraries:** `numpy` (vectorized computation), `pandas` (tabular data), `matplotlib` / `seaborn` (visualization).
- **Environment:** Jupyter Notebook, `venv` or `conda`, `pip`.
- **Tools:** Git and GitHub, the terminal (Linux commands), VS Code.
- **Extras:** SQL basics (SELECT, JOIN, GROUP BY), algorithms and complexity ($O(n)$, $O(n^2)$).

**An important habit — vectorization:**

```python
import numpy as np

x = np.random.rand(1_000_000)

# Slow: Python loop
s = 0
for v in x:
    s += v * v

# Fast: NumPy (about 100x faster)
s = np.dot(x, x)
```

**Hands-on task:** read a CSV file with `pandas`, count the missing values, print per-column statistics and draw 3 different plots. Put the project on GitHub using Git.

**Resources:** *Automate the Boring Stuff with Python* (free), Kaggle Learn — Python and Pandas courses, *Python for Data Analysis* (Wes McKinney).

**Check yourself**
1. What is the difference between a `list` and a `numpy.ndarray`?
2. What is the difference between `df.loc` and `df.iloc`?
3. What is broadcasting? What shape do you get when adding arrays of shapes `(3, 1)` and `(1, 4)`?

---

## 3. Data Handling and Preprocessing

**Why it matters:** "garbage in, garbage out". In real projects 60–80% of the time goes into cleaning and preparing data.

**Key topics**

- **Collecting data:** CSV/JSON/SQL, APIs, web scraping.
- **EDA (exploratory data analysis):** distributions, correlation, outliers.
- **Cleaning:** missing values (drop, or fill with mean/median/mode), duplicates, wrong types.
- **Encoding:** one-hot encoding, label/ordinal encoding.
- **Scaling:** standardization $z = \frac{x-\mu}{\sigma}$, min-max normalization $x' = \frac{x - x_{min}}{x_{max} - x_{min}}$.
- **Feature engineering:** building new features (e.g. family size = siblings + parents + 1).
- **Splitting:** train / validation / test, stratification.
- **Data leakage:** `fit` the scaler on the training set only; on the test set only `transform`.
- **Imbalanced data:** oversampling, SMOTE, class weights.

**Hands-on task:** fully prepare the Titanic data: fill the gaps, encode the categories, build new features and automate it all with `Pipeline` + `ColumnTransformer`.

**Materials in this repo:** [`5.2 Data preparation fo ML models.pdf`](../5.2%20Data%20preparation%20fo%20ML%20models.pdf), [`titanic_data_preparation.ipynb`](../titanic_data_preparation.ipynb).

**Check yourself**
1. Why can't you `fit` the scaler again on the test data?
2. When is ordinal encoding a better choice than one-hot?
3. Why is accuracy misleading on imbalanced data?

---

## 4. Machine Learning Basics

**Why it matters:** this is the core of AI. Deep learning is built on the same ideas: loss, gradients, overfitting, evaluation.

**Key topics**

- **Types of learning:** supervised (regression, classification), unsupervised (clustering, dimensionality reduction), semi-supervised, reinforcement.
- **Regression:** linear, multivariate, polynomial; MSE; the normal equation $\theta = (X^TX)^{-1}X^Ty$.
- **Classification:** logistic regression (sigmoid, cross-entropy), KNN, Naive Bayes, Decision Tree (entropy, Gini, information gain), Random Forest, SVM (margin, kernel trick), gradient boosting (XGBoost, LightGBM).
- **Unsupervised:** K-Means, K-Means++, hierarchical clustering, DBSCAN, PCA.
- **Evaluation:** confusion matrix, accuracy, precision, recall, F1, ROC-AUC; for regression MAE, RMSE, $R^2$.
- **Generalization:** bias–variance, overfitting/underfitting, regularization ($L_1$ — Lasso, $L_2$ — Ridge), cross-validation, hyperparameter tuning (Grid/Random Search).

**Key formulas**

$$\text{Precision} = \frac{TP}{TP+FP},\qquad \text{Recall} = \frac{TP}{TP+FN},\qquad F_1 = \frac{2PR}{P+R}$$

$$\text{Sigmoid: } \sigma(z) = \frac{1}{1+e^{-z}},\qquad \text{Entropy: } H = -\sum_i p_i \log_2 p_i$$

**Hands-on task:** compare 5 models (logistic regression, KNN, Decision Tree, Random Forest, SVM) on one dataset with 5-fold cross-validation and put the results in a table. Write linear regression from scratch using only NumPy.

**Materials in this repo:** lectures 1.2–6.2, notebooks [`linear_regression.ipynb`](../linear_regression.ipynb), [`logistic_regression.ipynb`](../logistic_regression.ipynb), [`Evaluating_ML_Models.ipynb`](../Evaluating_ML_Models.ipynb), [`SVM.ipynb`](../SVM.ipynb), [`K-Means.ipynb`](../K-Means.ipynb), [`PCA.ipynb`](../PCA.ipynb). Detailed theory: [`AI_Course_Study_Guide_EN.md`](../AI_Course_Study_Guide_EN.md).

**External resources:** Andrew Ng — *Machine Learning Specialization* (Coursera), *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* (Aurélien Géron), the scikit-learn documentation.

**Check yourself**
1. For a spam filter, which matters more: precision or recall? What about cancer diagnosis?
2. Train accuracy is 99%, test accuracy is 70%. What is the problem and how do you fix it?
3. Why should you scale the data before K-Means?

---

## 5. Deep Learning Fundamentals

**Why it matters:** on unstructured data such as images, text and audio, neural networks are much stronger than classical ML.

**Key topics**

- **Perceptron and the multilayer network (MLP):** weights, bias, forward pass.
- **Activation functions:** sigmoid, tanh, ReLU, Leaky ReLU, softmax.
- **Loss functions:** MSE, binary/categorical cross-entropy.
- **Backpropagation:** computing gradients with the chain rule.
- **Optimizers:** SGD, Momentum, RMSProp, Adam; learning rate scheduling.
- **Regularization:** Dropout, weight decay, early stopping, data augmentation.
- **Stability:** weight initialization (Xavier, He), Batch Normalization, vanishing/exploding gradients.
- **Frameworks:** PyTorch (the most popular in research and industry), TensorFlow/Keras.

**A minimal PyTorch training loop**

```python
import torch, torch.nn as nn

model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for x, y in train_loader:
    opt.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()   # backpropagation
    opt.step()        # update the weights
```

**Hands-on task:** write an MLP that recognizes MNIST digits, first in NumPy (backprop by hand), then in PyTorch. Reach 97%+ accuracy.

**Materials in this repo:** [`7.1. Deep Learning (DNN).pdf`](../7.1.%20Deep%20Learning%20(DNN).pdf), [`Neural_Network.ipynb`](../Neural_Network.ipynb).

**External resources:** Andrew Ng — *Deep Learning Specialization*, fast.ai — *Practical Deep Learning for Coders*, Andrej Karpathy — "Neural Networks: Zero to Hero" (YouTube), *Dive into Deep Learning* (d2l.ai, free).

**Check yourself**
1. Why is a deep network without activation functions equivalent to a single linear layer?
2. How does ReLU ease the vanishing gradient problem?
3. How does Dropout behave differently during training and inference?

---

## 6. Computer Vision

**Why it matters:** face recognition, medical imaging, self-driving cars and quality control all rely on computer vision.

**Key topics**

- **Image basics:** pixels, channels (RGB), processing with OpenCV.
- **CNN:** convolution, filter (kernel), stride, padding, pooling. Output size:

$$O = \left\lfloor \frac{N - F + 2P}{S} \right\rfloor + 1$$

- **Architectures:** LeNet, AlexNet, VGG, ResNet (residual connections), Inception, MobileNet/EfficientNet (lightweight CNNs, depthwise separable convolution).
- **Transfer learning:** fine-tuning a model pretrained on ImageNet for your own task.
- **Tasks:** classification, object detection (the R-CNN family, YOLO, SSD; IoU, NMS, mAP), segmentation (U-Net, Mask R-CNN).
- **Modern:** Vision Transformer (ViT), CLIP, diffusion models.

**Hands-on task:** train ResNet18 with transfer learning on a small dataset you collect yourself (e.g. photos of 3 kinds of fruit). Then detect objects in images with YOLO.

**Materials in this repo:** [`9.1. Deep Learning (CNN).pdf`](../9.1.%20Deep%20Learning%20(CNN).pdf), `9.2. Lightweight CNN.pptx`, [`10.1. Object Detaction.pdf`](../10.1.%20Object%20Detaction.pdf), [`object_detection.ipynb`](../object_detection.ipynb).

**External resources:** Stanford CS231n (free lectures), the Ultralytics YOLO docs, `torchvision`.

**Check yourself**
1. 32×32×3 input, 5×5 filter, stride 1, padding 0 — what is the output size? (Answer: 28×28)
2. Why are CNNs more efficient than fully connected networks for images?
3. What is IoU, and what is NMS for?

---

## 7. Natural Language Processing (NLP)

**Why it matters:** ChatGPT, translators, chatbots and text analytics — NLP is the fastest-growing area of AI today.

**Key topics**

- **Text preprocessing:** tokenization, lowercasing, stop words, stemming and lemmatization.
- **Classical representations:** Bag of Words, TF-IDF, n-grams.

$$\text{TF-IDF}(t, d) = \text{TF}(t, d) \cdot \log\frac{N}{\text{DF}(t)}$$

- **Word embeddings:** Word2Vec (CBOW, Skip-gram), GloVe, FastText.
- **Sequence models:** RNN, LSTM, GRU, seq2seq.
- **Attention and the Transformer:** self-attention, multi-head attention, positional encoding.

$$\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

- **Subword tokenization:** BPE, WordPiece, Unigram, SentencePiece.
- **Pretrained models:** BERT (encoder), GPT (decoder), T5 (encoder-decoder); fine-tuning.
- **LLMs:** prompt engineering, RAG, fine-tuning with LoRA.

**Hands-on task:** do tweet sentiment analysis first with TF-IDF + logistic regression, then by fine-tuning BERT, and compare the results. Use the Hugging Face `transformers` library.

**Materials in this repo:** [`11.1. Deep Learning (RNN).pdf`](../11.1.%20Deep%20Learning%20(RNN).pdf), [`12. NLP Intro.pdf`](../12.%20NLP%20Intro.pdf), [`12.2. Tokenization_LLMs.pdf`](../12.2.%20Tokenization_LLMs.pdf), [`13. Transformers.pdf`](../13.%20Transformers.pdf), [`13.2. GPT2_Training_Lecture.pdf`](../13.2.%20GPT2_Training_Lecture.pdf), [`NLP codes/`](../NLP%20codes/), exam questions: [`Final_Exam_NLP_Transformer_EN.md`](../Final_Exam_NLP_Transformer_EN.md).

**External resources:** Stanford CS224n, the Hugging Face NLP Course (free), Jay Alammar — "The Illustrated Transformer", Karpathy — "Let's build GPT".

**Check yourself**
1. Why does the attention formula divide by $\sqrt{d_k}$?
2. What problem does LSTM solve compared to a plain RNN?
3. How do the training objectives of BERT and GPT differ?

---

## 8. Reinforcement Learning

**Why it matters:** an agent learns from rewards by interacting with an environment. Games (AlphaGo), robotics and tuning LLMs with RLHF are built on it.

**Key topics**

- **Core concepts:** agent, environment, state, action, reward, policy, Markov decision process (MDP).
- **Value functions:** $V(s)$, $Q(s,a)$, the Bellman equation, the discount factor $\gamma$.
- **Exploration vs exploitation:** $\varepsilon$-greedy.
- **Algorithms:** dynamic programming, Monte Carlo, TD learning, Q-learning, SARSA.

$$Q(s,a) \leftarrow Q(s,a) + \alpha\left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right]$$

- **Deep RL:** DQN, Policy Gradient (REINFORCE), Actor-Critic, PPO.
- **RLHF:** aligning LLMs with human preferences.

**Hands-on task:** write tabular Q-learning for Gymnasium's `FrozenLake`, then train a DQN on `CartPole` (with Stable-Baselines3).

**Resources:** Sutton and Barto — *Reinforcement Learning: An Introduction* (free), David Silver's RL course, the Hugging Face Deep RL Course, OpenAI Spinning Up.

**Check yourself**
1. Why is Q-learning an "off-policy" algorithm?
2. How do $\gamma = 0$ and $\gamma = 0.99$ change the agent's behaviour?
3. Why does an agent that only exploits perform poorly?

---

## 9. AI Model Optimization

**Why it matters:** a trained model can be large and slow. To run on a phone, in a browser or on a cheap server, it has to be made smaller and faster.

**Key topics**

- **Hyperparameter tuning:** Grid/Random Search, Bayesian optimization (Optuna).
- **Quantization:** FP32 → FP16/INT8/INT4; post-training quantization and quantization-aware training.
- **Pruning:** removing unimportant weights or channels.
- **Knowledge distillation:** transferring knowledge from a large "teacher" model to a small "student" model.
- **Efficient architectures:** MobileNet, EfficientNet, DistilBERT.
- **Faster training:** mixed precision, gradient accumulation, gradient checkpointing.
- **Inference:** ONNX, TensorRT, OpenVINO, TFLite, batching, `torch.compile`.
- **Profiling:** latency, throughput, memory.

**Hands-on task:** export the model from step 5 to ONNX, quantize it to INT8 and compare size, speed and accuracy in a table.

**Resources:** PyTorch Quantization docs, ONNX Runtime, Optuna, MIT 6.5940 "TinyML and Efficient Deep Learning".

**Check yourself**
1. How many times smaller does quantization make a model (FP32 → INT8)?
2. Why are "soft labels" useful in distillation?
3. What is the trade-off between latency and throughput?

---

## 10. Big Data and Distributed Computing

**Why it matters:** for when the data doesn't fit in one computer's memory, or the model is too large to train on one GPU.

**Key topics**

- **Concepts:** the 5 Vs (Volume, Velocity, Variety, Veracity, Value), batch vs stream processing.
- **Ecosystem:** Hadoop (HDFS, MapReduce), Apache Spark (PySpark, Spark MLlib), Kafka (streaming data), Dask, Ray.
- **Storage:** data lake vs data warehouse, the Parquet format, BigQuery, Snowflake.
- **Distributed training:** data parallelism (PyTorch DDP), model/tensor/pipeline parallelism, DeepSpeed, FSDP.
- **Data pipelines:** ETL/ELT, Airflow.

**Hands-on task:** analyze an open dataset of a few GB (e.g. NYC Taxi) with PySpark and compare the speed with pandas.

**Resources:** Databricks Community Edition (free), the book *Learning Spark*, PyTorch Distributed tutorials.

**Check yourself**
1. What do the map and reduce stages of MapReduce do?
2. Why is Spark faster than Hadoop MapReduce?
3. What is the difference between data parallelism and model parallelism?

---

## 11. Cloud and Deployment

**Why it matters:** a model in a notebook helps no one. It has to become a service that users can call.

**Key topics**

- **Saving models:** `pickle`/`joblib`, `torch.save`, ONNX, `safetensors`.
- **APIs:** a REST endpoint with FastAPI or Flask.
- **Containers:** Docker, Docker Compose; Kubernetes for scaling.
- **Cloud platforms:** AWS (SageMaker, EC2, S3), Google Cloud (Vertex AI), Azure ML; cheaper options — Hugging Face Spaces, Render, Railway.
- **Demo interfaces:** Streamlit, Gradio.
- **MLOps:** CI/CD (GitHub Actions), experiment tracking (MLflow, Weights & Biases), model registry, DVC.
- **Serverless and edge:** AWS Lambda, TFLite/Core ML on phones.

**A minimal FastAPI service**

```python
from fastapi import FastAPI
import joblib

app = FastAPI()
model = joblib.load("model.joblib")

@app.post("/predict")
def predict(features: list[float]):
    return {"prediction": int(model.predict([features])[0])}
```

**Hands-on task:** wrap the best model from step 4 in FastAPI, write a Dockerfile, deploy it to Hugging Face Spaces or Render, and build a demo with Gradio.

**Resources:** *Full Stack Deep Learning*, *Made With ML* (Goku Mohandas), DataTalksClub — *MLOps Zoomcamp* (free).

**Check yourself**
1. Why is it useful to package a model in a Docker container?
2. When do you use real-time vs batch inference?
3. What problem does MLflow solve?

---

## 12. Explainability and Ethics in AI

**Why it matters:** when a model makes important decisions such as refusing a loan or making a diagnosis, you must be able to explain why, and make sure it is fair.

**Key topics**

- **Explainable AI (XAI):** feature importance, permutation importance, SHAP, LIME, partial dependence plots, Grad-CAM for CNNs, attention visualization.
- **Fairness:** sources of bias in data, demographic parity, equalized odds, bias mitigation methods.
- **Privacy:** protecting personal data, differential privacy, federated learning.
- **Safety and robustness:** adversarial attacks, prompt injection, hallucinations.
- **Regulation:** the EU AI Act, GDPR, and local personal data laws (e.g. Uzbekistan's law on personal data).
- **Responsible practice:** model cards, datasheets for datasets, human-in-the-loop.

**Hands-on task:** apply SHAP to the model from step 4 and explain the 10 most important features. Compare the model's accuracy across gender or age groups to check for bias.

**Resources:** Christoph Molnar — *Interpretable Machine Learning* (free), the `shap` and `fairlearn` libraries, Google — Responsible AI Practices.

**Check yourself**
1. What is the difference between a global and a local explanation?
2. If you remove the "gender" column from the data, is the model free of bias? Why or why not?
3. What is an adversarial example?

---

## 13. Advanced Topics in AI

**Why it matters:** the field moves very fast; you need this to understand modern systems and to read research papers.

**Key topics**

- **Generative models:** autoencoders and VAEs, GANs, diffusion models (Stable Diffusion).
- **Large language models:** pretraining, instruction tuning, RLHF/DPO, scaling laws, context windows.
- **Parameter-efficient fine-tuning:** LoRA, QLoRA, adapters.
- **RAG and agents:** vector databases (FAISS, Chroma), embeddings, tool use, multi-agent systems.
- **Multimodal models:** CLIP, image+text, audio (Whisper).
- **Self-supervised and contrastive learning:** SimCLR, MAE.
- **Graph Neural Networks:** GCN, GAT.
- **Others:** meta-learning, few-shot/zero-shot, continual learning, causal inference.

**Hands-on task:** build a RAG system that answers questions about your own documents (e.g. the guides in this repo): split the text into chunks, embed them, store them in a vector database and return answers through an LLM.

**Resources:** arXiv and Papers with Code, the Hugging Face blog, Lilian Weng's blog, the papers "Attention Is All You Need" and "Denoising Diffusion Probabilistic Models".

**Check yourself**
1. How do the generator and discriminator compete in a GAN?
2. Why is LoRA cheaper than full fine-tuning?
3. How does RAG reduce hallucinations?

---

## 14. AI Model Monitoring and Maintenance

**Why it matters:** a deployed model "ages": real-world data changes over time and accuracy slowly drops.

**Key topics**

- **Types of drift:** data drift (the input distribution changes), concept drift (the relationship between $X$ and $y$ changes), label drift.
- **Drift measures:** PSI (Population Stability Index), KS test, KL divergence.
- **Monitoring metrics:** model quality (accuracy, F1), system metrics (latency, errors, resource use), business metrics.
- **Tools:** Evidently AI, Prometheus + Grafana, WhyLabs, Arize.
- **Retraining:** on a schedule, or automatically when drift is detected.
- **Safe releases:** A/B testing, shadow deployment, canary release, rollback.
- **Logging and versioning:** logging inputs/outputs, model and data versions.

**Hands-on task:** add an Evidently drift report to the service from step 11. Introduce an artificial shift into the test data and check that the alert fires.

**Resources:** Chip Huyen — *Designing Machine Learning Systems*, the Evidently AI docs, Google — "Rules of Machine Learning".

**Check yourself**
1. Explain the difference between data drift and concept drift with an example.
2. If the true labels arrive late, how can you still monitor the model?
3. What is shadow deployment?

---

## 15. Specializations in AI

**Why it matters:** nobody can know everything in depth. Once the foundation is solid, pick one direction and become an expert in it.

**Directions and roles**

| Direction / role | What they do | Key steps |
|---|---|---|
| Machine Learning Engineer | Takes models to production | 4, 5, 9, 11, 14 |
| Data Scientist | Draws business insights from data | 1, 3, 4, 12 |
| Computer Vision Engineer | Image/video analysis systems | 5, 6, 9 |
| NLP / LLM Engineer | Chatbots, RAG, LLM applications | 5, 7, 13 |
| MLOps Engineer | Infrastructure, CI/CD, monitoring | 10, 11, 14 |
| AI Research Scientist | Develops new methods, writes papers | 1, 5, 13 |
| Robotics / RL Engineer | Robots and autonomous systems | 6, 8 |
| AI Ethics / Governance | Safety, fairness, regulation | 12 |

**Applications by industry:** healthcare (imaging diagnostics), finance (fraud detection, credit scoring), agriculture (yield forecasting, satellite imagery), education, logistics, NLP for low-resource languages such as Uzbek.

**Portfolio and career**

- 3–5 complete projects on GitHub (data → model → deployment → README).
- Take part in Kaggle competitions.
- Write about what you learn on a blog or LinkedIn.
- Contribute to open-source projects (Hugging Face, scikit-learn).
- Read at least one research paper a week.
- Certifications: TensorFlow Developer, AWS ML Specialty, Google Professional ML Engineer.

**Capstone project idea:** a complete system for Uzbek-language text — data collection, tokenization, fine-tuning a model, deploying it as an API, monitoring, and explanations with SHAP. This one project touches almost all 15 steps.

---

## Sample plan (first 6 months)

| Month | Steps | Outcome |
|---|---|---|
| 1 | 1, 2 | Gradient descent in NumPy, EDA with pandas |
| 2 | 2, 3 | Titanic: a complete preprocessing pipeline |
| 3 | 4 | A project comparing 5 classical models |
| 4 | 4, 5 | MLP in NumPy and PyTorch, MNIST 97%+ |
| 5 | 6 | Transfer learning + YOLO project |
| 6 | 7 | Sentiment analysis: TF-IDF vs BERT |

After that, choose from steps 8–15 based on your direction: for example 9 → 10 → 11 → 14 for MLOps, or 7 → 13 → 11 → 12 for an LLM engineer.
