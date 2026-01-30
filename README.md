\
#Systems4GenAI

\

##L4
### Big picture 

> **Models got too big for one GPU. So we had to teach many GPUs how to work together without wasting time talking to each other.**

That’s it. Everything else is details.

---

## 1. Why do we even need distributed training?

Early models were small. One GPU was enough.

Now:

* GPT-3 needs **terabytes** of memory
* One GPU has **40–80 GB**
* **Doesn’t fit → crashes**

So we must **split the work across many GPUs**.

Two problems:

1. **Computation** (doing the math)
2. **Communication** (GPUs talking to each other)

This lecture is mostly about **communication efficiency**.

---

## 2. Refresher: How training works (very simple)

Training loop:

1. Model makes a guess (forward pass)
2. We check how wrong it is (loss)
3. We compute how to fix it (gradients)
4. We update weights (backward pass)

This repeats **millions of times**.

---

## 3. First idea: Data Parallelism (DP)

### What DP means

* Every GPU has a **full copy of the model**
* Each GPU gets **different data**
* GPUs compute gradients **independently**
* Then they **average gradients**

Think:

> “Everyone does homework separately, then we average answers.”

### Two ways to average gradients

---

### A. Parameter Server (old, bad idea)

* One machine collects gradients
* Everyone sends updates to it

Problem:

* That server becomes a **traffic jam**
* Single point of failure

---

### B. AllReduce (modern, good idea)

* **No boss**
* Every GPU talks to others
* Everyone ends with the same averaged gradient

Key idea:

> Every worker is *also* the parameter server

This is what **NCCL, PyTorch DDP, DeepSpeed** use.

---

## 4. Ring AllReduce (the important part)

Instead of everyone yelling at once, GPUs:

* Stand in a **circle**
* Pass pieces of data around

Two phases:

### Phase 1: Reduce-Scatter

* Split gradient into chunks
* Pass chunks around
* Add them up as they move
* Each GPU keeps **one summed chunk**

### Phase 2: All-Gather

* Pass chunks again
* Everyone collects all chunks
* Now every GPU has full gradient

Key result:

* Communication cost ≈ **2N(P−1)/P**
* Scales **well** as GPUs increase

That’s why this works in practice.

---

## 5. The big assumption (and its failure)

**Data Parallelism assumes:**

> The *entire model* fits on one GPU

But modern models don’t fit.

So what now?

---

## 6. Model Parallelism (when model is too big)

### A. Pipeline Parallelism

* Split **layers** across GPUs
* GPU 1: layers 1–5
* GPU 2: layers 6–10

Like an assembly line.

Problem:

* GPUs can sit idle (pipeline bubbles)

---

### B. Tensor Parallelism (the core idea)

* Split **inside a layer**
* Example: split a big matrix multiply across GPUs

Instead of:

```
Y = X × W
```

We do:

```
GPU1: X × W1
GPU2: X × W2
```

Then combine results.

This is used heavily in:

* Transformers
* MLPs
* Attention blocks

---

## 7. Tensor Parallelism in Transformers (why it’s tricky)

Transformers have:

* Self-attention
* Big matrix multiplies
* Many synchronization points

Goal:

> Reduce how often GPUs need to talk

They:

* Carefully place **AllReduce**
* Avoid unnecessary sync
* Use NCCL collectives

Communication is the bottleneck, not math.

