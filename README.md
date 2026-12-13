# AdaBelief Optimizer: Implementation and Experiments

An advanced optimization course project from my MSc. It re-implements the update step of the **AdaBelief** optimizer ([Zhuang et al., NeurIPS 2020](https://arxiv.org/abs/2010.07468)) and tests it on a toy problem and on CIFAR-10.

AdaBelief works like Adam, but it scales the step by the EMA of the *difference between the gradient and its running mean*, (g_t − m_t)², rather than by the EMA of g_t². This means it takes large steps when the gradient matches its "belief" (the mean) and small steps when it deviates from it.

## Files

| File | Description |
|---|---|
| `AdaBeliefMinimization.py` | AdaBelief in plain NumPy, minimizing f(x₁, x₂) = x₁² + x₂² and plotting the optimization path |
| `AdaBeliefOptimizerTorch.py` | My hand-written `step()` for a PyTorch `Optimizer` subclass, with commented equations |
| `Experiments.ipynb` | Training ResNet on CIFAR-10 with the AdaBelief optimizer (Colab, T4 GPU), using the training code from the [official repo](https://github.com/juntang-zhuang/Adabelief-Optimizer) |

## Toy problem

![AdaBelief's path from a starting point to the minimum of x₁² + x₂²](toy_optimization_path.png)

## Results (CIFAR-10, ResNet)

The training runs reached a best test accuracy of **86.7%–88.05% within about 20 epochs**.

![Train and test accuracy per epoch for the best run](cifar10_accuracy.png)

 They were cut short because of the time limits on Colab, out of the 200 epochs in the paper.

## Running

```bash
pip install numpy matplotlib          # toy example
python AdaBeliefMinimization.py
```

To run the notebook, open it in Colab with a GPU runtime. The comments are in Turkish.
