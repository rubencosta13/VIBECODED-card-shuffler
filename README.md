# Deck-shuffling neural network (demo)

This small demo shows a tiny, numpy-based neural-style model that produces a
deterministic shuffle for a deck given a seed. It's intended as a simple,
runnable starting point you can replace with PyTorch/JAX or extend with
training to learn specific shuffle distributions.

Files added
- `shuffle_nn/model.py` — lightweight ShuffleNet and `shuffle_deck` helper.
- `scripts/demo.py` — example that prints shuffled decks for several seeds.
- `requirements.txt` — numpy dependency.

How it works (brief)
- Each card has a small random embedding.
- A noise vector (from a seed) is concatenated to every card embedding.
- A small MLP computes a scalar score per card.
- Sorting cards by that score gives a permutation (shuffle).


Run the demo (numpy)

1. Install minimal requirements:

```bash
python3 -m pip install -r requirements.txt
```

2. Run the numpy demo:

```bash
python3 scripts/demo.py
```

Web UI (FastAPI)

1. Install dependencies (note: `torch` can be large; pick an appropriate wheel):

```bash
python3 -m pip install -r requirements.txt
```

2. Run the FastAPI app with uvicorn from the workspace root:

```bash
# from project root
uvicorn web.app:app --reload --host 0.0.0.0 --port 8000
```

3. Open your browser to http://localhost:8000 and use the form. Choose the "torch" backend only if you have `torch` installed.

PyTorch implementation

The PyTorch-based implementation lives in `shuffle_nn/torch_model.py`. It mirrors the numpy MLP but uses `nn.Module` so weights can be trained. The web UI will show an error if you pick the torch backend and `torch` is not installed.


Next steps / ideas
- Replace numpy with PyTorch and make weights trainable.
- Use Gumbel-Sinkhorn for differentiable sampling of permutations.
- Train the model to mimic a desired shuffle distribution or to de-bias a
  given shuffler.
