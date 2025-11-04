"""FastAPI web UI to run the ShuffleNet (numpy or torch) and display results.

Endpoints:
- GET / -> form to enter seed and choose backend (numpy/torch)
- POST /shuffle -> returns rendered HTML with shuffled deck
"""
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from typing import List

from shuffle_nn.model import shuffle_deck as shuffle_deck_numpy
try:
    from shuffle_nn.torch_model import shuffle_deck_torch
except Exception:
    shuffle_deck_torch = None

app = FastAPI()
app.mount("/static", StaticFiles(directory="./web/static"), name="static")
templates = Jinja2Templates(directory="./web/templates")


def make_standard_deck() -> List[str]:
    suits = ["♠", "♥", "♦", "♣"]
    ranks = ["A"] + [str(i) for i in range(2, 11)] + ["J", "Q", "K"]
    return [r + s for s in suits for r in ranks]


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/shuffle", response_class=HTMLResponse)
def shuffle(request: Request, seed: int = Form(...), backend: str = Form("numpy")):
    deck = make_standard_deck()
    if backend == "torch":
        if shuffle_deck_torch is None:
            return templates.TemplateResponse("error.html", {"request": request, "message": "PyTorch not available in the environment. Install torch to use the 'torch' backend."})
        shuffled, perm = shuffle_deck_torch(deck, seed=seed)
    else:
        shuffled, perm = shuffle_deck_numpy(deck, seed=seed)

    return templates.TemplateResponse("result.html", {"request": request, "seed": seed, "deck": shuffled, "perm": perm, "backend": backend})
