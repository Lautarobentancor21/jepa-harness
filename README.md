# jepa-harness

Hybrid (text + vision) JEPA-based agent harness built on Gemma 4.

A lightweight latent world model learns `(state, action) -> next state` dynamics in
embedding space, and the agent plans by scoring candidate actions on cosine similarity
between predicted outcomes and a goal embedding.

## Layout

```
src/jepa_harness/   # package
  encoder.py        # Gemma 4 E4B multimodal embeddings (mockable for CPU tests)
  predictor.py      # JEPA latent predictor + EMA target
  envs.py           # hybrid text+image episode environments
  planner.py        # goal-similarity planning
tests/              # pytest suite (runs locally, no CUDA required)
```

## Development

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
.venv\Scripts\pip install -e .
.venv\Scripts\pytest
```

## End-to-end demo (CPU, reproducible)

```bash
.venv\Scripts\python -m jepa_harness.demo --image final_frame.png
```

Trains the JEPA world model self-supervised on grid-world transitions, then the
planner navigates to the goal scoring candidate actions by cosine similarity
between the predicted next-state embedding and the goal embedding. Fixed seeds,
no GPU, no downloads.

## Running the real Gemma 4 encoder (RTX 3090 machine)

```python
from jepa_harness.encoder import Gemma4Encoder

encoder = Gemma4Encoder(model_id="google/gemma-4-E4B-it",
                        load_in_8bit=True)  # ~8GB VRAM
emb = encoder.encode_text("agent at 2,3; goal at 4,0")
```

Training and heavy inference run on a separate machine with an RTX 3090 (24GB).
See `odd/tasks/jepa-hybrid-harness.md` for the full spec and task log.
