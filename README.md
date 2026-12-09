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
.venv\Scripts\pytest
```

Training and heavy inference run on a separate machine with an RTX 3090 (24GB).
See `odd/tasks/jepa-hybrid-harness.md` for the full spec and task log.
