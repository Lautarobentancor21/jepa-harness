# Capability seams

Adapted from the DeepSeek Harness architecture. A **seam** is a swappable
capability with three roles: a **Service Definition** declaring the interface,
a **Service Provider** implementing it, and a **Consumer** using it. A package
may combine roles, but one role alone is not a seam; adding a capability means
designing all three.

## The `Encoder` seam

The observation encoder is the harness's first seam: it is what makes the
world model provider-agnostic.

| Role | What | Where |
|---|---|---|
| Service Definition | `jepa_harness.encoder.Encoder` protocol: `encode(obs)`, `encode_text(text)`, `encode_image(image)`, `dim` attribute | `src/jepa_harness/encoder.py` |
| Service Providers | `MockEncoder` (deterministic hash, CPU tests), `Gemma4Encoder` (Gemma 4 E4B, CUDA), any future provider | `src/jepa_harness/encoder.py` |
| Consumers | `TrajectoryCollector.to_training_batch()` (training data), the planner loop (state/goal embeddings) | `src/jepa_harness/envs.py`, `src/jepa_harness/demo.py` |

### Contract every provider must honor

1. `encode_text(str) -> torch.Tensor` of shape `(dim,)`, dtype float32.
2. `encode_image(PIL.Image.Image) -> torch.Tensor` of the same shape and dtype.
3. Unit-normalized output (norm 1.0), so cosine similarity behaves.
4. Deterministic for identical input (the planner replays decisions from the
   session log; nondeterministic encoders break replay).
5. Unsupported observation types raise `TypeError`.

### Swapping providers

Because consumers depend only on the protocol, pointing the harness at the
real Gemma 4 encoder on the RTX 3090 machine is a provider swap — no consumer
changes. This is the seam we exercise in the GPU phase.

## The `WorldModel` seam

| Role | What |
|---|---|
| Service Definition | Protocol: `predict_next(state_emb, action_emb)`, `goal_embedding(state_emb)`, `loss(states, actions, next_states)`, `update_target(momentum)` |
| Service Provider | `JEPAWorldModel` (predictor transformer + EMA target) |
| Consumers | `LatentPlanner` (planning), `evaluate_policy` (goal embeddings) |

## The `SessionLog` seam

| Role | What |
|---|---|
| Service Definition | `SessionLog.append_decision(step, observation, candidates, scores, chosen)`, `read()`, `replay_trajectory()` |
| Service Provider | JSONL append-only file |
| Consumers | `evaluate_policy` (logs every planner decision), any future analysis tool |

Principle inherited from dsh: **model-visible means logged** — anything a
decision depended on must be reconstructable from the log.
