# Hybrid JEPA Harness (Gemma 4)

Objective: build a hybrid (text + vision) JEPA-based agent harness using Gemma 4 as
multimodal encoder, a lightweight latent predictor, and goal-similarity planning.

- Branch: `feature/jepa-hybrid-harness`
- Delivery strategy: `ask-on-risk` (default)
- Test runner: `pytest` (dev runs on Windows laptop w/o CUDA; GPU runs on RTX 3090 24GB)

## Specs

S1. User request (verbatim): "quiero empezar a armarlo. hibrido" — a hybrid harness
    combining text and visual observations, based on the previously verified research
    material (Gemma 4, JEPA papers, Gemma4-Visual-Agent pattern). Assumption (user
    confirmed): "hibrido" = the agent handles both text state and image/frame
    observations in a shared latent space.

S2. Hardware (verbatim): "tengo una rtx 3090 de 24gb" — training and heavy inference
    run on a remote machine with an RTX 3090 (24GB VRAM) reached by SSH. Development
    happens locally on a Windows laptop with Intel Iris Xe (no NVIDIA GPU). Constraint:
    everything testable without CUDA must run locally (mock/tiny models); the 3090 runs
    encoder inference and JEPA training.

S3. Architecture constraints from verified research:
    - Gemma 4 E4B quantized (8-bit) as multimodal state encoder (text + image), Apache 2.0.
    - Separate frozen action encoder (Agentic-JEPA: shared encoder collapses).
    - Lightweight transformer predictor: [state_emb; action_emb] -> predicted next-state emb.
    - EMA target encoder / regularization to prevent representation collapse.
    - Planning: k=1, cosine similarity between predicted outcome and goal embedding.
    - Known limits to design around: 0% OOD success in Agentic-JEPA; k-step lookahead
      degrades (100% -> 40% at k=3) from compounding error.

S4. Acceptance: an end-to-end demo where the agent observes hybrid episodes
    (text + image), plans actions via the latent world model, and the run is
    reproducible from this document.

## Tasks

| ID | Specs | Route | Status | Commit |
|----|-------|-------|--------|--------|
| T1 | S1 | inline | done | eb8ee7b, 8328e0c |
| T2 | S1,S2 | inline | done | - |
| T3 | S1,S2 | inline | done | 984969e |
| T4 | S1 | inline | done | ffe6f3a |
| T5 | S1 | inline | done | 3e2c61f |
| T6 | S1,S4 | inline | done | 7e05844 |
| T7 | S1 | inline | done | fa36d07 |
| T8 | S1 | inline | done | 060e79e |
| T9 | S1 | inline | done | ec73f0d |

Task descriptions:
- T1: repository skeleton — package layout, requirements, pytest config, README.
- T2: encoder module — Gemma 4 E4B embedding extraction (text + image) with a
      mock-encoder interface so all unit tests run locally without CUDA.
- T3: JEPA predictor — small transformer predictor, EMA target, self-supervised
      training loop over (state, action) -> next-state embeddings.
- T4: hybrid environment — episode generator with text + image observations and
      trajectory collection.
- T5: planner — k=1 goal-similarity action selection + evaluation metrics
      (success rate, planning efficiency).
- T6: demo + documentation — end-to-end run script and README walkthrough.
- T7: session log — append-only JSONL log of every planner decision
      (observation, candidates, scores, chosen action) with replay, adapted
      from the DeepSeek Harness principle "model-visible means logged".
- T8: capability seams doc — formalize the Encoder as a capability seam
      (Service Definition / Service Provider / Consumer), dsh-style.
- T9: benchmark — benchmarks/ runner measuring success rate, steps and
      planning efficiency across seeds and grid sizes, with BENCHMARK.md.

## Log

L1. 2026-12-09 — User original request (verbatim): "investiga todo lo que te pase ,
    links info todo, para luego poder armar ese harness JEPA" then "quiero empezar a
    armarlo. hibrido" then "tengo una rtx 3090 de 24gb". Investigation was completed
    and saved (memory id 143). Feature document created; implementation authorized.
L2. 2026-12-09 — CPU-side milestone complete: T1-T6 all done (39 tests passing).
    Demo reports success_rate 1.00, planning_efficiency 1.00, with prediction
    scores rising monotonically toward the goal (0.946 -> 0.999). Next phase:
    run the real Gemma 4 E4B encoder on the RTX 3090 (SSH host not yet provided).
L3. 2026-12-09 — User request (verbatim): "robale esa parte" — adopt the three
    DeepSeek Harness practices identified in the comparison: durable decision
    log, capability-seam documentation, and a separate benchmark document.
    Added tasks T7-T9.
L4. 2026-12-09 — T9 benchmark found two data-quality bugs and one design
    boundary. Fixed: (1) greedy collection oscillated on reachable layouts
    (grid 4 seed 2) — replaced with BFS paths; (2) collector recorded only
    the policy's action per state, so the planner extrapolated unseen
    (state, action) pairs — added peek_step + explore_all_actions.
    Characterized (documented in BENCHMARK.md): k=1 goal-similarity planning
    fails on layouts requiring detours — one-step similarity prefers states
    that look like the goal over states that progress toward it. Future work:
    value-guided planning, H-JEPA hierarchy, real Gemma 4 embeddings.
