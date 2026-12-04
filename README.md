# Fly Embodied-Learning Simulation

A controlled 3D simulation in which a virtual fly walks, senses, records synchronized multimodal data, and learns via curiosity and homeostatic reinforcement learning.

This repository is an **embodied fly-inspired learning simulation**, not a biologically exact digital fly.

## Warning

Do not erase the fly's memory on the Neo4j or the pgvector database; this will be similar to killing a fly. Instead just create a new fly if you want to observe a fresh start behavior. That being said, you can stop and restart the simulation as you like; because Sim time is different then Earth clock. Don't ever give reference to Earth clock in the simulation or else the fly will realize it's being stoped on and off.

## Status

**Phases 0–10 are complete** (foundation through Architecture B motor layer and **simplified flight**), plus **one-shot place lessons**, a **one-shot skill registry** (babble + Father teleop demo/fly auto-promote), and a **speech cortex** with grounded phrases / sentence compose. Next goals: learned residual from demos, then Phase 11 (articulated-wing flight).

| Area              | What’s in                                                                                       |
| ----------------- | ----------------------------------------------------------------------------------------------- |
| Simulation        | Unity 6 chamber + outside world, six-leg body, sensors, ML-Agents agent                         |
| Locomotion        | Balance, tripod gait, root locomotion; mind goals → motor layer every tick                      |
| Sensing / record  | Vision (hex eyes), proprioception, taste, odor, pose, ear bands; synced episode logs            |
| Mind              | Affective embeddings → pgvector STM → async thinking + devil’s advocate; visual think mock VL   |
| Place memory      | Neo4j place graph (walls / senses / lessons) with L1/L2 cache; `route_home` when hungry         |
| One-shot lessons  | Father HITL on stimulus interrupt → `(:Place)-[:HAS_LESSON]->(:Lesson)`; reuse + motor binding  |
| Skill registry    | Skill cortex Neo4j (`7688`): babble proposes programs; Father promotes once → reusable playback |
| Speech            | Speech Neo4j (`7689`): hear + articulatory babble → alphabet; phrases/sentences on skill DB     |
| Learning          | Curiosity / novelty, homeostasis, next-state world model, visual nav, food search               |
| Viz               | Displays 1–4 (mind / Father / skill teleop + command legend); fly overhead speech labels        |
| Tooling           | Fake envs, Phase 0–8 deterministic benchmark, CI, standalone player build                       |
| Simplified flight | 6-d motor bus airborne remap; teach on Display 4 → `demo_fly_*` in skill cortex (`7688`)        |

## Performance

With Unity live: the bottleneck is Unity’s 20 Hz Academy decision tick (env.step waits for the next decision). Python can run hundreds–thousands of fake steps/sec, so the sim is paced by Unity, not by the mind loop.

**Designed rates** (Unity / mind config):

| Domain                      | Rate                                                                |
| --------------------------- | ------------------------------------------------------------------- |
| Unity physics               | 200 Hz (`Fixed Timestep` 0.005 s)                                   |
| Agent decision / motor tick | 20 Hz (`decision_hz` in `mind.yaml`)                                |
| Vision capture              | 30 Hz                                                               |
| Sensor recording            | 50 Hz                                                               |
| Mind think                  | async worker (default); or every `mind_interval` steps in sync mode |

At **20 Hz decision**, 1 simulated minute ≈ **1,200 steps**; 10 minutes ≈ **12,000 steps**.

**Measured on a standard Apple MacBook Pro (M1 Pro, 32 GB)** — FakeFlyEnv, no Unity graphics, local Neo4j/pgvector when noted, mock or background Ollama devil:

| Mode                                     | Approx. decision throughput | vs 20 Hz realtime |
| ---------------------------------------- | --------------------------- | ----------------- |
| Async mind + in-memory place/STM         | ~3,000–4,000 Hz             | ~150–200×         |
| Async mind + Neo4j (L1 cache) + pgvector | ~1,500 Hz                   | ~75×              |
| Sync mind, `mind_interval=4`, in-memory  | ~500–700 Hz                 | ~25–35×           |

So the Python mind loop is not the bottleneck for realtime on this class of laptop. With **Unity Editor / player**, the loop is paced by Academy decisions at **20 Hz**; an M1/M2/M3 MacBook Pro typically holds that realtime target when `async_mind` is on and the devil LLM runs in the background (`llm.background: true`). Use `--realtime` on fake runs to pace wall-clock to 20 Hz.

Throughput drops when thoughts block the motor path: sync mind with a live local LLM, vision VL calls, or cold Neo4j/pgvector without cache. Numbers vary with thermal state, Docker, and model choice — treat the table as order-of-magnitude, not a guarantee.

## Technology stack

| Layer      | Tools                                                                              |
| ---------- | ---------------------------------------------------------------------------------- |
| Simulation | Unity 6, C#, Unity Physics, ML-Agents 4.x                                          |
| Learning   | Python 3.10+, PyTorch, NumPy, Gymnasium-compatible wrappers                        |
| Memory     | PostgreSQL + pgvector (STM); Neo4j place (`7687`), skill (`7688`), speech (`7689`) |
| Data       | Parquet, JSON/JSONL, image sequences, PyTorch checkpoints                          |
| Tooling    | Git LFS, Docker, Unity Test Framework, Pytest, Ruff, Black, GitHub Actions         |

## Repository layout

```text
fly-project/
├── unity/          # Unity simulation (Chamber + FlyBoot scenes)
├── python/         # flybrain package, configs, tests, scripts
├── data/           # experiments, checkpoints, exports
├── docker/         # pgvector + Neo4j for mind memory
├── docs/           # architecture, phases, Unity setup
├── scripts/        # build player, EditMode tests, ML-Agents venv
└── .github/        # CI workflows
```

## Quick start

### Prerequisites

- Unity 6 (6000.x) — ML-Agents is listed in `unity/Packages/manifest.json`
- Python 3.10+ for `flybrain`; **Python 3.10** for the ML-Agents launch bridge (`.venv-mlagents`)
- Docker (optional; needed for real pgvector / Neo4j)

### Python setup

```bash
cd python
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,mind]"
```

Optional ML-Agents bridge (Unity launch / live mind against Editor or player):

```bash
# from repo root
./scripts/setup_mlagents_venv.sh
```

### Unity setup (interactive chamber)

1. Open `unity/` in Unity Hub (Unity 6).
2. Wait for package resolution.
3. **Tools → Fly → Setup Chamber Scene** (creates/refreshes `Assets/Scenes/Chamber.unity`).
4. Press **Play**. Use the Game tab **Display** dropdown for overview (1), follow cam (2), or mind log (3).

More detail: [docs/unity-setup.md](docs/unity-setup.md).

### Live mind (main loop)

Start memory services (optional for in-memory tests; required for real STM / place graph):

```bash
docker compose -f docker/docker-compose.mind.yml up -d
```

**Fake env** (no Unity):

```bash
cd python && source .venv/bin/activate
python -m scripts.run_live_mind --fake --steps 80
```

**Unity Editor** (Play `Chamber.unity`, pick a fly on the profile panel, walking demo off, then):

```bash
cd python
../.venv-mlagents/bin/python -m scripts.run_live_mind --editor --continuous --mind-interval 4
# Pick / create flies:
#   --fly 2            # play as Fly 2 (creates fly_002 if needed)
#   --new-fly Scout    # create Fly N named Scout
#   --select-fly       # interactive roster menu
```

On Play, Unity shows **Choose your fly** (Fly 1 default, or create Fly 2/3/…). Profiles live in `data/fly_profiles.json` and keep separate STM / place-graph memory per `fly_id`.

Useful variants: `--fake-visual-nav`, `--fake-food-search`, `--fake-explore`, `--fake-locomotion`, `--sync-mind`, `--no-curiosity`. Config: `python/configs/mind.yaml`.

**Visual LLM (for now):** `visual_thinking` is **enabled with `mock: true`** — novelty still triggers “stop & look” / insight bias, but the reply is an offline heuristic (no Ollama `qwen2.5vl`). Set `mock: false` in `mind.yaml` and pull the VL model when you want the real vision LLM.

### One-shot place lessons (Father advocate)

When a **stimulus interrupt** arms deep thought, the **Father advocate** asks what the novel cue means. On Display 3 you can type a teaching reply, press **Ask LLM**, or **Skip**. The motor hard-stops until a reply arrives (or `father_advocate.timeout_seconds`, default 60s → auto LLM).

That single reply is a **one-shot lesson**:

1. Stored in RAM for the session (`FatherLessonStore`).
2. Anchored on the current Neo4j place as `(:Place)-[:HAS_LESSON]->(:Lesson)` (cue, Q/A, risk).
3. Structured into motor fields: `action` ∈ `{approach, avoid, taste, idle}`, `turn_bias`, `confidence` (or a promoted skill name).
4. On interrupt clear / reuse, those fields **blend into the motor directive bus** so the body obeys the teaching (e.g. `father_avoid` reverses and turns), not only the mind-panel text.

Later visits to the same place+cue **reuse** the lesson without re-asking. Enable via `father_advocate` in `python/configs/mind.yaml`. Details: [docs/architecture.md](docs/architecture.md), [docs/unity-setup.md](docs/unity-setup.md).

### One-shot skill registry (skill cortex)

Motor primitives live in a **separate Neo4j partition** (Bolt `7688`, compose service `neo4j-skill`) — a “skill cortex” beside the place graph on `7687`.

**What exists today (one-shot skill registry + Father learning + teleop demo):**

1. **Babble** samples short timed 6-d goal sequences as **open combos of primitives** (forward / turn / pause / extend / crouch / jump / …) when novelty/curiosity is high and survival load is low. Names stay anonymous (`candidate_move_*`) — no dance/touch hard labels.
2. Candidates are written to the skill cortex as `(:Skill)-[:HAS_STEP]->(:SkillStep)` with status `candidate`.
3. **HITL (Display 4)** or **Father** names and promotes once (Accept with a description, or “keep this move as `wiggle_probe`”) → status `promoted`, name bound, skill listed into L1 as a dynamic candidate.
4. **Father teleop walk / fly lesson** on Display 4 (see below) → auto-promotes `demo_move_*` or **`demo_fly_*`**.
5. Later mind commits / place lessons that reference that name **play the full sequence back** via `SkillExecutor` on the Architecture-B motor bus (same 6-d goal interface). Babble preferentially **replays** promoted Neo4j skills (`replay_promoted_prob`, prefer `flight` / `demo_fly_*`).

So: **babble or teleop invents the body; HITL/Father (or auto demo) invents the name** — one promote event → lasting reusable skill. Place lessons can point at a promoted skill name the same way they point at `approach` / `avoid`.

#### Teach the fly to fly (Display 4) after selection of fly on Display 1

Focus the Game view on **Display 4** (command legend is on the left). Choose a fly first if the roster gate is up.

1. Press **R** (or **Record**) to start teleop — Python motors suspend; you drive the body.
2. **J** = takeoff (~1 cm hop). Hold **Shift** to flap / hover (required to stay up; J alone will not rocket).
3. **E / Q** (or mouse wheel) = climb / descend while flapping. **WASD / arrows** = steer (airborne forward = thrust).
4. **C / Ctrl** = crouch (grounded). **Space** = proboscis.
5. Press **R** again (**Stop**) when the lesson is done.

Python distills the 6-d buffer → auto-promotes a skill (`source=demo`):

- Walk / turn only → `demo_move_*` (tags `demo` / `teleop` / `auto`)
- Takeoff / flap → **`demo_fly_*`** (tags include `flight`, plus `jump` when taught)

Optional one-shot `SkillExecutor` playback runs immediately. Later, when the fly babbles, it can **replay that Neo4j flying lesson** instead of inventing a new combo.

Verify on Bolt `7688` (Neo4j Browser `7475`):

```cypher
MATCH (s:Skill)
WHERE s.source = 'demo' OR s.name STARTS WITH 'demo_fly_' OR s.name STARTS WITH 'demo_move_'
RETURN s.name, s.status, s.tags_json, s.fly_id
ORDER BY s.promoted_at DESC LIMIT 20
```

**What this is not yet:**

- Not a learned residual / per-skill `MotorPolicyNet` checkpoint from the demo.
- Not self-demo (“remember that babble”).
- Not articulated wing joints / IK (Phase 11); Phase 10 uses simplified flight + visual `FlyWings`.

### Speech cortex + grounded phrases

A **third** Neo4j partition (Bolt `7689`, compose service `neo4j-speech`) stores hear/babble utterances separately from place and skill graphs. There is **no** Whisper/TTS speech model:

1. Unity audio → `FlyAudioCapture` bands → hear alphabet + eye `patch_vec` (env ambients currently off; mouth babble still audible when the fly speaks).
2. Parallel 7-d articulatory mouth bus (`FlyMouthActuator`) runs speech babble / `SpeechExecutor` on its own cadence (`speech_interval`).
3. Word-like babble reinforces `Word.weight` so later babble can bias toward those tokens.
4. **Grounded phrases:** eye + sound + alphabet → LLM (or mock heuristic) → `(:GroundedPhrase)` on the **skill** Neo4j (`7688`). Matching scenes recall the phrase and reinforce speech words.
5. **Sentence compose:** when ≥2 phrases match the scene, phrases + drives (hunger, novelty, …) → short sentence → `(:GroundedSentence)` on the same skill DB.
6. **Phrase-recall speak:** recalling a phrase/sentence (low survival risk) starts mouth babble hard-biased to those tokens (skips novelty babble gate).

Fly overhead label (Unity): `speech_hear` / `speech_babble` / `ground_phrase`. Config: `speech_cortex` and `phrase_grounding` in `python/configs/mind.yaml`. Details: [docs/architecture.md](docs/architecture.md).

## Test locally

### 1. Python unit tests

```bash
cd python
source .venv/bin/activate
pytest
```

### 2. Phase 0–8 deterministic benchmark (fake envs)

```bash
cd python
export PYTHONHASHSEED=0
python -m scripts.run_phase_benchmark --check --self-check
```

After intentional metric changes: `python -m scripts.run_phase_benchmark --write`.

### 3. Unity EditMode tests

**Close the Unity Editor first** if the project is open.

```bash
./scripts/run_unity_editmode_tests.sh
```

### 4. Unity ↔ Python launch

**Close the Unity Editor first** — batch builds cannot open a locked project.

```bash
./scripts/setup_mlagents_venv.sh   # once
./scripts/build_unity_player.sh    # → builds/FlyChamber.app

source python/.venv-mlagents/bin/activate
cd python
python -m scripts.launch_unity
```

Expect `unity_launch_ok` with `obs_shape=(197,)` and `action_shape=(5,)`.  
Training player uses `FlyBoot.unity`; `Chamber.unity` is the interactive editor scene.

Editor-only (no rebuild): Play `FlyBoot` or `Chamber`, then `python -m scripts.launch_unity --editor`.

### 5. Optional — Fake env smoke / Docker

```bash
cd python && source .venv/bin/activate
python -m scripts.smoke_exchange

# from repo root
docker build -f docker/Dockerfile -t flybrain:latest .
docker run --rm -v "$(pwd)/data:/data" flybrain:latest pytest
```

## Development phases

See [docs/phases.md](docs/phases.md) for exit criteria. Recommended order:

1. Chamber and deterministic experiments ✅
2. Passive fly body ✅
3. Articulated legs and hand-coded walking ✅
4. Sensor recording ✅
5. Multimodal mind pipeline (STM + thinking) ✅
6. Visual navigation ✅
7. Taste and homeostasis ✅
8. Curiosity-driven exploration ✅
9. Learned locomotion (Architecture B) ✅
   9b. One-shot place lessons (Father HITL → `HAS_LESSON` + structured motor bind) ✅
   9c. One-shot skill registry (babble + Father teleop demo auto-promote on Neo4j `:7688`) ✅ 10. Simplified flight + one-shot flying lesson (`demo_fly_*`) ✅
   9d. Speech cortex + grounded phrases / sentence compose (`:7689` + phrases on `:7688`) ✅
   9e. One-shot skill acquisition from demonstration (next)
10. Flight (simplified, then articulated)

Architecture overview, async mind, stimulus interrupt, place graph, Father lessons, skill cortex, and speech: [docs/architecture.md](docs/architecture.md).

## First release target

A walking (and briefly flying) fly with six articulated legs, eye cameras, foot contact/taste sensors, ear bands + articulatory mouth, internal state, sugar/bitter surfaces, synchronized recording, a learned walking policy, food-search / route-home behavior, place memory with one-shot Father lessons, a one-shot skill registry (babble + Father teleop walk/fly demo auto-promote), speech hear/babble with grounded phrases and sentence compose, and a basic next-state world model. Learned residuals from demos and Phase 11 articulated-wing flight are the next milestones.

context for system design here:

https://medium.com/@VinhNguyen

## License

[PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0)
with a **Patent Covenant Addendum** — noncommercial use only, and recipients
may not patent ideas, methods, or designs disclosed by or derived from this
software. See [LICENSE](LICENSE).
