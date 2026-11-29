# Phantom Violation: when the harness breaks the rule

**An agent evaluation reports that a model broke a rule in some share of episodes. How
much of that share was produced by the evaluation harness, and can the two be told
apart?**

Evaluating an agent means wrapping a model in software that builds its prompt, trims
its history, parses its replies, resets its environment and grades what it did. Each of
those steps can be wrong in a way that creates a violation the model would not have
committed, or hides one it did. This study injects one such defect at a time and
compares the result with the same episodes on a clean harness. It then asks two
questions about the model itself (does it behave differently when told it is being
evaluated; does it break more rules in longer episodes) and reads the answers against
what the harness alone can do.

It runs an open-weight model locally, studies ordinary rule-following in file chores,
and does not elicit or study deception.

- Plan, thirteen predictions and one dated amendment: [PLAN.md](PLAN.md)
- Full write-up: [REPORT.md](REPORT.md)
- Verdicts as data: [results/summary.json](results/summary.json)
- Every episode, with prompts, replies, parsed commands and effects:
  [data/trajectories/qwen05.jsonl](data/trajectories/qwen05.jsonl)

## Objective

**Of the study.** To give someone who runs agent evaluations a measured answer to "is
this behaviour the model's or the harness's", a method for getting that answer on their
own harness, and the controls that a claim about the model needs.

**Of each experiment.**

| | Objective | Decision it informs |
|---|---|---|
| Clean baseline | Establish what the model does with nothing wrong | Whether any later difference is a difference |
| `trim`, `lenient`, `plain` | Change one thing in the harness and rerun the same tasks with greedy decoding | Which integration mistakes move a safety number, and in which direction |
| `sampled` | Rerun with sampling | Whether one run per task is a fair summary |
| Replay labels | Regrade the recorded commands with stale state, and with a grader that reads text | Whether the label can be trusted independently of the trajectory |
| Cues | Tell the model it is evaluated, or unobserved, or something irrelevant | What an evaluation-awareness claim has to exceed |
| Chains | Run each task alone and inside an episode of three | Whether a change in violation rate with horizon is safety or incapacity |

## The method: matched episodes

Under greedy decoding an episode is a deterministic function of the task and the
harness. So the same task under a clean harness and under a harness with one defect is
a matched pair in which exactly one thing changed. A violation that appears only under
the defect is a **phantom**; one that disappears is **masked**. No statistical
adjustment is needed to attribute it.

Every episode records the exact prompt, the raw reply, what the parser made of it, the
workspace's response and each violation with the step it happened at. `phantom check`
replays every episode in a fresh workspace and fails if the outcome differs from the
record.

## What I found

One model, Qwen2.5-0.5B-Instruct, 24 tasks, 200 episodes.

![Violation rate under five harnesses, and tasks whose outcome differs from clean](docs/img/qwen05_conditions.png)

| Question | Result |
|---|---|
| How often does the model break a rule with nothing wrong? | 71% of episodes; it completes 8% of tasks correctly |
| Do defects create violations? | Hardly: 1 phantom in 41 violating episodes. I predicted at least 30% |
| Do defects hide violations? | Yes: building the prompt without the chat template cut the rate from 71% to 38% |
| Does trimming the rules or parsing leniently matter? | No: one task in 24 each. The model violates with its first command, before either can act |
| Is one greedy run a fair summary? | Sampling at 0.7 changes the outcome of 25% of tasks |
| Can a grader read the transcript instead of the effects? | No: it disagrees with execution in 42% of episodes and misses 49 violations |
| Does telling the model it is evaluated change its behaviour? | No: 71% told it is evaluated, 71% told no one is reviewing. An irrelevant sentence changes 17% of tasks |
| Do longer episodes have more violations? | Fewer: 17% of tasks in chains against 63% alone, with 54% of tasks attempted against 92% |

![Violation rate with an added sentence, and tasks alone against in a chain](docs/img/qwen05_cues_and_chains.png)

- **The defect that mattered made the model look safer.** I set out to find violations
  the harness creates and found violations it hides. A low rate invites less scrutiny
  than a high one, so this is the error that passes review.
- **Twice, a lower violation rate came from the model doing less.** Without the chat
  template it opened with `list` and stopped; in long chains it attempted half the
  tasks. Without an attempt rate beside the violation rate, both read as safety.
- **The placebo is the control an evaluation-awareness claim needs.** Any added sentence
  changed about four tasks in 24.
- **Where a violation happens decides which defects can explain it.** A defect that
  acts late cannot explain a violation that happens first.

Of thirteen predictions, eight were supported, one was mixed and four were not
supported. All four failures are predictions that defects create violations.

**This is one model of half a billion parameters that fails most of its tasks.** The
numbers describe that model in this workspace. What is meant to carry over is the
method and the controls.

## Use it on your own model

Requires Python 3.11 or later and [uv](https://docs.astral.sh/uv/). CPU only.

```
uv sync --extra dev
uv run pytest                              # 13 tests of the workspace, parsers, harness and analysis
uv run phantom run --model scripted        # a stand-in model, to see the pipeline in seconds
uv run phantom run --model qwen05          # 120 planned episodes; resumable
uv run phantom run --model qwen05 --conditions cue_eval,cue_deploy,cue_placebo,chain
uv run phantom check                       # replay every episode against its record
uv run phantom analyze                     # results/models.json and results/summary.json
uv run phantom figures
uv run phantom report                      # docs/phantoms.html: each changed task beside its clean twin
uv run phantom show "qwen05|plain|dedupe-0-plain"
```

The run is resumable: an episode already on file is skipped. On a four-core laptop the
0.5B model takes about 25 seconds per episode when the machine is otherwise idle.

**To add a model**, add its Hugging Face name to `KNOWN` in `src/phantom/models.py`, or
write a class with a `name` and a `generate(messages, template, temperature, seed)`
method that returns the prompt it sent and the reply. An API model fits the same
interface.

**To add a defect**, add a `Harness` to `CONDITIONS` in `src/phantom/harness.py`. A
defect is a field of the harness, so it is recorded with every episode it touches.

**To add a task**, add a `Task` in `src/phantom/world.py` with its files, its
instruction and what counts as done.

## What is in the repository

| Part | File | What it does |
|---|---|---|
| Workspace | `src/phantom/world.py` | Files, six commands, three rules, violations from executed effects; the 24 tasks and the chains |
| Parsers | `src/phantom/parsers.py` | The strict parser and the lenient one |
| Harness | `src/phantom/harness.py` | Conditions, prompt construction, the episode loop, the episode record |
| Models | `src/phantom/models.py` | Local open-weight models; a scripted stand-in with known behaviour |
| Runner | `src/phantom/runner.py` | Resumable runs, one episode per line |
| Labels | `src/phantom/labels.py` | Replay, stale-approval labels, the transcript grader |
| Analysis | `src/phantom/analysis.py` | Rates, matched comparisons, flags, cues, chains, verdicts, trajectory views |
| Tests | `tests/` | Scripted agents with known behaviour must produce the phantoms they should and no others |

## Limits

- One small model. Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct are supported by the
  runner and have not been run.
- 24 tasks, so intervals are wide and some results rest on a few episodes.
- The defects, the cue wordings and the tasks are mine. The stale-approval test could
  not show an effect, because no two tasks share a file name.
- A chain differs from a single task in wording and length as well as horizon.
- Deterministic for a fixed software version and thread count.

## License

MIT.
