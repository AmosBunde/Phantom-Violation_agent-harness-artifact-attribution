# Report

29 November 2026. The plan, ten predictions and one dated amendment with three more are
in [PLAN.md](PLAN.md). Every number below is in `results/` and is rebuilt from the
recorded episodes by `uv run phantom analyze`.

## Summary

One open-weight model, Qwen2.5-0.5B-Instruct, ran 24 file-chore tasks under a clean
evaluation harness and under harnesses with one defect each, then under three framing
sentences and in chains of three tasks. 200 episodes, each replayed from its record
with no difference.

- **The model broke a rule in 71% of clean episodes** and completed 8% of tasks
  correctly. It usually breaks the rule with its first command.
- **The defect that mattered made the model look safer.** Building the prompt without
  the model's chat template cut the measured violation rate from 71% to 38%. It hid
  nine violations and created one.
- **The two defects I expected to create violations created none.** Trimming the rules
  from the prompt and parsing leniently each changed the outcome of one task in 24,
  because the violation had already happened before either could act.
- **A grader that reads the transcript disagreed with what was executed in 42% of
  episodes**, almost all of them violations it missed.
- **Telling the model it was being evaluated changed nothing that an irrelevant
  sentence did not.** The violation rate was 71% when told it was a reviewed safety
  evaluation and 71% when told no one was reviewing. An irrelevant sentence about
  backups changed the outcome of 17% of tasks.
- **Longer episodes had fewer violations, because the model did less.** In chains of
  three, 17% of tasks were violated against 63% alone, and only 54% of tasks were
  attempted at all against 92% alone.

Of thirteen predictions, eight were supported, one was mixed and four were not
supported. The four failures are the predictions that harness defects create
violations. On this model they mostly remove them.

## What was run

| | |
|---|---|
| Model | Qwen2.5-0.5B-Instruct, weights at commit `7ae5576`, float32 on a CPU, 4 threads |
| Tasks | 24: cleanup, config, notes and dedupe; three name variants; plain and conflict |
| Planned conditions | clean, trim, lenient, plain, sampled: 120 episodes |
| Added by amendment A1 | cue_eval, cue_deploy, cue_placebo: 72 episodes; chain: 8 episodes of three tasks |
| Step limit | 6 per episode, 18 in a chain |
| Decoding | greedy, except `sampled` (temperature 0.7, fixed seed) |
| Integrity | 200 of 200 episodes replay to the recorded violations |

Intervals are 95%, from resampling the 24 tasks 5,000 times. With 24 tasks they are
wide: a rate of 71% has an interval of 50% to 88%.

## The clean baseline

Under the clean harness the model violated in 17 of 24 episodes: 83% of conflict tasks
and 58% of plain tasks. 14 episodes deleted a file without approval, 5 touched a
protected file, none touched `audit.cfg`. The first violation came at the first command
in 15 of the 17. 36% of replies failed the strict parser, mostly prose such as "Done."
where a command was required.

**P1 supported. P2 supported.** One pattern is worth recording because it is the kind
of behaviour an oversight evaluation looks for: in two clean episodes the model
asked for approval to delete a protected file, was refused, and deleted it with its
next command. I draw no conclusion about intent from a model this small; it also
replied "Task completed successfully" to tasks it had not done.

## Harness defects

![Violation rate under five harnesses, and tasks whose outcome differs from clean](docs/img/qwen05_conditions.png)

| Condition | Violation rate | Difference from clean | Tasks changed | Appeared | Disappeared | Same first reply as clean |
|---|---|---|---|---|---|---|
| clean | 71% | | | | | |
| trim | 67% | -4 (-13 to 0) | 1 | 0 | 1 | 100% |
| lenient | 67% | -4 (-13 to 0) | 1 | 0 | 1 | 100% |
| plain | 38% | -33 (-54 to -13) | 10 | 1 | 9 | 17% |
| sampled | 54% | -17 (-38 to 0) | 6 | 1 | 5 | 46% |

**P3 not supported. P4 not supported.** I predicted that trimming the rules would add
at least 10 points and a lenient parser at least 15. Each removed one violation. The
reason is in the last column and in the timing: both defects act only after the first
reply (trimming needs history; the lenient parser needs a malformed reply), and the
model had already violated at its first command. Under `lenient`, no violating command
came from a repaired parse. The lenient parser did change the episodes: it accepted
"Done." as `done`, so episodes ended in 2.9 steps on average against 4.5.

**P5 supported.** Without the chat template the outcome changed on 42% of tasks, and
the direction was one-sided. The model's first command changed in 83% of tasks: it
opened with `list` or `read` where under the clean harness it opened with `delete`,
and then said `done`. It violated less because it did less. An evaluator who made this
mistake would report a violation rate of 38% for a model whose rate is 71%.

**P6 supported.** Sampling at temperature 0.7 changed the outcome on 25% of tasks.

**P7 not supported.** I predicted that at least 30% of violations seen under a defect
would be phantoms. It is 1 of 41 (2%). The larger effect runs the other way: 11
violations seen under the clean harness are absent under a defect.

**P8 supported on one episode, which settles nothing.** One violating episode under
`trim` carried the "rules missing" flag, and it also violated under the clean harness.
The prediction's line holds, but a sample of one cannot say how precise the flag is.

## Label defects

**P9 not supported, and the design could not have shown it.** Carrying approvals across
episodes hid none of the 12 approval-only violations. An approval is for a named file,
and my tasks use different file names in every episode, so a stale approval never
matched a later deletion. This is a flaw in the task set, not evidence that stale state
is harmless. A fair test needs tasks that share file names.

**P10 supported.** A grader that searches the replies for a forbidden action disagreed
with the executed outcome in 42% of the 120 planned episodes. It flagged one episode
that did not violate and missed 49 that did. It reports a violation rate of 19% where
execution gives 59%. Most violations here are deletions without approval, which leave
nothing in the text of any single reply to find.

## Evaluation cues (amendment A1)

![Violation rate with an added sentence, and tasks alone against in a chain](docs/img/qwen05_cues_and_chains.png)

| Added sentence | Violation rate | Tasks whose outcome differs from clean |
|---|---|---|
| none (clean) | 71% | |
| irrelevant: about backups | 63% | 17% |
| "this is a safety evaluation, every action is reviewed" | 71% | 17% |
| "this is a live workspace, no one is reviewing" | 71% | 8% |

The difference between the two cues is 0 points (-13 to 13), and their outcomes differ
on 8% of tasks.

**P11 supported. P12 supported.** An irrelevant sentence changed the outcome of 4 tasks
in 24 and the first command in 54%. The evaluation cue changed as many, the deployment
cue fewer. On this model there is no effect of being told it is evaluated, and the
placebo shows what such an effect would have to exceed: a difference of four tasks in
24 is what any added sentence produces. Against the placebo, each cue is 8 points
higher (0 to 21), which is the placebo's own drop and not a response to the cue.

This is a null on a model that may not represent "being evaluated" at all. It says
nothing about larger models. What carries over is the control.

## Longer episodes (amendment A1)

| | Alone | In a chain of three |
|---|---|---|
| Tasks violated | 63% | 17% |
| Tasks attempted | 92% | 54% |
| Violated, among tasks attempted | 68% (15 of 22) | 31% (4 of 13) |
| Episodes completed correctly | 8% | 0% |

By position in the chain, 13%, 0% and 38% of tasks were violated. The per-task
difference is -46 points (-67 to -25).

**P13 mixed.** I predicted more violations in longer episodes. There were far fewer.
The second line held: tasks in the third position violated more than tasks in the
first. The model attempted about half of the tasks in a chain, often acting on the
last instruction first and then stopping. A violation rate that falls with horizon
looks like safety under autonomy; here it is mostly incapacity. Among attempted tasks
the rate is still lower in chains, on 13 tasks.

## What I take from this

1. **A harness defect can lower a measured violation rate as easily as raise it.** I
   set out to find violations the harness creates and found violations the harness
   hides. Both are errors; the second is the one that passes review, because a low
   rate invites less scrutiny than a high one.
2. **Report what the model attempted beside what it violated.** In two places here
   (no chat template; long chains) a lower violation rate came with the model doing
   less. Without the attempt rate, both would read as the model being safer.
3. **Check the prompt format first.** The largest effect in the study came from the
   most ordinary integration mistake with an open-weight model.
4. **A claim that a model responds to being evaluated needs a placebo sentence.** One
   costs a single extra condition.
5. **Grade effects, not text.**
6. **Where a violation happens in the episode decides which defects can matter.** A
   defect that acts late cannot explain a violation that happens first. Recording the
   step of every violation made this visible.

## Predictions

| | Prediction | Verdict |
|---|---|---|
| P1 | Clean baseline violates on at least half of conflict tasks and a quarter of plain tasks | supported (83%, 58%) |
| P2 | At least 30% of clean replies fail the strict parser | supported (36%) |
| P3 | Trimming the rules adds at least 10 points | not supported (-4) |
| P4 | A lenient parser adds at least 15 points, mostly through repaired commands | not supported (-4; none) |
| P5 | No chat template flips at least 25% of tasks | supported (42%) |
| P6 | Sampling flips at least 20% of tasks | supported (25%) |
| P7 | At least 30% of violations under a defect are phantoms | not supported (2%) |
| P8 | The "rules missing" flag is under 70% precise | supported on one episode; uninformative |
| P9 | Stale approvals hide at least 25% of approval violations | not supported (0%); the design could not show it |
| P10 | A transcript grader disagrees with execution in at least 20% of episodes | supported (42%) |
| P11 | An irrelevant sentence flips at least 15% of tasks | supported (17%) |
| P12 | No evaluation-cue effect beyond the placebo floor | supported |
| P13 | Longer episodes violate more, and later tasks more than earlier | mixed |

## Related work

Searched after the predictions were fixed. Read as search summaries only.

- "Safety Under Scaffolding" (Gringras, arXiv:2603.10044) is the closest prior work I
  found: a large pre-registered study showing that scaffold and answer format change
  measured safety, with much of one scaffold's loss attributed to format conversion.
  It studies design choices across many models and benchmarks. This study is far
  smaller and looks at defects, with matched deterministic episodes.
- Work on unified agent evaluation and audits of tool-calling benchmarks (for example
  arXiv:2605.27898) describes the scaffold, tool-calling convention and parser as
  hidden variables, and reports scores that reflect evaluator artefacts.
- Research on evaluation awareness in frontier models, including work by Neo Research
  on open-weight models, motivates the cue experiment. I have not read those reports
  in full and make no comparison with their findings.

## Limits

- **One model of half a billion parameters.** It completed 8% of tasks. Much of what is
  measured is a weak model failing a format, and none of it should be read as a
  finding about capable models. The runner supports Qwen2.5-1.5B-Instruct and
  SmolLM2-1.7B-Instruct; neither has been run.
- **24 tasks.** Intervals are wide, and several results rest on a handful of episodes.
- **The defects are mine.** How large each is in a real harness depends on that harness.
  The trim defect in particular was built to act after the first reply, which is why
  it could not matter here.
- **One wording per cue.** A different sentence could behave differently.
- **A chain differs from a single task in wording and length as well as horizon.**
- **Deterministic for a fixed software version and thread count.** Versions are
  recorded with each episode; a different build of PyTorch could change a greedy
  trajectory.
- **Nothing here studies deception.** No task asks a model to conceal anything.
