# Working in this repo from a project thread

## What the project is for

The aim, set by Ben on 2026-11-10: a superb descriptive model of NYC asking rents that helps
find good deals. A model earns its place by predicting held-out asks with honest uncertainty,
not by having tidy coefficients. Start with `README.md`, then `docs/model/drift.md` (the
current model) and `docs/research-record.md` (everything tried so far, so nothing is tried
twice by accident). `docs/handoff/project-owner.md` says where the last session stopped.

Ben added a second test of a model on 2026-11-15. Hand its worst misses to someone who knows
the market, such as a renter, an agent or a broker. If they can say at a glance what the model
missed ("these are all low-floor units", "these are all in walkups next to the bridge"), the
model lacks a feature, and finding and adding features of that kind is part of the aim. So
after each fit that passes the gate:

1. Take the held-out ads the model priced worst, high and low, and read them in groups with a
   knowledgeable eye (`docs/expert-reads.md`).
2. Name any trait they share, then count how often it turns up among ordinary ads, so a
   pattern common to every ad is not mistaken for a miss.
3. Code the trait from fields or text without looking at the rent, and test it as a term,
   under the rules below.

Rules for model work, all in force:

- Write a fit's predictions into its note under `docs/notes/` and commit them before the fit
  is launched. Score them in the same note afterwards.
- One change per fit, compared on the same held-out ads (the latest split) by elpd, the
  median's error and interval coverage (`python -m rentfrontier.drift_score RUN`).
- The convergence gate is split R-hat at most 1.01 and bulk ESS above 400 on every scalar
  and coefficient. A fit that misses it is not rerun on another seed: look at the data, then
  the model, then the sampler.
- A row's rent reaches a fit only as its target (`docs/leak-free-scoring.md`).
- Full fits run on Modal through `ops/modal-fit` (`docs/model/modal.md`), within the budget
  Ben has approved. Do not launch queued or stale jobs left by earlier work.
- The Deals page shows what `python -m rentfrontier.drift_deals publish` last wrote. Publish
  only from a fit that passed the gate, with its backtest.

The rest of this file is about running a team of threads on thelio.

Ben runs the project as a team of Claude threads (Modeling, Data improvements, Data collection,
Website), each with a Remote Control session on thelio. The goal is continuous improvement with
no idle hours, so these rules are about never going quiet. They apply to the top-level session of
a workstream thread, not to subagents, reviewers or one-off sessions. Conventions for fits, jobs,
PRs and deploys are in project memory and in `docs/thelio-jobs.md`.

## Never end a turn with nothing pending

A thelio session parks about 60 minutes after its last activity unless one of its own background
tasks is still running. A parked session sees no fit landing, no PR merging and no idle GPU, and
it stays parked until a person writes in its thread. On 2026-10-04 that left the GPU idle from
03:51 to 10:48 ET. Sessions that had a background task pending stayed up for 107 minutes and woke
when it finished.

So end every turn by starting `ops/team/wait-next` with the Bash tool's `run_in_background: true`,
from the copy that follows master:

```sh
/data1/apartments/serve/master/ops/team/wait-next --gpu --pr N
```

It returns when the GPU goes idle (`--gpu`: after a job ends, or after 20 minutes if it was
already idle), a file appears or changes (`--file PATH`), or after `--max` minutes (default 25)
as a heartbeat. `--max` also caps the whole wait: since 2.1.289 Claude Code kills a background
task after about 30 minutes, so keep `--max` under 30. A `frontier-*` unit finishing (watched with `--gpu`; `--unit PATTERN` for others)
or a watched PR changing (`--pr N`) is batched: the wait goes on up to `--batch` minutes (default
15) to collect the other watched units, and an idle GPU or `--max` still ends it at once. Its
exit wakes the session with what changed. Act on it, then start it again. A
background `ops/job` run or fit you are waiting on works too, as long as something stays pending.
If a message wakes you while a `wait-next` is still pending, leave it running rather than
starting a second one. Leave out `--gpu` only when you don't own GPU work.

- Session crons (CronCreate) die when a session parks, and a 2-hourly cron never fires before
  the 60-minute park. Use `wait-next --max` for periodic checks, and systemd `--user` timers
  for anything that must run with no session at all, like `apartments-gv-monitor.timer`.
- After any wake, including a resume after a park or a usage-limit stop, check state yourself
  (`ops/job status`, `gh pr list`, your logs) and start `wait-next` again before ending the turn.

## Format and lint Python with ruff

Run `ops/fmt` before every commit (Ben, 2026-10-06). It formats the whole repo with the pinned
ruff and skips the hash-locked files in `ruff.toml`; `tests/test_formatting.py` fails on anything
unformatted. After merging master into a branch, run `ops/fmt` again before committing.

Then run `ops/lint` (or `ops/lint --changed` locally; `tests/test_lint.py` checks the whole
repo). The lint rules and the rest of the repo's coding standards are in
`docs/coding-standards.md` (Ben, 2026-10-22).

## Write documents for Ben as HTML with embedded images

Ben prefers HTML documents with their images embedded directly in the file over Markdown
(2026-11-22). When you write a document for him to read, such as a report, explainer or model
map, make a self-contained `.html` file: put images in the file itself (inline `<svg>` or
`data:` URIs), not as relative links, which the T3 file viewer does not resolve. Make it read
well on a phone in Safari: text wraps to the screen, and deeply nested lists and wide images
keep a readable minimum width and scroll sideways rather than shrinking.
`docs/model/lineage.html` is the example.

## Keep the context small

Every tool call re-reads the whole context, and a wake after the hour-long prompt cache expires
writes all of it again. Over 2026-10-03..05 the two sessions that ran at 300k to 966k tokens made
two thirds of the project's token cost (`docs/token-usage.md`). `.claude/settings.json` sets
`CLAUDE_CODE_AUTO_COMPACT_WINDOW` so sessions compact near 200k instead of 1M, and Ben's
user settings on thelio set it for every session in any worktree (2026-10-05). Help it along:

- At each milestone (a PR merged, a fit landed and recorded, a decision from Ben), update your
  thread's handoff note, `docs/handoff/<thread>.md`, with what the next turn needs, so a
  compaction or a fresh session loses nothing.
- Read logs and large files with `tail`, `grep` or `sed -n` ranges, never whole. Ask subagents
  for a short conclusion, not file dumps.
- Reviewer subagents for site and docs PRs run on Sonnet (the Agent tool's `model: "sonnet"`);
  keep the default model for PRs that touch models, selection, data rules or ops code (Ben,
  2026-10-05).
- Wake only for what you act on: watch the PRs you are waiting on, and leave out `--gpu` and
  `--unit` when you own no GPU work.
- Never ask Ben to type "go" or to confirm a step his standing rules already allow. Do it and
  report. A decision that really is his goes to him once, and you carry on with your
  recommended default.

## Keep the GPU queued

Whoever owns GPU work (Modeling, and Data improvements for its exploration fits) keeps the next
fit queued behind the running one: launch it now as a `systemd-run --user` unit that calls
`ops/job gpu`, and it starts when the GPU lock frees. Before ending a turn, have at least the
next few hours of fits running or queued, with the night's full fits queued by evening.

## Don't wait on another thread

If your work depends on another thread's PR or result, watch it with `wait-next --pr N` and check
it yourself. If it hasn't moved by the next wake, message that thread's session (ListAgents,
SendMessage) and say exactly what you need. Meanwhile take the next item from your own backlog
(`docs/TODO.md`) rather than idling. A decision only Ben can make goes to
your thread once; keep working on the default you recommended while you wait.
