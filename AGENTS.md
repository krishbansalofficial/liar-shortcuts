# Agent and contributor operating contract

## Mandatory repository sync and handoff check
**Every human contributor and every coding agent must do this before starting work, resuming after a break, or picking up a new task:**

```bash
git checkout main
git pull --ff-only origin main
```

Then read the latest `docs/TEAM_HANDOFF.md` before touching code. It is the live source of truth for ownership, verified completed work, experiment results, remaining tasks, blockers, and dependencies.

After reading it, create or switch to your own feature branch and bring in the latest main:

```bash
git checkout -b feat/<your-area>-<short-name>
# If your branch already exists:
# git checkout feat/<your-area>-<short-name>
git merge main
```

Do not assume an old prompt, issue description, chat transcript, or previous agent summary is current. If the handoff and your task prompt conflict, stop and ask the workstream owner; do not guess.

Before opening a PR, sync with main again, run relevant tests, and update your row plus a dated progress entry in `docs/TEAM_HANDOFF.md`. **Every meaningful result, completed task, remaining task, and blocker must be recorded there.** Never overwrite another contributor's progress entry; append your own.

## Mission
Build a reproducible six-class LIAR statement classifier and audit shortcut reliance. This is a research prototype, not a fact-verification product.

## Ownership boundaries
Follow the assignments in `docs/TEAM_HANDOFF.md`:
- Anushka: data ingestion, schema, labels, split integrity, classical and metadata baselines.
- Krish: RoBERTa text-only training, inference, model bundle, training documentation.
- Ishaan: metrics, robustness experiments, plots, results report.
- Omarfahdi: FastAPI, serving adapter, Docker, CI, release integration.

Do not make Krish responsible for implementing, testing, or integrating every workstream. Each owner is accountable for their own implementation, tests, documentation, PR, and handoff. Omarfahdi coordinates application integration and release engineering. Cross-owner work requires explicit coordination.

## Non-negotiable research constraints
1. Preserve the official LIAR train/validation/test split for primary results.
2. Never tune, select checkpoints, or set thresholds using test labels.
3. Keep raw data, checkpoints, tokens, and secrets out of Git.
4. Use one canonical six-label mapping across all modules.
5. Every metric must identify task, split, seed, and model variant.
6. Macro-F1 is the primary six-class selection metric; accuracy is secondary.
7. Speaker-disjoint evaluation is a separate stress test, not the official benchmark.
8. Predictions are historical fact-checker labels, not independent truth verification.
9. Never fabricate metrics, successful runs, or deployment status.
10. Coordinate shared interfaces before changing them.
11. Distinguish actual completed work from planned work; do not mark a task Done until acceptance checks pass and evidence is recorded.
12. Do not silently broaden scope. Raise proposed scope changes in the handoff.

## Branch and PR contract
- Branches: `feat/<area>-<short-name>`, `fix/<area>-<short-name>`, `docs/<short-name>`.
- One coherent change per PR; include tests and exact commands/results.
- Do not commit directly to main.
- Do not change label order, prediction schema, or data interfaces without review from affected owners.
- Keep PRs focused on your assigned workstream.

## Required agent handoff
At the end of every work session and before handing work to another agent, update `docs/TEAM_HANDOFF.md` with:
- implementation summary and files changed;
- exact commands run;
- test results (including failures);
- experiment results with split, seed, model, and metrics, or explicitly "not run";
- assumptions and limitations;
- remaining work and next action;
- blockers/dependencies;
- branch and PR/commit link.

If you are blocked, record the blocker immediately and state what decision or input is needed. Do not leave the team guessing.
