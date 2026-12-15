# AGENTS.md

Instructions for AI agents working in this repository.

## What this repository is

Research notes for a paper, kept as an [Obsidian](https://obsidian.md) vault. There is no code yet.

**Paper goal:** does building trading strategies on real history plus generated market data give better results on real, unseen data than building them on history alone — and in which situations?

The paper is the entry point for FinGen, a synthetic market data product. Read `README.md` first, then `Foundation/Problem overview.md`.

## Structure

Folders follow the parts of the scoring formula in `Foundation/Problem overview.md`:

$$score_k = \sum_m w_m R(\hat{\theta}_k; path_m)$$

| Folder | Formula part | Content |
|---|---|---|
| `Foundation/` | whole formula | problem overview, overfitting, system architecture |
| `Paths/From history/` | $path_m$ | methods that reorganise real history (plain history, CPCV, bootstrap) |
| `Paths/Generated/` | $path_m$ | generators (parametric, deep generative models) |
| `attachements/` | — | images embedded in notes |

Planned, not created yet: `Weights/` ($w_m$), `Fitting/` ($\hat\theta_k$), `Performance measure/` ($R$), `Selection rule/` (rule), `Evaluation/` (quality on test data). New notes go into the folder of the formula part they explain.

Out of scope for this paper (do not expand): scenario weighting, replacement (generated data only), the "smart" controllable generator.

## Workflow — required for every change

1. **Brief first.** Before editing any file, write a short brief:
   - which files change;
   - what changes in each (added / removed / reworded);
   - why.
2. **Ask the user to accept.** Wait for an explicit yes. No edits before that.
3. **Change only what the brief says.** Anything extra needs a new brief.
4. **Report** what was changed, in one or two lines.

Do not commit or push unless the user asks.

## Working with the user

- The user wants to understand and write the research themselves. When asked to explain, explain in the chat — do not rewrite notes.
- Do not validate. Point out mistakes, contradictions and unclear wording directly.
- Prefer a question that makes the user think over handing them the answer.
- Use precise wording: one word, one meaning (see Conventions).

## Conventions

- **Language:** English.
- **Links:** Obsidian wikilinks `[[Note name]]`; Obsidian resolves them by note name, so keep note names unique. Rename or move notes inside Obsidian, not by hand, so links update.
- **Math:** LaTeX (`$...$`, `$$...$$`).
- **Comments:** blocks like `<!--c:id-->...<!--/c:id-->` and `<!--co:id ... -->` come from the Document Comments plugin. Never delete, move or reformat them, and never change the text between `<!--c:id-->` and `<!--/c:id-->` without the user's approval.
- **Notation:** every symbol has one meaning across all notes. $k$ = strategy index, $K$ = number of strategies, $m$ = path index, $M$ = number of paths. Check existing notes before introducing a letter.
- **Terms** (use only in these meanings):

| Term | Meaning |
|---|---|
| train | real data strategies are fitted on; generators are fitted on it too; with augmentation, plus generated train series |
| validation | real data used to choose between strategy types ($\hat k$); the same for every data method |
| test | real data no method may use; only for the final check (quality) |
| data method | a way of producing paths: plain history, CPCV, bootstrap, GARCH, GAN, … |
| path | one return series produced by a data method, used as train data |
| strategy type | rules without numbers, e.g. momentum |
| parameters ($\theta$) | the numbers a strategy type needs, e.g. lookback = 60 |
| strategy | a strategy type with parameters filled in |
| fit | choosing parameters by testing values on data and keeping the best |
| run | one execution of the pipeline with market, time window, strategy pool and seed fixed |

- **Sources:** mark any reference that has not been checked as *(verify)*. Never present an unverified claim as fact.
