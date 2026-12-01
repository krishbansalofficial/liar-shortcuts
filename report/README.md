# Final report (LaTeX)

- `final_report.tex`: the final report, about 10–12 pages once every red `\todo{}` is filled.
- `references.bib`: BibTeX references (the proposal's plus five more).

Every number comes from the team's reports on `main` (`docs/report/*.md`, `docs/MODEL_CARD.md`, `docs/DATA_DICTIONARY.md`). Each section starts with a `% OWNER:` comment. Edit only your own sections, and do not submit with any `\todo{}` left.

## Compile
Overleaf (recommended): upload both files and set the compiler to pdfLaTeX.

Locally:
```bash
pdflatex final_report && bibtex final_report && pdflatex final_report && pdflatex final_report
```
