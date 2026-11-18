# Original project proposal

This folder preserves the team's original editable proposal source.

- `proposal.tex`: **Can AI Detect Misinformation Without Relying on Keywords?**
- `references.bib`: BibTeX references used by the proposal.

## Compile

Use a LaTeX installation with the ACM `acmart` class and ACM reference format:

```bash
pdflatex proposal.tex
bibtex proposal
pdflatex proposal.tex
pdflatex proposal.tex
```

These are the original source materials, kept separate from the implementation plan and evolving experiment documentation elsewhere in the repository.
