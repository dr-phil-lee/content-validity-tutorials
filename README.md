# Computational Approaches to Content Validity Assessment: Tutorials

Five tutorials in Google Codelabs format that accompany the review paper. Each applies a different method to the same task: checking whether the 50 IPIP Big-Five Factor Markers reflect the trait they were written to measure.

| Tutorial | Method | Source | Script |
|---|---|---|---|
| 1 | Zero-shot classification | `codelabs/01-zero-shot-classification.md` | `scripts/01_zero_shot_classification.py` |
| 2 | Fine-tuned BERT classifier | `codelabs/02-fine-tuned-bert.md` | `scripts/02_fine_tuned_bert.py` |
| 3 | Fine-tuned embedding model | `codelabs/03-fine-tuned-embedding.md` | `scripts/03_fine_tuned_embedding.py` |
| 4 | Natural language inference | `codelabs/04-natural-language-inference.md` | `scripts/04_natural_language_inference.py` |
| 5 | LLM-as-a-judge | `codelabs/05-llm-as-a-judge.md` | `scripts/05_llm_as_a_judge.py` |

Website: https://dr-phil-lee.github.io/content-validity-tutorials/

## Folders

- `docs/`: the tutorial website (served by GitHub Pages).
- `notebooks/`: the same tutorials as Jupyter notebooks that open in Google Colab (built by `scripts/build_notebooks.py`).
- `codelabs/`: the tutorial sources in Markdown.
- `scripts/`: the scripts that produced the reported numbers. Run them from this folder, for example `python scripts/03_fine_tuned_embedding.py`.
- `data/`: the 50 items, the five construct definitions, and the 518 training items for Tutorial 2. The items come from the International Personality Item Pool, which is in the public domain.
- `results/`: item-level results of every tutorial.

The classifier used in Tutorial 2 is at https://huggingface.co/Pl2f/ipip-big-five-item-classifier.

## Rebuild the website

Download `claat` from https://github.com/googlecodelabs/tools/releases, place it in `tools/`, and run `python scripts/build_site.py`.

## API keys

Tutorial 5 reads the key from the environment variable `OPENROUTER_API_KEY`. No key is stored in this repository.
