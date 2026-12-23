# Protein Feature Vocabulary

Analysis code for **Structure tokens modulate sparse features of protein
language models**. Start with the [reproduction guide](REVISION_ANALYSIS.md).

- [Figshare v4](https://doi.org/10.6084/m9.figshare.32059860.v4) contains
  evaluation data, splits, seven SAE checkpoints and all 11,780 archived
  structure files (100 in the compact archive plus 11,680 in a separate tar).
  The primary paired analysis used 11,704 structures. The other 76 were
  recovered separately for a sensitivity analysis.
- [Figshare v1](https://doi.org/10.6084/m9.figshare.32059860.v1) supplies
  the original protein summaries, annotation records and training candidates.
  The [input table](REVISION_ANALYSIS.md#public-v1-plus-v4-matching-go-training-overlap)
  lists the required file IDs.
- [Figure 2 and activation overlap](REVISION_ANALYSIS.md#figure-2-and-activating-protein-overlap)
  describes the [held-out Jaccard analysis](revision/exploratory/activation_overlap/overlap.py).
  The [plotting code](revision/narrative_review/figures.py) reads regenerated
  records. The public repository does not include the resulting plots.

Original code is MIT licensed; see LICENSE. Data and project-trained SAE
checkpoints are shared separately. MIT does not relicense third-party data.
Sequence/annotation inputs originate from UniProt/UniRef and structures from
AlphaFold; retain their applicable terms and attribution. Frozen structures,
sequences and matrices must not silently be replaced with newer downloads.

## Scope

Historical code is under scripts/ and src/; corrected revision entry points
are under scripts/revision/. Historical scripts are not all corrected. This
public selection excludes corrected result exports, figures, manuscripts,
private correspondence and third-party model weights by author instruction.
It is not the complete internal replay package. Document-rendering and
archived-result verification commands need excluded inputs. No scientific
accuracy claim follows solely from passing the regression suite.

The compact archive contains frozen evaluation inputs and split membership.
Large hidden-state and derived SAE feature arrays are omitted for storage quota.
The original training-candidate FASTA remains available in Figshare version 1.
Some regeneration requires additional original inputs and external foundation
models; the compact selection does not directly replay every analysis. The
seven SAE checkpoints are project-trained models, not ESM foundation weights.
The separate approximately 2.12 TB historical training activation store is
not included; this distribution does not establish exact SAE retraining or
foundation-training independence. Absolute paths in historical metadata are
provenance, not portable filesystem locations.

## Restore and Test

Use a fresh checkout and the [restore instructions](REVISION_ANALYSIS.md#restore-a-working-copy).
**Do not unpack the Figshare code tar over this checkout.** That tar preserves
the earlier [d3d1884 snapshot](https://github.com/JLSteenwyk/protein-feature-vocabulary/tree/d3d1884216ef74de7f30ac050378312045d78b6b).
The revision analyses are in Git, not in that tar. Record the Git commit used
for your run with `git rev-parse HEAD`. The [v4 checksum list](FIGSHARE_V4_SHA256SUMS)
covers all six Figshare files, including the additional structure archive.

Use Python 3.11 and the scoped dependency files under revision/reproducibility/.
For CPU tests, install PyTorch from the CPU index, then the tested lock:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0+cpu
python -m pip install -r revision/reproducibility/requirements-cpu-tests-lock.txt
python -m pytest tests/test_activation_overlap.py tests/test_revision_statistics.py tests/test_revision_portability.py tests/test_revision_training_portability.py tests/test_revision_release.py -q --deselect=tests/test_revision_statistics.py::test_journal_conversion_preserves_caption_text_and_author_statements --deselect=tests/test_revision_statistics.py::test_revised_heading_highlighting_against_submitted_baseline --deselect=tests/test_revision_release.py::test_historical_intervention_verifiers_retain_archived_hashes
```

These three internal integration tests require excluded manuscripts or corrected
result fixtures. They remain in source; deselection is explicit, not a claim
that they ran in the public checkout. Model-dependent tests require external
weights and the inference environment. Historical paid API scripts are optional;
do not run them without separately authorizing charges.

## External Models

Obtain ESM-2 from facebook/esm2_t33_650M_UR50D at revision
08e4846e537177426273712802403f7ba8261b6c and ESM-3 from biohub/esm3-sm-open-v1
at revision 47f0545b2b6daf26a93439a3cd610f4f7f3d5478 using the providers'
authorized routes. The ESM-3 historical namespace is EvolutionaryScale.
Structure-token generation also needs the provider's structure encoder.
Follow applicable terms. Some historical loaders use unpinned defaults; ensure
the recorded snapshots are resolved rather than assuming offline mode pins them.
