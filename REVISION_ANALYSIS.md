# Structure tokens modulate sparse features of protein language models

Use this checkout with [Figshare v4](https://doi.org/10.6084/m9.figshare.32059860.v4)
and, where specified below, [v1](https://doi.org/10.6084/m9.figshare.32059860.v1).
The code tar retained from v3 is the earlier snapshot (d3d1884). Do not
extract it over this repository. COMPACT_MANIFEST.json and SHA256SUMS refer
to the original compact release, not the additional structure archive.

## Restore a working copy

Use a fresh clone on Linux. From the repository root, place the six v4
downloads in a sibling directory named `figshare-v4`, keeping the original
filenames. Verify them before extraction. Only the data tar is needed at first;
defer the extra structure archive until after the compact checks.

```bash
git rev-parse HEAD
(cd ../figshare-v4 && sha256sum -c -) < FIGSHARE_V4_SHA256SUMS
tar -xzf ../figshare-v4/protein-feature-vocabulary-essential-data-saes.tar.gz
export PYTHONPATH=src:scripts/revision
```

Use Python 3.11. See revision/reproducibility/ in the restored base for dependencies.
The checks used NumPy 2.1.0, SciPy 1.13.1, scikit-learn 1.6.1, h5py, Biopython 1.84
and PyTorch 2.6.0 (CUDA 12.4 build for GPU work); plotting used Matplotlib 3.10.8
and pypubfigs 1.1.3. Do not disable Python assertions. Run one large job at a time.
Programs write under revision/analyses unless noted. Use fresh directories on
reruns, not an original data tree. Source code is MIT licensed. Keep original
data and third-party terms, including [AlphaFold DB](https://alphafold.ebi.ac.uk/)
and [UniProt](https://www.uniprot.org/) attribution. No third-party model weights,
corrected result exports, manuscript files or figure images are in this repository.

## Compact files in v4

```bash
python scripts/revision/check_frozen_structures.py --compact-only
python scripts/revision/check_compact_inputs.py --write-rows refit-rows --refit-controls
```

The first command verifies 100 original structure files. The second recreates
the seeded cluster split, two cohorts' sampled row indices, annotation labels and
two sequence-only control fits per cohort. Omit `--refit-controls` for a fast
NumPy-only sampling check. The output includes counts and hashes. The optional
`--write-rows` path must be new and contains primary/ and excluded/ subfolders.
Preserve the evaluation sequence JSON key order. These checks use neither
foundation weights nor hidden states. They do not fit the SAE-based probes.

## Public v1 plus v4: matching, GO, training overlap

Download these original files into a separate folder named v1 using the links
below. Keep the names exactly as shown. The restore script contains the full
expected SHA-256 values and the model-specific destination paths.

| Original filename | Figshare file |
| --- | --- |
| esm2_protein_summaries.h5 | [63883389](https://ndownloader.figshare.com/files/63883389) |
| esm3_protein_summaries.h5 | [63883392](https://ndownloader.figshare.com/files/63883392) |
| go_enrichment.json | [63882609](https://ndownloader.figshare.com/files/63882609) |
| decoder_pca.json | [63882759](https://ndownloader.figshare.com/files/63882759) |
| cross_modal_convergence_analysis.json | [63882594](https://ndownloader.figshare.com/files/63882594) |
| attention_atlas.json | [63882585](https://ndownloader.figshare.com/files/63882585) |
| cross_modal_features.json | [63882552](https://ndownloader.figshare.com/files/63882552) |
| head_ablation_sst.json | [63882600](https://ndownloader.figshare.com/files/63882600) |
| steering_vectors.json (use the specified ID, not namesakes) | [63882663](https://ndownloader.figshare.com/files/63882663) |
| uniref50_1.5M.fasta.gz (training search only) | [63882366](https://ndownloader.figshare.com/files/63882366) |

```bash
python scripts/revision/restore_public_inputs.py v1 --training
python scripts/revision/run_matching.py
python scripts/revision/independent_matching_review.py
python scripts/revision/check_discovery_ties.py
python scripts/revision/check_matching_nulls.py
python scripts/revision/verify_representative_nulls.py --inputs . --trials 3 --report numpy-check.json
python scripts/revision/build_revision_report.py --matching-only
python scripts/revision/run_go_audit.py
python scripts/revision/export_go_tests.py
python scripts/revision/replay_public_go.py
python scripts/revision/archive_intervention_uncertainty.py
```

Omit `--training` without the FASTA. The float32 search uses seed 2288. The
independent float64 review retains the original numerical argmax: near ties
can change with hardware, especially for sparse profiles. Use
`matching_tie_bounds.json` and `matching_stable_nulls.json` for the reported
representative evaluation. They choose the smallest candidate ID within
1e-10 of the maximum on discovery, never on validation. The all-source diagnostic
uses 199 common profile permutations, seeds 1204/1205, and all nine thresholds.
CUDA is used if available. The CPU verifier checks all distribution summaries and
independently reselects the requested number of draws (use 199 for all).
The older plotting command writes a previous matching layout in
revision/figures. For the six-panel Figure 2, finish the sensitivity workflow
below, then follow the final plotting instructions. This large replay needs
multiple GB of memory and can take hours on CPU.

The GO replay recalculates the background, tests and both sets of feature
matches. It uses the historical **category** field after converting one-based
IDs to encoder columns, not the historical enriched-term counts. The category
called invariant there is reported as unclassified. This conditional check is
not an independent reconstruction of the paired classifications. Original
intermediate counts were truncated or misjoined and must not be reused as
the corrected results.

For a separate clustering and training-overlap check, use MMseqs2 build
6e3c640418f9cde4b246f430322e17be7b96a3b9. Run `prepare_clusters.py` then
`audit_training_homology.py` in scripts/revision on a **separate copy**. The
first script regenerates clusters.json; compare the assignments with the
published copy before using them. The second searches the v1 candidate FASTA;
it cannot establish exact historical training rows or pretraining independence.
After that search and the commands above, run the following to reproduce
the three split, aggregation, exclusion and assignment sensitivities:

```bash
python scripts/revision/matching_sensitivity.py
python scripts/revision/verify_matching_sensitivity.py
python scripts/revision/diagnose_matching_bootstrap.py
python scripts/revision/check_discovery_ties.py --compare-assignments
python scripts/revision/check_assignment_rounding.py
```

Use OPENBLAS_NUM_THREADS and OMP_NUM_THREADS set to 2 or 6 before
starting Python. Different arithmetic orders can change individual
unrounded one-to-one solutions. The final diagnostic uses a separate
integer-valued assignment objective (nearest 1e-8), with unrounded
validation correlations. It does not replace the original results.

## Checks requiring additional inputs or inference

These are not one-command reproductions from v4. Use the original provider
snapshots and applicable access conditions: facebook/esm2_t33_650M_UR50D
08e4846e537177426273712802403f7ba8261b6c and biohub/esm3-sm-open-v1
47f0545b2b6daf26a93439a3cd610f4f7f3d5478, including the ESM-3 structure
encoder. The corrected ESM-3 checks used esm 3.2.1.post1. Verify resolved
versions locally: historical loaders may default to other revisions. Use
a CUDA-capable inference environment and large additional storage. Fresh
inference can vary across builds, hardware and batch order. Do not run
historical paid API scripts. No new SAE training is required.

**Residue arrays.** In a fresh working copy, use
`scripts/scaled_1.5M/07_extract_eval_activations.py --model esm3` and the
same command with `--model esm2`, then `scripts/scaled_1.5M/08_encode_eval_through_saes.py`
to regenerate omitted hidden states and sparse arrays. The latter also writes
protein summaries; do not overwrite the frozen matching inputs. Verify IDs,
lengths, order and dimensions before combining outputs. With both residue_L33
activation stores, run `scripts/revision/check_reconstruction_inputs.py` for
the independent 50,000-row reconstruction check. The original scripts
`recompute_reconstruction.py` and `verify_reconstruction.py` generate the
resampling summary and its checks.

**Probe refits.** With the ESM-3 offsets, both models' means and sparse residue
matrices, and refit-rows from the compact-data check, run the following for each combination
of cohort (primary, excluded) and model (esm3, esm2, composition), replacing
the two variables. Keep run directories within the replay tree.

```bash
python scripts/revision/run_portable_probe_refits.py --model "$model" --base-run-dir "refit-rows/$cohort" --run-dir "refits/$cohort/$model"
```

After all six runs, in a copy with the original compact split JSONs and no prior
combined outputs, run:

```bash
python scripts/revision/combine_portable_refits.py --rows refit-rows --runs refits
python scripts/revision/check_residue_type_ranking.py
python scripts/revision/paired_probe_comparisons.py --combined
python scripts/revision/paired_probe_comparisons.py --combined --run-dir revision/analyses/probes_overlap_excluded
python scripts/revision/build_probe_detail.py
python scripts/revision/build_probe_detail.py --run-dir revision/analyses/probes_overlap_excluded
```

The join checks all 52 prediction files against observed IDs and labels.
The ranking analysis averages mixed residue-type groups within proteins,
then averages proteins; cluster resampling uses seed 1204. The separate
`independent_probe_review.py` needs training_homology_audit.json as well.

**Paired modalities.** Figshare v4 provides all 11,780 original PDB files.
The compact data tar supplies 100. After the compact-only check, restore
the other 11,680 alongside them. Keep the original bytes, including the 76
compressed files. [structure-inputs.tsv](structure-inputs.tsv) records the
SHA-256 digest for each file. The relocation command verifies all 11,780
and backs up the historical manifest before rewriting its paths. Run it once
per fresh copy; omit `--relocate` to verify without modifying the manifest.

```bash
tar -xJf ../figshare-v4/additional-structure-inputs.tar.xz
python scripts/revision/check_frozen_structures.py --relocate
python scripts/scaled_1.5M/13_cross_modal_features.py --step extract
python scripts/revision/recompute_cross_modal.py
python scripts/revision/independent_modality_review.py
python scripts/revision/audit_go_category_balance.py
python scripts/revision/independent_go_review.py
python scripts/revision/check_structure_recovery.py
python scripts/revision/check_go_cohort_sensitivity.py
```

Also supply the public GO inputs, completed tests and GO audit. The manifest
relocation preserves ordering and backs up historical paths. The primary
comparison is the 11,704 readable pairs. Preserve the 76 gzip streams with
PDB names for separate recovery, not silent inclusion. Check this cohort
before interpreting the expanded analysis. Recovery verifies five archived
controls, then runs additional paired inference. The GO sensitivity conditions
on the primary labels while omitting cluster blocks; it is not a confidence
interval.

**Interventions and plots.** The additional intervention check is a readout
audit, not an independent training or inference run. It requires the v1
attention atlas and the per-protein records produced by the base revision
programs `run_corrected_head_evaluation.py`, `run_steering_controls.py`, and
`run_circuit_controls.py --model esm3` and `--model esm2`, followed by
`summarize_corrected_heads.py`, `summarize_steering_controls.py` and
`summarize_circuit_controls.py --run-dir revision/analyses/circuit_controls/MODEL`
for each model. The head cohort needs the selected PDB inputs and a
relocated manifest. Steering needs the paired category results and the
v1 cross_modal_features.json. Then run `independent_intervention_review.py`.

## Manuscript figures

The four vector PDFs in the article are made by
`revision/narrative_review/figures.py`. Older plots under revision/figures are
not the main figures for this edition. Use a new working directory as above;
keep assertions enabled. At the author site, this plotting step used Python
3.10.13, NumPy 2.2.6, Matplotlib 3.10.8 and pypubfigs 1.1.3. Text and font
rendering can depend on the platform.

### Figure 2 and activating-protein overlap

Use the compact cluster map and the two frozen v1 summary matrices. Run the
matching, independent double-precision, representative-null and sensitivity
commands above first. The full sensitivity script also expects the training
homology audit; follow the MMseqs2 instructions above with a fresh copy and
compare cluster assignments. Only the three *all proteins, maximum*
discovery/validation pair files from that sensitivity script are used for the
new statistic. Neither extra structures nor intervention outputs are used for
Figure 2. From the restored root, in a new analysis tree:

```bash
python revision/exploratory/activation_overlap/overlap.py > revision/exploratory/activation_overlap/results.json
python revision/narrative_review/figures.py --only matching
```

Panel A uses independent_matching_pairs.npz. B and D use matching.json.
C uses matching_stable_nulls.json and repeats the search after shuffling.
E and F use the new results.json (seed 2288). The overlap script reads
protein_max_activations_all_{2288,2289,2290}.npz from matching_sensitivity,
aligns by ID, checks cluster separation and rescoring, and prints JSON only.
Matching is fixed for the Jaccard analysis; one representative per held-out
cluster is used for 199 length-stratified whole-profile shuffles. Activity
means a positive maximum; empty unions do not contribute. No correlation
threshold is applied to the median. The matching direction is ESM-3 to ESM-2.
Each split reuses the same fitted dictionaries. Checks are deliberately strict:
if a newly computed result differs because of numerical ties, compare pair IDs,
the alternative assignment analysis and the recorded precision before plotting.
Never substitute rounded reported values for results.

### Figures 1, 3 and 4

These require the regenerated results described above, not just the public
compact files. Figure 1 uses the verified reconstruction and probe records and
the full GO audit. For Figure 3, also run
`python scripts/revision/audit_attention_atlas.py` after v1 restoration.
Place the v1 archived layer profile
[cka_modality_dropout.json, file 63882615](https://ndownloader.figshare.com/files/63882615)
at results/scaled_1.5M/cka_modality_dropout.json and verify SHA-256
`92b81491d6de82e6eb2fd2a38a437994802a9cd5920527f97174d32f430765f3`.
This is the 991-protein descriptive series, not the 11,704-pair cohort.
Figure 3 also needs the verified corrected head results, paired feature
classifications, complete GO audit and GO balance results. Figure 4 uses both
verified circuit summaries and the steering summary. Run
`python scripts/revision/build_steering_results.py` after verification to
generate all_strength_results.csv. Do not use its previous figure as Figure 4.

```bash
python revision/narrative_review/figures.py
```

This writes overview.pdf, matching.pdf, modality.pdf, perturbations.pdf and an
input/output hash record under revision/narrative_review/figures. A single plot
can be built with `--only` and its base name, e.g. `--only modality`. The
plot and input/output assertions are checks of the reported data, not a
substitute for regenerating the records. The repository contains code and this guide,
not private manuscript materials, outputs, figures or third-party weights.

### Figure software and guidance

The review edition uses Matplotlib and the colorblind-friendly palettes
implemented in pypubfigs. Scientific Agent Skills informed figure preparation
and review. These references document the plotting tools, not biological evidence.

- Hunter JD. 2007. Matplotlib: A 2D graphics environment. *Computing in Science & Engineering* 9(3):90-95. [DOI](https://doi.org/10.1109/MCSE.2007.55).
- Steenwyk JL, Rokas A. 2021. ggpubfigs: Colorblind-friendly color palettes and ggplot2 graphic system extensions for publication-quality scientific figures. *Microbiology Resource Announcements* 10(44):e00871-21. [DOI](https://doi.org/10.1128/MRA.00871-21).
- Kassis T, Agarwal V, He Y, Patel D, Brueckner AM. 2026. Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. [arXiv:2609.00065](https://arxiv.org/abs/2609.00065).
