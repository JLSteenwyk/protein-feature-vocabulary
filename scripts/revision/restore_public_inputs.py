"""Verify selected files downloaded from Figshare v1, then restore their project paths."""
import argparse
import gzip
import hashlib
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[2]
RESULTS = "results/scaled_1.5M"
FILES = {
    "esm2_protein_summaries.h5": (63883389, "f64ad930e5df3a445be3e47c7ab1b3aa1633559611da0a5691eda322dcac3454",
                                 "sae_features/esm2/residue/protein_summaries.h5"),
    "esm3_protein_summaries.h5": (63883392, "5fd5c99ced0c84a27fa6bb601cf793757c10dddd93ca687bc1450a6c13ef7529",
                                 "sae_features/esm3/residue/protein_summaries.h5"),
    "go_enrichment.json": (63882609, "f16342923a971e7c018d17c3e1b1826b998f7f21d1d5be1cdcf11306b0619f0e", None),
    "decoder_pca.json": (63882759, "40956557afe50a0722b63be68434bdaa579fe6c41f1933058544a2ee0080918b", None),
    "cross_modal_convergence_analysis.json": (
        63882594, "fe7d5351df62d49152ac92b0bcdb70e1b5f50602e171a369e8e516e1c3f7f0b2", None),
    "attention_atlas.json": (63882585, "28dbb167f72f2b80bc3af7718144ac9ded33048c4186d7fc544bb439b7f61771", None),
    "cross_modal_features.json": (63882552, "f4ac301886dfae51e1421a66b0c4c3c7d1321b7ba474f83fc6910e45a2c26298", None),
    "head_ablation_sst.json": (63882600, "42a0db305e7fe4f2c0a14e93a7868aabee1f88de71bea7b58c6d6036df43b270", None),
    "steering_vectors.json": (63882663, "1ae301adb4e0f611e34b2078eecc3ac1d7e8e67e04f66f4915f42b1fb84ff10f", None),
}
TRAIN = ("uniref50_1.5M.fasta.gz", 63882366, "76da6952db66eaef1063b98a62e08e3a695719e76ab492e8a7bc1d764953361b",
         "74859cdba96e58e9510f240589d9e29f822ecdb01ffcb8ff80271cd9dcec633b")


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def install(source, target, sha, decompressed_sha=None):
    if source.is_symlink() or digest(source) != sha:
        raise ValueError(f"Unexpected source bytes: {source.name}")
    expected = decompressed_sha or sha
    if target.is_symlink() or target.exists() and digest(target) != expected:
        raise ValueError(f"Will not replace existing file: {target}")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        reader = gzip.open if decompressed_sha else open
        with reader(source, "rb") as fp, target.open("xb") as dest:
            shutil.copyfileobj(fp, dest)
        if digest(target) != expected:
            raise ValueError(f"Restored file failed integrity check: {target}")
    print("Verified", target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Folder containing the original downloads")
    parser.add_argument("--training", action="store_true", help="Also restore the training candidate FASTA")
    args = parser.parse_args()
    for name, (_, sha, destination) in FILES.items():
        install(args.directory / name, ROOT / RESULTS / (destination or name), sha)
    if args.training:
        name, _, sha, uncompressed = TRAIN
        install(args.directory / name, ROOT / "data/sae_training" / name[:-3], sha, uncompressed)


if __name__ == "__main__":
    main()
