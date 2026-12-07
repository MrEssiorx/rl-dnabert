"""Convert the pinned Z-DNABERT and GQ-DNABERT BEDs from hg19 to hg38."""

from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

from ..files import atomic_path, matches
from ..intervals import CANONICAL_CHROMOSOMES
from .fetch import fetch_sources
from .sources import ANNOTATION_PATHS, FLIPON_DIR, LIFTOVER_CHAIN, LIFTOVER_TOOL

FLIPON_OUTPUTS = {
    "z_dna": (
        "z_dnaberthg19",
        "a704c7081ff8a68b2b5b4b9fabf36c386cb4992616b4b851721bd8d350505525",
        "86ada5eb66c5b6ab9eb79275d24db97b9cda827e42d3fbbb7a9f231d184093b1",
    ),
    "gq": (
        "gq_dnaberthg19",
        "836f0d6228c5f300811b587b187f7da42a38b3cfb6f19889cc99359031e1826d",
        "43c2926a161f9a486caa13dd2e8979366df8af5886bd05754687a23e2e14d073",
    ),
}


def prepare_flipons(*, verify_only: bool = False) -> list[Path]:
    fetch_sources(("flipons",), verify_only=True)
    outputs = []
    for key, (name, lifted_sha256, canonical_sha256) in FLIPON_OUTPUTS.items():
        path = FLIPON_DIR / f"{name.replace('hg19', 'hg38')}.bed"
        unmapped = FLIPON_DIR / f"{name}.unmapped"
        canonical = ANNOTATION_PATHS[key]
        if not (unmapped.is_file() and matches(path, lifted_sha256)):
            if verify_only:
                raise ValueError(f"Missing or checksum mismatch: {path} or {unmapped}")
            _lift_bed(name, path, unmapped, lifted_sha256)
        if not matches(canonical, canonical_sha256):
            if verify_only:
                raise ValueError(f"Missing or checksum mismatch: {canonical}")
            with atomic_path(canonical) as temporary:
                with path.open(encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as out:
                    for line in source:
                        if line.split("\t", 1)[0] in CANONICAL_CHROMOSOMES:
                            out.write(line)
                if not matches(temporary, canonical_sha256):
                    raise ValueError(f"Unexpected checksum after restricting {path} to canonical chromosomes")
        outputs.append(canonical)
    return outputs


def _lift_bed(name: str, output: Path, unmapped: Path, expected: str) -> None:
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise ValueError("Pinned UCSC liftOver binary requires Linux x86_64")
    with TemporaryDirectory(dir=FLIPON_DIR) as directory:
        work = Path(directory)
        tool = work / "liftOver"
        tool.write_bytes(LIFTOVER_TOOL.read_bytes())
        tool.chmod(0o700)
        lifted = work / output.name
        rejected = work / unmapped.name
        subprocess.run(
            [str(tool), "-minMatch=0.95", str(FLIPON_DIR / f"{name}.bed"),
             str(LIFTOVER_CHAIN), str(lifted), str(rejected)],
            check=True,
        )
        if not matches(lifted, expected):
            raise ValueError(f"Unexpected checksum after liftOver: {output}")
        rejected.replace(unmapped)
        lifted.replace(output)
