"""Pinned sources and local paths for the hg38 inputs."""

from pathlib import Path

DATA = Path("data")
REFERENCE = DATA / "hg38.fa"
REFERENCE_INDEX = DATA / "hg38.fa.fai"
REFERENCE_ARCHIVE = DATA / "hg38.fa.gz"
RLBASE_PEAKS = {"S9.6": DATA / "rlregions_S96.narrowPeak", "dRNH": DATA / "rlregions_dRNH.narrowPeak"}
RLBASE_TABLE = DATA / "rlregions_table.rda"
CONSENSUS_MANIFEST = DATA / "individual_peaks/samplesForConsensus.tsv"

ANNOTATIONS = DATA / "annotations"
GENCODE_GTF = DATA / "gencode.v50.basic.annotation.gtf.gz"
GENCODE_DIR = ANNOTATIONS / "gencode_v50_basic"
ENCODE_BLACKLIST = ANNOTATIONS / "encode_grch38_blacklist.bed.gz"
FLIPON_DIR = ANNOTATIONS / "flipons"
LIFTOVER_CHAIN = FLIPON_DIR / "hg19ToHg38.over.chain.gz"
LIFTOVER_TOOL = DATA / "tools/liftOver"
GENCODE_CATEGORIES = ("promoter", "5utr", "exon", "intron", "3utr", "downstream", "distal_intergenic")
ANNOTATION_PATHS = {
    **{name: GENCODE_DIR / f"{name}.bed" for name in GENCODE_CATEGORIES},
    "pELS": ANNOTATIONS / "encode_v4_pELS.bed",
    "dELS": ANNOTATIONS / "encode_v4_dELS.bed",
    "z_dna": FLIPON_DIR / "z_dnaberthg38.primary.bed",
    "gq": FLIPON_DIR / "gq_dnaberthg38.primary.bed",
}


# Each entry pins the exact downloaded bytes. Prepared outputs have their own paths.
SOURCE_GROUPS = {
    "peaks": {
        RLBASE_PEAKS["S9.6"]: (
            "https://rlbase-data.s3.amazonaws.com/misc/rlregions_S96.narrowPeak",
            "49dae6fdf7d814044f2972801c52753844bb1eed5544e34cb741adf627b634f3", "sha256",
        ),
        RLBASE_PEAKS["dRNH"]: (
            "https://rlbase-data.s3.amazonaws.com/misc/rlregions_dRNH.narrowPeak",
            "20ec5e7b67c67232ac0511b48336f46a88b9346ad3648d37e0324a191b83bb73", "sha256",
        ),
    },
    "genome": {
        REFERENCE_ARCHIVE: (
            "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz",
            "1c9dcaddfa41027f17cd8f7a82c7293b", "md5",
        ),
    },
    "gencode": {
        GENCODE_GTF: (
            "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_50/gencode.v50.basic.annotation.gtf.gz",
            "5b9ad9aa71f6ab5d55123c51f74723644a895bc0cbaa9cee8fbc11bb9dec0bf7", "sha256",
        ),
    },
    "enhancers": {
        ANNOTATION_PATHS["pELS"]: (
            "https://downloads.wenglab.org/Registry-V4/GRCh38-cCREs.pELS.bed",
            "1eff7396a19acefe2e0a342279dc752c9af301e5ff553dff9cc4b5142f53c35c", "sha256",
        ),
        ANNOTATION_PATHS["dELS"]: (
            "https://downloads.wenglab.org/Registry-V4/GRCh38-cCREs.dELS.bed",
            "7a9bdb7ddd69cda1b95fe6dcddd2843d2a6638207e9766a3729c5e869592fa60", "sha256",
        ),
    },
    "blacklist": {
        ENCODE_BLACKLIST: (
            "https://www.encodeproject.org/files/ENCFF356LFX/@@download/ENCFF356LFX.bed.gz",
            "393688b4f06c9ce26165d47433dd8c37", "md5",
        ),
    },
    "flipons": {
        FLIPON_DIR / "z_dnaberthg19.bed": (
            "https://raw.githubusercontent.com/mitiau/Z-DNABERT/main/beds/HG19_thr_0.25_minlen_12_pad.bed",
            "eeafe755958bdc85b12be292aa269fdb2450276b505204f80b0b14ee929798a3", "sha256",
        ),
        FLIPON_DIR / "gq_dnaberthg19.bed": (
            "https://raw.githubusercontent.com/mitiau/G-DNABERT/master/beds/HG19_thr_0.25_minlen_6.bed",
            "bff9fb10f5e871edd90e932a0afdc8a12811918ccba8c8017d179759a91f0be1", "sha256",
        ),
        LIFTOVER_CHAIN: (
            "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz",
            "5c0598e500ceb5a78c73086929e8ef993aec309bcafb595139b53d440b125a1d", "sha256",
        ),
        LIFTOVER_TOOL: (
            "https://hgdownload.soe.ucsc.edu/admin/exe/linux.x86_64/liftOver",
            "87f202a0059b8bb6b4ab5db22f84c822413bab2dc22d3b6ad0e9e368e185bfec", "sha256",
        ),
    },
}

RLBASE_TABLE_SHA256 = "0c41899bdca78160b95928fb427141ce6321f47d0c7efddd1ef6aaa763ed14f9"
REFERENCE_SHA256 = "5be01555d98347fdb3714dc84c6f77c9d8bc774adcf32c6f7a8fa06f5baf5e51"
