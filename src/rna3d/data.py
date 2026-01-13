from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
from typing import Dict, Iterator, List, Optional


@dataclass(frozen=True)
class SequenceRecord:
    target_id: str
    sequence: str
    temporal_cutoff: str
    description: str
    stoichiometry: str
    all_sequences: str
    ligand_ids: str
    ligand_smiles: str


@dataclass(frozen=True)
class SequenceInfo:
    sequence: str
    chain_lengths: Optional[List[int]]


def iter_sequences(path: Path) -> Iterator[SequenceRecord]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            yield SequenceRecord(
                target_id=row["target_id"],
                sequence=row["sequence"],
                temporal_cutoff=row["temporal_cutoff"],
                description=row["description"],
                stoichiometry=row["stoichiometry"],
                all_sequences=row["all_sequences"],
                ligand_ids=row["ligand_ids"],
                ligand_smiles=row["ligand_SMILES"],
            )


def load_sequences(path: Path) -> Dict[str, str]:
    return {record.target_id: record.sequence for record in iter_sequences(path)}


def parse_fasta_sequences(text: str) -> List[str]:
    sequences: List[str] = []
    current: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current:
                sequences.append("".join(current))
                current = []
            continue
        current.append(line)
    if current:
        sequences.append("".join(current))
    return [seq.replace("T", "U") for seq in sequences]


def infer_chain_lengths(sequence: str, all_sequences: str) -> Optional[List[int]]:
    if not all_sequences:
        return [len(sequence)]
    seqs = parse_fasta_sequences(all_sequences)
    if not seqs:
        return [len(sequence)]
    joined = "".join(seqs)
    if joined.replace("T", "U") != sequence.replace("T", "U"):
        return None
    return [len(seq) for seq in seqs]


def load_sequences_with_chains(path: Path) -> Dict[str, SequenceInfo]:
    sequences: Dict[str, SequenceInfo] = {}
    for record in iter_sequences(path):
        chain_lengths = infer_chain_lengths(record.sequence, record.all_sequences)
        sequences[record.target_id] = SequenceInfo(record.sequence, chain_lengths)
    return sequences


def iter_labels(path: Path) -> Iterator[dict]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            yield row


def iter_residue_rows(sequences: Dict[str, str]) -> Iterator[dict]:
    for target_id, sequence in sequences.items():
        for idx, base in enumerate(sequence, start=1):
            yield {
                "ID": f"{target_id}_{idx}",
                "resname": base,
                "resid": idx,
            }


def read_submission_columns(sample_path: Path) -> List[str]:
    with sample_path.open(newline="") as handle:
        reader = csv.reader(handle)
        return next(reader)
