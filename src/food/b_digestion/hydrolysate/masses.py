"""Average residue masses of the 20 standard amino acids, for the hydrolysate fragments."""

WATER = 18.01528
# Average residue masses (Da), i.e. amino acid minus water.
RESIDUE_MASS = {
    "G": 57.0519, "A": 71.0788, "S": 87.0782, "P": 97.1167, "V": 99.1326,
    "T": 101.1051, "C": 103.1388, "L": 113.1594, "I": 113.1594, "N": 114.1038,
    "D": 115.0886, "Q": 128.1307, "K": 128.1741, "E": 129.1155, "M": 131.1926,
    "H": 137.1411, "F": 147.1766, "R": 156.1875, "Y": 163.1760, "W": 186.2132,
}  # fmt: skip


def molecular_weight(peptide: str) -> float:
    return sum(RESIDUE_MASS[a] for a in peptide) + WATER
