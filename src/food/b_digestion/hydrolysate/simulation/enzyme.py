from functools import lru_cache
import json
from pathlib import Path
from typing import ClassVar
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Enzyme(BaseModel):
    model_config = ConfigDict(extra="ignore")

    pair_weights: dict[str, dict[str, float]] = Field(
        description="MEROPS weight w[P1][P1'] in [0, 1] for each ordered residue pair"
    )
    k_ref: float
    k_d: float | None = None
    pKa: tuple[float, float]
    k_d_ref: float | None = None
    E_a: float
    E_d: float | None = None

    T_ref: ClassVar[float] = 310.15
    R: ClassVar[float] = 8.314462618

    @model_validator(mode="after")
    def _require_k_d_or_arrhenius_params(self):
        if self.k_d is None and (self.k_d_ref is None or self.E_d is None):
            raise ValueError("provide k_d, or both k_d_ref and E_d")
        return self

    def _temp_factor(self, temp: float):
        return np.exp((-self.E_a / self.R) * (1 / temp - 1 / self.T_ref))

    def _pH_factor(self, pH: float):
        return 1 / (
            1 + np.power(10, (self.pKa[0] - pH)) + np.power(10, pH - self.pKa[1])
        )

    def bond_weights(self, protein: str) -> np.ndarray:
        """MEROPS weight of every peptide bond; entry i is the bond after residue i."""
        return np.array([self.pair_weights[a][b] for a, b in zip(protein, protein[1:])])

    def _k_d_at(self, temp: float):
        if self.k_d is not None:
            return self.k_d
        return self.k_d_ref * np.exp(
            (-self.E_d / self.R) * (1 / temp - 1 / self.T_ref)
        )

    def cleavage_probability(
        self, protein: str, temp: float, pH: float, time: float, E_0: float, S_0: float
    ) -> np.ndarray:
        """Per-bond cleavage probability; temp in kelvin, time in min, dose = E_0 / S_0."""
        k_d = self._k_d_at(temp)
        exposure = time if k_d == 0 else -np.expm1(-k_d * time) / k_d
        integrated_rate = (
            self.k_ref
            * (E_0 / S_0)
            * exposure
            * self._temp_factor(temp)
            * self._pH_factor(pH)
        )
        return -np.expm1(-self.bond_weights(protein) * integrated_rate)

    def degree_of_hydrolysis(self, protein, temp, pH, time, E_0, S_0):
        return self.cleavage_probability(protein, temp, pH, time, E_0, S_0).mean()


PARAMETERS_PATH = Path(__file__).resolve().parent / "parameters.json"  # fitted constants and MEROPS pair weights of pepsin, trypsin and chymotrypsin


@lru_cache
def load_proteases(path: Path = PARAMETERS_PATH) -> dict[str, Enzyme]:
    enzymes = json.loads(path.read_text())["enzymes"]
    return {
        name: Enzyme(
            pair_weights=e["pair_weights"],
            k_ref=e["parameters"]["k_ref"],
            k_d_ref=e["parameters"]["kd_ref"],
            E_a=e["parameters"]["Ea"],
            E_d=e["parameters"]["Ed"],
            pKa=(e["parameters"]["pKa1"], e["parameters"]["pKa2"]),
        )
        for name, e in enzymes.items()
    }


PROTEASES = load_proteases()
