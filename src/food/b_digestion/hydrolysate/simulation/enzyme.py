from functools import lru_cache
import hashlib
import json
import re
from pathlib import Path
from typing import ClassVar
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from food.b_digestion.purified_peptide.rules import BUILTIN_ENZYMES as EXPASY

# Expasy site rules per enzyme as (highest pH, regex on P1); a bond that no rule marks as a site has weight 0.
# Trypsin adds the Expasy blocked contexts (D-K-D, C-K-D/H/Y, C-R-K, R-R-H/R) to the repo's rule.
_TRYPSIN_BLOCKED = r"(?<=[CD])K(?=D)|(?<=C)K(?=[HY])|(?<=C)R(?=K)|(?<=R)R(?=[HR])"
SITE_RULES: dict[str, tuple[tuple[float, str], ...]] = {
    "pepsin": ((2.0, EXPASY["pepsin_ph1.3"].pattern), (float("inf"), EXPASY["pepsin_ph2.0"].pattern)),
    "trypsin": ((float("inf"), f"(?!{_TRYPSIN_BLOCKED})(?:{EXPASY['trypsin'].pattern})"),),
    "chymotrypsin": ((float("inf"), EXPASY["chymotrypsin_high"].pattern),),
}


class Enzyme(BaseModel):
    model_config = ConfigDict(extra="ignore")

    pair_weights: dict[str, dict[str, float]] = Field(
        description="MEROPS weight w[P1][P1'] in [0, 1] for each ordered residue pair"
    )
    site_rules: tuple[tuple[float, str], ...]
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

    def bond_weights(self, protein: str, pH: float) -> np.ndarray:
        """MEROPS weight of every Expasy site, 0 elsewhere; entry i is the bond after residue i."""
        pattern = next(p for top, p in self.site_rules if pH <= top)
        site = np.zeros(len(protein) - 1)
        for m in re.finditer(pattern, protein):
            if m.start() < len(site):
                site[m.start()] = 1
        return site * np.array([self.pair_weights[a][b] for a, b in zip(protein, protein[1:])])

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
        return -np.expm1(-self.bond_weights(protein, pH) * integrated_rate)

    def degree_of_hydrolysis(self, protein, temp, pH, time, E_0, S_0):
        return self.cleavage_probability(protein, temp, pH, time, E_0, S_0).mean()


PARAMETERS_PATH = Path(__file__).resolve().parent / "parameters.json"  # fitted constants and MEROPS pair weights of pepsin, trypsin and chymotrypsin


@lru_cache
def load_proteases(path: Path = PARAMETERS_PATH) -> dict[str, Enzyme]:
    enzymes = json.loads(path.read_text())["enzymes"]
    return {
        name: Enzyme(
            pair_weights=e["pair_weights"],
            site_rules=SITE_RULES[name],
            k_ref=e["parameters"]["k_ref"],
            k_d_ref=e["parameters"]["kd_ref"],
            E_a=e["parameters"]["Ea"],
            E_d=e["parameters"]["Ed"],
            pKa=(e["parameters"]["pKa1"], e["parameters"]["pKa2"]),
        )
        for name, e in enzymes.items()
    }


PROTEASES = load_proteases()
MODEL_VERSION = hashlib.sha256(PARAMETERS_PATH.read_bytes() + json.dumps(SITE_RULES, sort_keys=True).encode()).hexdigest()[:12]  # the fitted constants and the Expasy site rules together
