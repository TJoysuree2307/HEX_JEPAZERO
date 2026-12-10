from pathlib import Path

from agents.HexZero.HexZeroAgent import HexZeroAgent
from src.Colour import Colour


_CHECKPOINT_DIR = Path(__file__).resolve().parent


class JEPAAgent(HexZeroAgent):
    def __init__(
        self, colour: Colour, weights_path: str | Path = _CHECKPOINT_DIR / "jepa_epoch4.pt",
        **kwargs,
    ) -> None:
        super().__init__(colour, weights_path=weights_path, **kwargs)
