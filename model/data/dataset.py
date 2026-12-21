"""Turn the selected pairs into PyTorch examples."""

from torch import Tensor, float32, tensor
from torch.utils.data import Dataset

from model.audio.preprocessing import AudioPreprocessor
from model.data.layout import DatasetSplit, PairRow

Example = tuple[Tensor, Tensor]


class RIRSpoofDataset(Dataset[Example]):
    """Read each recording only when its batch is needed."""

    def __init__(
        self, split: DatasetSplit, rows: list[PairRow], mode: str
    ) -> None:
        # Keep the original order of examples for seeded training runs.
        self.files = sorted(split.real / row["real_file"] for row in rows)
        self.files += sorted(
            split.spoofed / row["spoofed_file"] for row in rows
        )
        self.preprocessor = AudioPreprocessor(mode)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> Example:
        """The first half are physical recordings, the second half spoofs."""

        spoofed = index >= len(self.files) // 2
        return self.preprocessor(self.files[index]), tensor(
            spoofed, dtype=float32
        )
