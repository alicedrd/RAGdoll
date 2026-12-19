from pydantic import BaseModel, RootModel


class GoldenDatasetElement(BaseModel):
    id: int
    category: str
    question: str
    ground_truth: str

class GoldenDataset(RootModel[list[GoldenDatasetElement]]):
    pass