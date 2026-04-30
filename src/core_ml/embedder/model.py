import gc
import torch
import asyncio
from typing import List
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase, AutoTokenizer
from optimum.onnxruntime import ORTModelForFeatureExtraction


class EmbeddingService:
    def __init__(self):
        self._tokenizer = None
        self._model = None

    # @classmethod
    def initialize(self, embeddingModel: str):
        if self._model is None:
            self._tokenizer = AutoTokenizer.from_pretrained(embeddingModel)

            self._model = ORTModelForFeatureExtraction.from_pretrained(
                embeddingModel,
                subfolder="onnx",
                file_name="model.onnx",
                provider="CPUExecutionProvider",
                trust_remote_code=True,
            )

    @staticmethod
    def _run_inference(model, inputs):
        with torch.no_grad():
            return model(**inputs)

    # @classmethod
    async def batchEmbedding(self, chunks: List[str]) -> List[List[float]]:
        inputs = self._tokenizer(
            chunks, padding=True, truncation=True, return_tensors="pt"
        )  # type: ignore

        outputs = await asyncio.to_thread(self._run_inference, self._model, inputs)

        last_hidden_state = outputs.last_hidden_state
        sequence_lengths = inputs.attention_mask.sum(dim=1) - 1
        pooled_embeddings = last_hidden_state[
            torch.arange(last_hidden_state.size(0)), sequence_lengths
        ]
        pooled_embeddings = pooled_embeddings[:, :768]
        normalized_embeddings = F.normalize(pooled_embeddings, p=2, dim=1)
        return normalized_embeddings.tolist()

    def teardown(self):
        del self._tokenizer
        del self._model
        self._model = None
        self._tokenizer = None
        gc.collect()