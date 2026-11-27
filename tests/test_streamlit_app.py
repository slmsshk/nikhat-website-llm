from collections.abc import Iterator
import sys
import unittest
from queue import Queue
from types import ModuleType
from unittest.mock import Mock, patch

import streamlit_app


class FakeTextIteratorStreamer:
    _END = object()

    def __init__(self, tokenizer: object, **kwargs: object) -> None:
        self.tokenizer = tokenizer
        self.options = kwargs
        self._queue: Queue[object] = Queue()

    def __iter__(self) -> Iterator[str]:
        while True:
            item = self._queue.get()
            if item is self._END:
                return
            if isinstance(item, str):
                yield item

    def put(self, text: str) -> None:
        self._queue.put(text)

    def end(self) -> None:
        self._queue.put(self._END)


class FakeModel:
    def __init__(self, chunks: list[str], error: Exception | None = None) -> None:
        self.tokenizer = object()
        self.chunks = chunks
        self.error = error
        self.prompt = ""
        self.settings: tuple[int, int, bool] | None = None

    def __call__(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        max_time: int,
        do_sample: bool,
        streamer: FakeTextIteratorStreamer,
    ) -> None:
        self.prompt = prompt
        self.settings = (max_new_tokens, max_time, do_sample)
        if self.error:
            raise self.error
        for chunk in self.chunks:
            streamer.put(chunk)
        streamer.end()


class LoadModelTests(unittest.TestCase):
    def test_uses_current_dtype_option(self) -> None:
        transformers = ModuleType("transformers")
        pipeline = Mock(return_value=object())
        setattr(transformers, "pipeline", pipeline)
        streamlit_app.load_model.clear()
        try:
            with (
                patch("streamlit_app.get_hf_token", return_value=None),
                patch.dict(sys.modules, {"transformers": transformers}),
            ):
                model = streamlit_app.load_model()
        finally:
            streamlit_app.load_model.clear()

        self.assertIs(model, pipeline.return_value)
        pipeline.assert_called_once_with(
            "text-generation",
            model=streamlit_app.MODEL_ID,
            device_map="auto",
            dtype="auto",
        )


class GenerateAnswerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.transformers = ModuleType("transformers")
        setattr(self.transformers, "TextIteratorStreamer", FakeTextIteratorStreamer)

    def test_streams_generated_text_with_a_bounded_call(self) -> None:
        model = FakeModel(["A short ", "answer."])
        with patch.dict(sys.modules, {"transformers": self.transformers}):
            answer = "".join(streamlit_app.generate_answer("test prompt", model))

        self.assertEqual(answer, "A short answer.")
        self.assertEqual(model.prompt, "test prompt")
        self.assertEqual(
            model.settings,
            (
                streamlit_app.MAX_NEW_TOKENS,
                streamlit_app.MAX_GENERATION_SECONDS,
                False,
            ),
        )

    def test_rejects_empty_generation(self) -> None:
        model = FakeModel([])
        with patch.dict(sys.modules, {"transformers": self.transformers}):
            with self.assertRaisesRegex(RuntimeError, "empty response"):
                list(streamlit_app.generate_answer("test prompt", model))

    def test_surfaces_generation_errors(self) -> None:
        model = FakeModel([], RuntimeError("generation failed"))
        with patch.dict(sys.modules, {"transformers": self.transformers}):
            with self.assertRaisesRegex(RuntimeError, "generation failed"):
                list(streamlit_app.generate_answer("test prompt", model))


if __name__ == "__main__":
    unittest.main()
