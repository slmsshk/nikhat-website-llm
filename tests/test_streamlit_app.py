import sys
import unittest
from types import ModuleType
from unittest.mock import Mock, patch

import streamlit_app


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
    @patch("streamlit_app.load_model")
    def test_returns_generated_text(self, load_model: Mock) -> None:
        model = Mock(return_value=[{"generated_text": "  A short answer.  "}])
        load_model.return_value = model

        answer = streamlit_app.generate_answer("test prompt")

        self.assertEqual(answer, "A short answer.")
        model.assert_called_once_with(
            "test prompt",
            max_new_tokens=streamlit_app.MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.25,
            top_p=0.9,
            return_full_text=False,
        )

    @patch("streamlit_app.load_model")
    def test_rejects_empty_generation(self, load_model: Mock) -> None:
        load_model.return_value = Mock(return_value=[{"generated_text": "  "}])

        with self.assertRaisesRegex(RuntimeError, "empty response"):
            streamlit_app.generate_answer("test prompt")


if __name__ == "__main__":
    unittest.main()
