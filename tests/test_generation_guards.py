import unittest
from types import SimpleNamespace

import torch

from omnivoice.models.omnivoice import OmniVoice, VoiceClonePrompt


class GenerationGuardTests(unittest.TestCase):
    def test_cached_prompt_is_revalidated_before_duration_estimation(self) -> None:
        harness_type = type(
            "OmniVoiceHarness",
            (),
            {
                "audio_tokenizer": SimpleNamespace(
                    config=SimpleNamespace(frame_rate=12.5)
                ),
                "_ensure_list": OmniVoice._ensure_list,
            },
        )
        prompt = VoiceClonePrompt(
            ref_audio_tokens=torch.zeros((1, 181), dtype=torch.long),
            ref_text="xin chao",
            ref_rms=0.1,
        )

        with self.assertRaisesRegex(ValueError, "quality limit is 10 seconds"):
            OmniVoice._preprocess_all(
                harness_type(),
                text="Day la van ban muc tieu",
                voice_clone_prompt=prompt,
            )

    def test_generation_checkpoint_can_interrupt_before_model_work(self) -> None:
        class StopGeneration(Exception):
            pass

        def stop() -> None:
            raise StopGeneration

        with self.assertRaises(StopGeneration):
            OmniVoice.generate(
                object(),
                text="hello",
                generation_checkpoint=stop,
            )


if __name__ == "__main__":
    unittest.main()
