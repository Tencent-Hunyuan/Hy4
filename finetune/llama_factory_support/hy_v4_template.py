"""
HYV4 chat template registration for LLaMA Factory.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

from llamafactory.data.template import ReasoningTemplate, register_template
from llamafactory.data.formatter import EmptyFormatter, StringFormatter
from llamafactory.data.mm_plugin import (
    BasePlugin,
    get_mm_plugin,
    register_mm_plugin,
)
from llamafactory.extras.constants import IMAGE_PLACEHOLDER

if TYPE_CHECKING:
    import torch
    from llamafactory.data.mm_plugin import MMProcessor, ImageInput, VideoInput, AudioInput


@dataclass
class HYV4VLPlugin(BasePlugin):
    """Multimodal plugin for HYV4-VL models in LLaMA Factory.

    Replaces <image> in messages with N copies of the real image placeholder
    token, where N = image_grid_thw.prod() / merge_length.
    """

    def _get_mm_inputs(self, images, videos, audios, processor):
        """Process images/videos through the HYV4VL image processor."""
        image_processor = getattr(processor, "image_processor", None)
        mm_inputs = {}
        if len(images) != 0 and image_processor is not None:
            images = self._regularize_images(
                images,
                image_max_pixels=getattr(processor, "image_max_pixels",
                    getattr(processor, "max_pixels", 4194304)),
                image_min_pixels=getattr(processor, "image_min_pixels",
                    getattr(processor, "min_pixels", 4096)),
            )["images"]
            mm_inputs.update(image_processor(images, return_tensors="pt"))
        if len(videos) != 0:
            video_processor = getattr(processor, "video_processor", image_processor)
            if video_processor is not None:
                videos_data = self._regularize_videos(
                    videos,
                    image_max_pixels=getattr(processor, "video_max_pixels", 256 * 256),
                    image_min_pixels=getattr(processor, "video_min_pixels", 16 * 16),
                    video_fps=getattr(processor, "video_fps", 2.0),
                    video_maxlen=getattr(processor, "video_maxlen", 128),
                )["videos"]
                import inspect
                if "videos" in inspect.signature(video_processor.preprocess).parameters:
                    mm_inputs.update(video_processor(videos=videos_data, return_tensors="pt"))
                else:
                    mm_inputs.update(video_processor(videos_data, return_tensors="pt"))
        return mm_inputs

    # Special token strings for image/video wrapping
    IMAGE_START = "<\uff5chy_image\u2581start:opensource\uff5c>"
    IMAGE_END = "<\uff5chy_image\u2581end:opensource\uff5c>"
    IMAGE_NEWLINE = "<\uff5chy_image\u2581newline:opensource\uff5c>"
    VIDEO_START = "<\uff5chy_video\u2581start:opensource\uff5c>"
    VIDEO_END = "<\uff5chy_video\u2581end:opensource\uff5c>"
    VIDEO_NEWLINE = "<\uff5chy_image\u2581newline:opensource\uff5c>"  # video reuses image newline token

    @staticmethod
    def _num_frame_tokens(grid_h, grid_w, merge_size):
        """Compute the number of tokens per frame, including one newline token per merged row.

        Must match HYV4VLProcessor._num_frame_tokens in transformers-hy4vl.
        """
        return (grid_h // merge_size) * (grid_w // merge_size + 1)

    def _build_frame_token_sequence(self, grid_h, grid_w, merge_size, pad_token, newline_token):
        """Build the token sequence for one frame with correct newline placement.

        For each merged row, emit (grid_w // merge_size) pad tokens followed by
        one newline token. This matches the layout produced by HYV4VLProcessor.
        """
        tokens_per_row = grid_w // merge_size
        num_rows = grid_h // merge_size
        parts = []
        for _ in range(num_rows):
            parts.append(pad_token * tokens_per_row)
            parts.append(newline_token)
        return "".join(parts)

    def process_messages(self, messages, images, videos, audios, processor):
        """Replace <image> placeholders with expanded image placeholder tokens."""
        self._validate_input(processor, images, videos, audios)
        self._validate_messages(messages, images, videos, audios)
        num_image_tokens, num_video_tokens = 0, 0
        messages = deepcopy(messages)
        image_processor = getattr(processor, "image_processor", None)
        merge_size = getattr(image_processor, "merge_size", 2)
        if self.expand_mm_tokens and (len(images) > 0 or len(videos) > 0):
            mm_inputs = self._get_mm_inputs(images, videos, audios, processor)
            image_grid_thw = mm_inputs.get("image_grid_thw", [])
            video_grid_thw = mm_inputs.get("video_grid_thw", [])
        else:
            image_grid_thw = [None] * len(images)
            video_grid_thw = [None] * len(videos)
        for message in messages:
            content = message["content"]
            while IMAGE_PLACEHOLDER in content:
                if self.expand_mm_tokens and num_image_tokens < len(image_grid_thw):
                    _, grid_h, grid_w = image_grid_thw[num_image_tokens]
                    image_seqlen = self._num_frame_tokens(grid_h, grid_w, merge_size)
                    replacement = self.image_token * image_seqlen
                else:
                    replacement = self.image_token
                content = content.replace(IMAGE_PLACEHOLDER, replacement, 1)
                num_image_tokens += 1
            if self.video_token is not None:
                from llamafactory.extras.constants import VIDEO_PLACEHOLDER
                while VIDEO_PLACEHOLDER in content:
                    if self.expand_mm_tokens and num_video_tokens < len(video_grid_thw):
                        grid_t, grid_h, grid_w = video_grid_thw[num_video_tokens]
                        video_seqlen = grid_t * self._num_frame_tokens(grid_h, grid_w, merge_size)
                        replacement = self.video_token * video_seqlen
                    else:
                        replacement = self.video_token
                    content = content.replace(VIDEO_PLACEHOLDER, replacement, 1)
                    num_video_tokens += 1
            message["content"] = content
        return messages


# Register the custom plugin
register_mm_plugin("hyv4_vl", HYV4VLPlugin)


# ---------------------------------------------------------------------------
# HYV4 (MoE, pure text) chat template
# ---------------------------------------------------------------------------

# The official chat_template.jinja always ends the leading system turn with the
# reasoning-mode marker, after any system prompt the sample provides.
HYV4_REASONING_MARKER = "<｜reasoning_mode:opensource｜>reasoning_effort:no_think"


@dataclass
class HYV4Template(ReasoningTemplate):
    """ReasoningTemplate that appends the reasoning-mode marker to the system turn.

    Using the marker as ``default_system`` drops it whenever a sample has its
    own system prompt, because LLaMA-Factory replaces the default instead of
    extending it.
    """

    def _encode(self, tokenizer, messages, system, tools):
        return super()._encode(tokenizer, messages, (system or "") + HYV4_REASONING_MARKER, tools)


register_template(
    name="hy_v4",
    template_class=HYV4Template,
    format_user=StringFormatter(slots=["<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>{{content}}<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>"]),
    format_assistant=StringFormatter(slots=["{{content}}<｜hy_end:opensource｜>"]),
    format_system=StringFormatter(slots=["<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>{{content}}<｜hy_end:opensource｜>"]),
    default_system="",
    format_prefix=EmptyFormatter(slots=[]),
    thought_words=("<think:opensource>", "</think:opensource>"),
    stop_words=["<｜hy_end:opensource｜>"],
    efficient_eos=False,
)

# ---------------------------------------------------------------------------
# HYV4-VL (Vision-Language) chat template
# ---------------------------------------------------------------------------

register_template(
    name="hy_v4_vl",
    template_class=HYV4Template,
    format_user=StringFormatter(slots=["<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>{{content}}<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>"]),
    format_assistant=StringFormatter(slots=["{{content}}<｜hy_end:opensource｜>"]),
    format_system=StringFormatter(slots=["<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>{{content}}<｜hy_end:opensource｜>"]),
    default_system="",
    format_prefix=EmptyFormatter(slots=[]),
    thought_words=("<think:opensource>", "</think:opensource>"),
    stop_words=["<｜hy_end:opensource｜>"],
    efficient_eos=False,
    mm_plugin=get_mm_plugin(
        name="hyv4_vl",
        image_token="<｜hy_image\u2581pad:opensource｜>",
        video_token="<｜hy_video\u2581pad:opensource｜>",
    ),
)
