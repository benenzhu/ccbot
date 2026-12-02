"""Tests for terminal screenshot and table PNG-8 rendering."""

import io

from PIL import Image

from ccbot.screenshot import render_table_image, text_to_image


async def test_text_to_image_returns_paletted_png_preserving_ansi_colors() -> None:
    sample = "\x1b[31mRED\x1b[0m \x1b[32mGREEN\x1b[0m \x1b[34mBLUE\x1b[0m"
    data = await text_to_image(sample, with_ansi=True)

    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    img = Image.open(io.BytesIO(data))
    assert img.format == "PNG"
    assert img.mode == "P"

    colors = set(img.convert("RGB").get_flattened_data())
    # Distinct red, green, and blue foreground pixels survive quantization
    assert any(r > 180 and g < 80 and b < 80 for r, g, b in colors)
    assert any(g > 150 and r < 60 for r, g, b in colors)
    assert any(b > 170 and r < 80 for r, g, b in colors)


async def test_render_table_image_returns_paletted_png() -> None:
    data = await render_table_image(["Col A", "Col B"], [["1", "ok"], ["2", "✅"]])

    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    img = Image.open(io.BytesIO(data))
    assert img.format == "PNG"
    assert img.mode == "P"
