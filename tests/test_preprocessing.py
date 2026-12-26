from PIL import Image

from src.preprocessing import open_upright


def test_open_upright_applies_exif_rotation(tmp_path) -> None:
    exif = Image.Exif()
    exif[274] = 6  # orientation: rotate 90 degrees to display
    path = tmp_path / "sideways.jpg"
    Image.new("RGB", (40, 20)).save(path, exif=exif)
    assert open_upright(path).size == (20, 40)
