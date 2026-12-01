"""Tests for the scene overlay drawing (T-071).

Every picture is built in memory: the sandbox refuses writes into folders made
by ``tempfile.mkdtemp``, so no test uses a temporary directory.
"""

from io import BytesIO
import pathlib
import unittest

from PIL import Image

from robot_planner.scene_overlay import render_scene

SOURCE_COLOR = (60, 90, 120)


def _image_bytes(width: int, height: int) -> bytes:
    image = Image.new("RGB", (width, height), SOURCE_COLOR)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _decoded(data: bytes) -> Image.Image:
    image = Image.open(BytesIO(data))
    image.load()
    return image


def _near_white(image: Image.Image, left: int, top: int, right: int, bottom: int) -> int:
    count = 0
    for x in range(left, right):
        for y in range(top, bottom):
            red, green, blue = image.getpixel((x, y))
            if red >= 200 and green >= 200 and blue >= 200:
                count += 1
    return count


class RenderSceneTest(unittest.TestCase):
    def test_mixed_scene_is_drawn_after_scaling(self):
        data = _image_bytes(1600, 1200)
        candidates = [
            {"candidate_id": "candidate-3", "bbox_px": [60, 120, 160, 120]},
            {"candidate_id": "candidate-5", "bbox_px": [400, 300, 100, 80]},
            {"candidate_id": "candidate-7", "bbox_px": [1200, 800, 120, 100], "clipped": True},
        ]
        result = render_scene(
            data,
            candidates,
            region=[0.05, 0.05, 0.9, 0.9],
            labels={"candidate-3": "Krytka 0.93", "candidate-5": "size"},
            pick_px=(450, 340),
            max_width=800,
        )

        image = _decoded(result)
        self.assertEqual(image.format, "PNG")
        self.assertEqual(image.size, (800, 600))

        # A candidate box edge is green, the clipped one orange.
        self.assertEqual(image.getpixel((70, 60)), (0, 190, 0))
        self.assertEqual(image.getpixel((210, 150)), (0, 190, 0))
        self.assertEqual(image.getpixel((630, 400)), (255, 140, 0))
        # The region border is yellow and differs from the source there.
        self.assertEqual(image.getpixel((40, 100)), (255, 214, 0))
        self.assertNotEqual(image.getpixel((40, 100)), SOURCE_COLOR)
        # The pick point is red at the mapped centre.
        self.assertEqual(image.getpixel((225, 170)), (220, 32, 32))
        # The label above candidate 3 contains white text.
        self.assertGreater(_near_white(image, 30, 36, 200, 60), 0)

    def test_image_below_max_width_is_not_enlarged(self):
        data = _image_bytes(320, 200)
        result = render_scene(
            data,
            [{"candidate_id": "candidate-1", "bbox_px": [20, 20, 40, 30]}],
            max_width=1000,
        )
        image = _decoded(result)
        self.assertEqual(image.size, (320, 200))
        self.assertEqual(image.getpixel((40, 20)), (0, 190, 0))

    def test_empty_candidates_change_nothing(self):
        data = _image_bytes(200, 150)
        result = render_scene(data, [])
        image = _decoded(result)
        self.assertEqual(image.size, (200, 150))
        self.assertEqual(image.getpixel((100, 75)), SOURCE_COLOR)
        # A short max_width still produces a scaled picture.
        scaled = _decoded(render_scene(data, [], max_width=64))
        self.assertEqual(scaled.size, (64, 48))

    def test_slovak_label_renders(self):
        data = _image_bytes(480, 320)
        result = render_scene(
            data,
            [
                {
                    "candidate_id": "candidate-3",
                    "bbox_px": [80, 100, 160, 100],
                }
            ],
            labels={"candidate-3": "Krytka č. 3, ôsma ľavá ťažká"},
        )
        image = _decoded(result)
        self.assertEqual(image.size, (480, 320))
        self.assertGreater(_near_white(image, 80, 70, 320, 100), 0)

    def test_candidate_id_without_a_number_still_labels(self):
        data = _image_bytes(240, 180)
        result = render_scene(
            data,
            [{"candidate_id": "part", "bbox_px": [40, 40, 60, 40]}],
            labels={"part": "size"},
        )
        self.assertEqual(_decoded(result).size, (240, 180))

    def test_pick_point_outside_the_image_is_not_drawn(self):
        data = _image_bytes(240, 180)
        result = render_scene(
            data,
            [{"candidate_id": "candidate-1", "bbox_px": [40, 40, 60, 40]}],
            pick_px=(-5, -5),
        )
        image = _decoded(result)
        self.assertEqual(image.size, (240, 180))
        self.assertEqual(image.getpixel((0, 0)), SOURCE_COLOR)

    def test_max_width_errors(self):
        data = _image_bytes(300, 200)
        for max_width in (63, 0, -10):
            with self.subTest(max_width=max_width):
                with self.assertRaises(ValueError):
                    render_scene(data, [], max_width=max_width)
        with self.assertRaises(ValueError):
            render_scene(data, [], max_width=100.0)

    def test_bbox_errors(self):
        data = _image_bytes(200, 150)
        boxes = [
            [10, 10, 30],
            "not a box",
            [-1, 10, 30, 10],
            [10, -1, 30, 10],
            [10, 10, 0, 10],
            [10, 10, 30, 0],
            [10, 10, 30.0, 10],
            [10, 10, True, 10],
            [190, 10, 30, 10],
            [10, 140, 30, 20],
        ]
        for box in boxes:
            with self.subTest(box=box):
                with self.assertRaises(ValueError):
                    render_scene(
                        data,
                        [{"candidate_id": "candidate-1", "bbox_px": box}],
                    )

    def test_region_errors(self):
        data = _image_bytes(200, 150)
        regions = [
            [1.1, 0.1, 0.5, 0.5],
            [-0.1, 0.1, 0.5, 0.5],
            [0.1, 0.1, 0.95, 0.5],
            [0.1, 0.1, 0.5],
            [0.1, 0.1, 0.5, float("nan")],
            ["0.1", 0.1, 0.5, 0.5],
        ]
        for region in regions:
            with self.subTest(region=region):
                with self.assertRaises(ValueError):
                    render_scene(data, [], region=region)

    def test_unreadable_image_errors(self):
        for data in (b"not an image", b""):
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    render_scene(data, [])
        with self.assertRaises(ValueError):
            render_scene(pathlib.Path("missing-scene-overlay-image.png"), [])


if __name__ == "__main__":
    unittest.main()
