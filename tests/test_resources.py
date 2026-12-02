import os
from unittest import TestCase

from PyQt5.QtWidgets import QApplication

from libs import resources  # noqa: F401 - registers the compiled Qt assets.
from libs.utils import new_icon


class TestIconResources(TestCase):

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        cls.app = QApplication.instance() or QApplication([])

    def test_ai_annotate_icons_are_compiled_and_renderable(self):
        # Keep the .svg suffix in the resource alias so Qt selects its SVG
        # image plugin when QIcon renders the embedded data.
        rendered_images = {}
        for resource_name in (
                'ai-annotate.svg', 'ai-annotate-active.svg'):
            with self.subTest(resource_name=resource_name):
                icon = new_icon(resource_name)
                self.assertFalse(icon.isNull())
                pixmap = icon.pixmap(48, 48)
                self.assertFalse(pixmap.isNull())
                self.assertGreater(pixmap.width(), 0)
                self.assertGreater(pixmap.height(), 0)
                rendered_images[resource_name] = pixmap.toImage()

        self.assertNotEqual(
            rendered_images['ai-annotate.svg'],
            rendered_images['ai-annotate-active.svg'])
