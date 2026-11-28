"""Regression tests for classified-result integration in main.py."""

import unittest

from main import _replace_page_elements, compute_statistics


class MainIntegrationTests(unittest.TestCase):
    def test_complete_classified_list_replaces_page_elements(self):
        page = {"page": 8, "width": 600, "height": 800, "elements": [{"id": 1}, {"id": 2}]}
        classified = [{"id": 1}, {"id": 2}, {"id": "2::table-2"}]
        page_results = {7: page}

        _replace_page_elements(page_results, 7, classified)

        self.assertIs(page["elements"], classified)
        self.assertEqual(len(page["elements"]), 3)

    def test_synthetic_table_does_not_inflate_drawing_clusters(self):
        results = {
            "pages": [{
                "page": 8,
                "width": 600,
                "height": 800,
                "elements": [
                    {"id": "drawing", "source": "pymupdf_drawing"},
                    {
                        "id": "drawing::table-2",
                        "source": "pymupdf_drawing",
                        "source_element_id": "drawing",
                        "classification": {"type": "table"},
                    },
                    {"id": "text", "source": "pymupdf_text"},
                ],
            }]
        }

        stats = compute_statistics(results)

        self.assertEqual(stats["pages"][0]["drawing_clusters"], 1)
        self.assertEqual(stats["pages"][0]["total_elements"], 3)

    def test_single_table_drawing_remains_a_drawing_cluster(self):
        results = {
            "pages": [{
                "page": 7,
                "width": 600,
                "height": 800,
                "elements": [{
                    "id": "drawing",
                    "source": "pymupdf_drawing",
                    "classification": {"type": "table"},
                }],
            }]
        }

        stats = compute_statistics(results)

        self.assertEqual(stats["pages"][0]["drawing_clusters"], 1)


if __name__ == "__main__":
    unittest.main()
