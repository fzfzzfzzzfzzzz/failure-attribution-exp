import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_observation_formats import rendered_observation


def test_equivalent_browser_renderers():
    assert rendered_observation('I clicked a link.\n\nThe web browser is open to the page [Title](https://example.org).\nThe viewport shows 20% of the webpage.')
    assert rendered_observation('I clicked a link.\n\nHere is a screenshot of [Title](https://example.org). The viewport shows 20% of the webpage.')


def test_plan_mentions_and_quoted_examples_are_not_receipts():
    for text in ['Please return a screenshot of the page.','Here is a screenshot of [Title](https://example.org).',
        'Example: Here is a screenshot of [Title](https://example.org). The viewport shows 20%.',
        '> Here is a screenshot of [Title](https://example.org). The viewport shows 20%.']:
        assert not rendered_observation(text)
