import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_request_coverage import is_request


def test_explicit_requests_and_addressees():
    for text in ['Please fetch the report.','Worker, please identify the edition.','Search for the article.','Find out the author.','Determine its date.']:
        assert is_request(text)


def test_observations_and_embedded_quotations_are_not_dispatch():
    for text in ['I typed "please identify the author".','The page says: search for results.','"Please fetch the report."','```python\nprint(1)\n```','We found the author.']:
        assert not is_request(text)
