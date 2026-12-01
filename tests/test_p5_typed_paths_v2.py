import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_typed_paths_v2 import url_role


def test_missing_metadata_heading_does_not_make_a_share_icon_task_content():
    url='https://example.org/share.png'
    truncated='The following text is visible in the viewport:\nSearch result\n[excerpt]\n    "og:image": "'+url+'",\n"og:type": "website"'
    assert url_role(truncated,url)=='metadata'
    assert url_role(truncated.replace('Search result','Evidence image '+url),url)=='content'
    assert url_role('The web browser is open to the page [Diagram]('+url+').\n'+truncated,url)=='content'
    assert url_role(None,url)=='unknown'
