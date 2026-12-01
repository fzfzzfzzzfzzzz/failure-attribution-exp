import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_typed_paths import url_role, reachable


def test_metadata_is_not_content_unless_actually_used():
    url='https://example.org/share.png'
    assert url_role('"og:image": "'+url+'"',url)=='metadata'
    assert url_role('The following text is visible in the viewport:\nEvidence image '+url+'\nThe following metadata was extracted from the webpage:\n"og:image": "'+url+'"',url)=='content'
    assert url_role('The web browser is open to the page [Diagram]('+url+').\n"og:image": "'+url+'"',url)=='content'
    assert url_role(None,url)=='unknown'
    assert url_role('A discussion of icons.',url)=='unknown'


def test_paths_keep_direction_and_require_every_edge():
    ee=[dict(source='a',target='b',accepted=True),dict(source='b',target='c',accepted=False)]
    assert reachable(ee,'a','c',False)
    assert not reachable(ee,'a','c',True)
    assert not reachable(ee,'c','a',False)
    assert reachable(ee,'a','b',True)
