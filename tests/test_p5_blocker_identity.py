import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_blocker_identity import identify,resource,diagnose


def body(url,text):
    return f'The web browser is open to the page [Page]({url})\nThe viewport shows 100%\nThe following text is visible in the viewport:\n{text}\nThe following metadata was extracted from the webpage:\n'


def state(entries):
    return 'Task:\nFind a public fact.\n\nObserved excerpts in execution order:\n\n'+''.join(f'{step} | Agent web\n{content}\n\n' for step,content in entries)+'\n\nInferred producer-to-consumer dependencies.\n'


def test_metadata_and_article_mentions_are_not_error_observations():
    assert not identify('The following metadata was extracted from the webpage:\nAccess denied')
    assert not identify(body('https://a.test/','This article describes a 404 not found error.'))
    assert identify(body('https://a.test/','One last step\nPlease solve the challenge below to continue'))[0]['kind']=='human_challenge'


def test_resource_identity_preserves_query_but_ignores_fragment():
    assert resource('HTTPS://A.TEST/?q=x#one')==resource('https://a.test/?q=x#two')
    assert resource('https://a.test/?q=x')!=resource('https://a.test/?q=y')


def test_same_block_is_carried_but_possible_recovery_vetoes():
    first=body('https://a.test/','One last step\nPlease solve the challenge below to continue')
    entries=[('s0001',first),('s0003','The CAPTCHA prevents collecting the fact.')]
    assert diagnose(state(entries),'s0003',['s0001','s0003'])['carried_block']=='s0001'
    entries.insert(1,('s0002',body('https://a.test/','A public page with observable content now.')))
    assert diagnose(state(entries),'s0003',['s0001','s0003'])['reason']=='possible_access_recovery'


def test_multiple_resources_and_missing_carry_abstain():
    first=body('https://a.test/','403 Forbidden')
    second=body('https://b.test/','403 Forbidden')
    assert diagnose(state([('s0001',first),('s0002',second),('s0003','403')]),'s0003',['s0001','s0003'])['reason']=='ambiguous_error_identity'
    assert diagnose(state([('s0001',first),('s0003','The answer is a name.')]),'s0003',['s0001','s0003'])['carried_block']=='s0003'
