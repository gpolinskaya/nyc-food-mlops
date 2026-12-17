from pipeline.ci_gate import approved, score


def test_release_threshold():
    assert approved(10)
    assert not approved(9)


def test_failed_case_blocks_release():
    cases = [dict(id=str(i), expected=422) for i in range(10)]
    rows = [dict(c, request_id='test', status=422, actual=422, ok=True) for c in cases]
    rows[-1].update(status=200, actual=[], ok=False)
    assert not approved(score(cases, rows))
