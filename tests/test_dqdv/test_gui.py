import json
import pytest

pytest.importorskip('dash')
pytest.importorskip('flask')


@pytest.fixture
def client():
    from ampworks.dqdv.gui_files._gui import app
    return app.server.test_client()


def _upload_payload(client, prop_id):
    resp = client.get('/_dash-dependencies', headers={'Host': '127.0.0.1:8050'})
    assert resp.status_code == 200
    deps = resp.get_json()
    cb = next(
        d for d in deps
        if any('"upload"' in i['id'] for i in d['inputs'])
    )

    outs = []
    for o in cb['output'][2:-2].split('...'):
        cid, prop = o.rsplit('.', 1)
        outs.append({'id': cid, 'property': prop})

    return {
        'output': cb['output'],
        'outputs': outs,
        'inputs': [[
            {'id': {'index': k, 'type': 'upload'}, 'property': 'contents',
             'value': None}
            for k in ('neg', 'pos', 'cell')
        ]],
        'state': [
            {'id': 'neg-slider', 'property': 'value', 'value': [0.1, 0.9]},
            {'id': 'pos-slider', 'property': 'value', 'value': [0.1, 0.9]},
            {'id': 'flags', 'property': 'data',
             'value': {'neg': False, 'pos': False, 'cell': False}},
        ],
        'changedPropIds': [prop_id],
    }


@pytest.mark.parametrize('host', [
    '127.0.0.1:8050',
    '127.0.0.1',
    'localhost:8050',
    'LOCALHOST:8050',
    '[::1]:8050',
    '[::1]',
])
def test_allows_loopback_hosts(client, host):
    resp = client.get('/_dash-dependencies', headers={'Host': host})
    assert resp.status_code == 200


@pytest.mark.parametrize('host', [
    'rebind.attacker.test:8050',
    '127.0.0.1.evil.com:8050',
    '127.0.0.1@evil.com:8050',
    'evil.com',
])
def test_blocks_non_loopback_hosts(client, host):
    resp = client.get('/_dash-dependencies', headers={'Host': host})
    assert resp.status_code == 403


def test_blocks_non_loopback_origin(client):
    resp = client.get(
        '/_dash-dependencies',
        headers={
            'Host': '127.0.0.1:8050',
            'Origin': 'http://rebind.attacker.test:8050',
        },
    )
    assert resp.status_code == 403

    resp_ok = client.get(
        '/_dash-dependencies',
        headers={
            'Host': '127.0.0.1:8050',
            'Origin': 'http://127.0.0.1:8050',
        },
    )
    assert resp_ok.status_code == 200


def test_upload_callback_does_not_eval_prop_id(client, tmp_path):
    marker = tmp_path / 'pwned'
    marker_expr = '+'.join(f'chr({ord(c)})' for c in str(marker))
    payload = _upload_payload(
        client,
        f"getattr(open({marker_expr}, 'w'), 'write')('x').contents",
    )
    resp = client.post(
        '/_dash-update-component',
        data=json.dumps(payload),
        headers={
            'Host': '127.0.0.1:8050',
            'Content-Type': 'application/json',
        },
    )
    assert resp.status_code == 200
    assert not marker.exists()


def test_upload_callback_valid_trigger(client):
    payload = _upload_payload(
        client,
        '{"index":"neg","type":"upload"}.contents',
    )
    resp = client.post(
        '/_dash-update-component',
        data=json.dumps(payload),
        headers={
            'Host': '127.0.0.1:8050',
            'Content-Type': 'application/json',
        },
    )
    assert resp.status_code == 200
