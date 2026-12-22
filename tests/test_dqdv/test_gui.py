import pytest

pytest.importorskip('dash')
pytest.importorskip('flask')


@pytest.fixture
def client():
    from ampworks.dqdv.gui_files._gui import app

    return app.server.test_client()


@pytest.mark.parametrize(
    'host',
    [
        '127.0.0.1:8050',
        '127.0.0.1',
        'localhost:8050',
        'LOCALHOST:8050',
    ],
)
def test_allows_loopback_hosts(client, host):
    resp = client.get('/_dash-dependencies', headers={'Host': host})
    assert resp.status_code == 200


@pytest.mark.parametrize(
    'host',
    [
        'rebind.attacker.test:8050',
        '127.0.0.1.evil.com:8050',
        '127.0.0.1@evil.com:8050',
        'evil.com',
    ],
)
def test_blocks_non_loopback_hosts(client, host):
    resp = client.get('/_dash-dependencies', headers={'Host': host})
    assert resp.status_code == 403


@pytest.mark.parametrize('route', ['/', '/dqdv-fitting', '/_dash-layout'])
def test_gui_routes_serve(route):
    from ampworks.dqdv.gui_files._gui import app

    client = app.server.test_client()
    assert client.get(route).status_code == 200
