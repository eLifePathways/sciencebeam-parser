"""How a proxy fixes the profile with `X-ScienceBeam-Fixed-Profile`."""
from unittest.mock import MagicMock

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
import pytest

from sciencebeam_parser.app.profiles import (
    FIXED_PROFILE_HEADER_NAME,
    ProfileNotSelectableError
)
from sciencebeam_parser.service.api.dependencies import get_profile_bundle


FIXED_PROFILE_NAME = 'fixed'
OTHER_PROFILE_NAME = 'other'

FIXED = {FIXED_PROFILE_HEADER_NAME: FIXED_PROFILE_NAME}


@pytest.fixture(name='profile_registry_mock')
def _profile_registry_mock() -> MagicMock:
    return MagicMock(name='profile_registry')


@pytest.fixture(name='test_client')
def _test_client(profile_registry_mock: MagicMock) -> TestClient:
    app = FastAPI()
    app.state.sciencebeam_parser = MagicMock(profile_registry=profile_registry_mock)

    @app.get('/profile', dependencies=[Depends(get_profile_bundle)])
    def _get_profile() -> None:
        pass

    return TestClient(app)


def test_should_serve_the_profile_the_header_fixes(
    test_client: TestClient, profile_registry_mock: MagicMock
):
    response = test_client.get('/profile', headers=FIXED)
    assert response.status_code == 200
    profile_registry_mock.get_bundle.assert_called_with(FIXED_PROFILE_NAME)


@pytest.mark.parametrize('query', [
    'profile=' + FIXED_PROFILE_NAME,
    'profile=' + OTHER_PROFILE_NAME + '&profile=' + FIXED_PROFILE_NAME,
    '&' * 20000 + 'profile=' + FIXED_PROFILE_NAME,
], ids=['alone', 'other-then-repeated', 'after-20000-empty-parameters'])
def test_should_accept_a_profile_parameter_that_repeats_the_fixed_one(
    test_client: TestClient, profile_registry_mock: MagicMock, query: str
):
    response = test_client.get('/profile?' + query, headers=FIXED)
    assert response.status_code == 200
    profile_registry_mock.get_bundle.assert_called_with(FIXED_PROFILE_NAME)


@pytest.mark.parametrize('query', [
    'profile=' + OTHER_PROFILE_NAME,
    'profile=',
    'profile=' + FIXED_PROFILE_NAME + '&profile=' + OTHER_PROFILE_NAME,
    '&' * 20000 + 'profile=' + OTHER_PROFILE_NAME,
], ids=['other', 'empty', 'repeated-then-other', 'after-20000-empty-parameters'])
def test_should_refuse_a_profile_parameter_that_differs(
    test_client: TestClient, profile_registry_mock: MagicMock, query: str
):
    response = test_client.get('/profile?' + query, headers=FIXED)
    assert response.status_code == 400
    assert 'may only repeat it' in response.json()['detail']
    profile_registry_mock.get_bundle.assert_not_called()


def test_should_refuse_a_header_that_names_no_profile(
    test_client: TestClient, profile_registry_mock: MagicMock
):
    response = test_client.get('/profile', headers={FIXED_PROFILE_HEADER_NAME: ''})
    assert response.status_code == 400
    profile_registry_mock.get_bundle.assert_not_called()


def test_should_refuse_a_fixed_profile_the_deployment_does_not_serve(
    test_client: TestClient, profile_registry_mock: MagicMock
):
    profile_registry_mock.get_bundle.side_effect = ProfileNotSelectableError(
        f"Profile {OTHER_PROFILE_NAME!r} is not selectable."
    )
    response = test_client.get(
        '/profile', headers={FIXED_PROFILE_HEADER_NAME: OTHER_PROFILE_NAME}
    )
    assert response.status_code == 400
