"""
Pytest configuration and fixtures for Aetherfy Vectors SDK tests.

Provides common test fixtures and configuration for all test modules.
"""

import pytest
from unittest.mock import Mock, patch
from typing import Dict, Any, List

from aetherfy_vectors import AetherfyVectorsClient
from aetherfy_vectors.models import Collection, VectorConfig, DistanceMetric


# The workspace id the control plane would inject into an agent. Every
# collection lives in a workspace, so a client built with the default
# workspace="auto" outside an agent is refused; the suite runs as if inside
# one. Tests of that refusal clear the variable themselves.
TEST_WORKSPACE_ID = "11111111-2222-4333-8444-555555555555"


@pytest.fixture(autouse=True)
def _agent_workspace_id(monkeypatch):
    monkeypatch.setenv("AETHERFY_WORKSPACE_ID", TEST_WORKSPACE_ID)
    return TEST_WORKSPACE_ID


class Clock:
    """A fake monotonic clock; sleeping advances it and is recorded."""

    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture
def clock():
    """Time as a fake: nothing really sleeps, and every sleep is recorded in
    ``clock.slept``. A test that retries asserts the schedule against it."""
    c = Clock()
    with patch("aetherfy_vectors.utils.time.monotonic", c.monotonic), patch(
        "aetherfy_vectors.utils.time.sleep", c.sleep
    ):
        yield c


@pytest.fixture
def no_jitter():
    """The backoff without its jitter: retry_with_backoff scales each delay by
    ``0.5 + 0.5 * random.random()``, so 1.0 makes a wait exactly ``base * 2 **
    attempt``, which a test can assert."""
    with patch("aetherfy_vectors.utils.random.random", return_value=1.0):
        yield


@pytest.fixture
def api_key():
    """Test API key fixture."""
    return "afy_test_1234567890abcdef1234"


@pytest.fixture
def test_endpoint():
    """Test endpoint URL fixture."""
    return "https://test-api.aetherfy.com"


@pytest.fixture
def client(api_key, test_endpoint, mock_requests):
    """AetherfyVectorsClient fixture with test configuration.

    Note: mock_requests is a dependency to ensure requests are mocked before client init.
    """
    return AetherfyVectorsClient(api_key=api_key, endpoint=test_endpoint, timeout=10.0)


@pytest.fixture
def mock_requests():
    """Mock requests module for testing."""
    import requests

    with patch("aetherfy_vectors.client.requests") as mock:
        # Ensure exception classes are properly set up
        mock.Timeout = requests.Timeout
        mock.RequestException = requests.RequestException
        mock.ConnectionError = requests.ConnectionError

        # Create a mock session that behaves like the patched requests module
        mock_session = Mock()

        # Wrap the request method to merge headers properly like a real session does
        def session_request_wrapper(*args, **kwargs):
            # Merge session headers with request headers
            merged_headers = mock_session.headers.copy()
            if "headers" in kwargs and kwargs["headers"]:
                merged_headers.update(kwargs["headers"])
            kwargs["headers"] = merged_headers
            return mock.request(*args, **kwargs)

        mock_session.request = session_request_wrapper
        mock_session.get = mock.get
        mock_session.post = mock.post
        mock_session.put = mock.put
        mock_session.delete = mock.delete

        # Mock headers with a real dict so .update() works
        mock_session.headers = {}
        mock_session.close = Mock()

        # Mock mount method for HTTPAdapter mounting
        mock_session.mount = Mock()

        # Mock Session() to return our mock session
        mock.Session.return_value = mock_session

        yield mock


@pytest.fixture
def sample_collection():
    """Sample collection fixture."""
    return Collection(
        name="test_collection",
        config=VectorConfig(size=128, distance=DistanceMetric.COSINE),
        points_count=100,
        status="green",
    )


@pytest.fixture
def sample_points():
    """Sample points data fixture.

    Point ids are unsigned integers — the wire-valid form. Arbitrary
    strings like "point_1" are rejected client-side by validate_point_id.
    """
    return [
        {
            "id": 1,
            "vector": [0.1, 0.2, 0.3, 0.4],
            "payload": {"category": "test", "value": 42},
        },
        {
            "id": 2,
            "vector": [0.5, 0.6, 0.7, 0.8],
            "payload": {"category": "example", "value": 84},
        },
    ]


@pytest.fixture
def sample_search_results():
    """Sample search results fixture."""
    return [
        {
            "id": "point_1",
            "score": 0.95,
            "payload": {"category": "test", "value": 42},
            "vector": [0.1, 0.2, 0.3, 0.4],
        },
        {
            "id": "point_2",
            "score": 0.87,
            "payload": {"category": "example", "value": 84},
            "vector": [0.5, 0.6, 0.7, 0.8],
        },
    ]


@pytest.fixture
def mock_successful_response():
    """Mock successful HTTP response."""

    def _create_response(data: Dict[str, Any], status_code: int = 200):
        mock_response = Mock()
        mock_response.status_code = status_code
        mock_response.json.return_value = data
        mock_response.content = True
        return mock_response

    return _create_response


@pytest.fixture
def mock_error_response():
    """Mock error HTTP response."""

    def _create_error_response(
        message: str = "Test error",
        status_code: int = 400,
        error_code: str = "test_error",
        request_id: str = "req_123",
    ):
        mock_response = Mock()
        mock_response.status_code = status_code
        mock_response.json.return_value = {
            "message": message,
            "error_code": error_code,
            "details": {},
        }
        # The id is the response header's, never a body field.
        mock_response.headers = {"X-Request-Id": request_id}
        mock_response.content = True
        return mock_response

    return _create_error_response


@pytest.fixture
def sample_usage_stats():
    """A GET /api/v1/analytics/usage response body, copied from the wire.

    THIS FIXTURE IS A COPY OF THE TRUTH, NOT THE TRUTH. The authoritative pin
    is the live e2e call in aetherfy-e2e-tests tests/sdk/test_usage_stats_sdk.py,
    which asserts the real endpoint's shape. Change this fixture only together
    with that guard — the previous version of this file invented nine fields
    the backend has never served, and the whole suite went green against them
    for as long as nobody made a real call.
    """
    return {
        "storage_bytes_used": 268_435_456,
        "storage_limit_bytes": 1_073_741_824,
        "collections_count": 5,
        "collections_limit": 10,
        "tier": "professional",
        "active_regions": ["us-east-1", "eu-central-1"],
        "usage_percentage": 25,
    }


@pytest.fixture(autouse=True)
def reset_environment():
    """Reset environment variables before each test."""
    import os

    original_env = os.environ.copy()

    # Remove any API key environment variables
    for key in ["AETHERFY_API_KEY", "AETHERFY_VECTORS_API_KEY"]:
        if key in os.environ:
            del os.environ[key]

    yield

    # Restore original environment
    os.environ.clear()
    os.environ.update(original_env)


