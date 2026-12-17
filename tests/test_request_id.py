"""
The request id of an error: every exception built from an answer reports the answer's ``X-Request-Id`` header.

The id is on EVERY answer of both APIs, as a header. The error body repeats it (``error.request_id`` from the vector
API, ``detail.request_id`` from the agent API), but only when the body has that shape; the header does not depend on
the body. So the header is the one source, and nothing here reads the body for it.

THE BODIES BELOW FOLLOW THE SERVERS' CODE, written by hand from it and not captured from a running server: vectordb's
envelope (``error`` with ``code``, ``message``, ``details``, ``request_id``, ``documentation_url``) from
``backend/middleware/errorHandler.js`` and ``withRequestId`` in ``backend/utils/requestContext.js``, and the control
plane's ``{"detail": {"code", "message", "request_id"}}`` from ``api/middleware/request_id.py`` and
``shared/api_errors.py``. The header and the body carry the SAME id in each fixture, and every test asserts the
exception's id equals both, so a fixture whose two ids drifted apart would fail on its own. That a server always sends
the two equal is that server's own guarantee (its request-id middleware and its tests); this SDK reads only the header
and does not check it.

Covered: the vector client (every status the mapping names, every body shape, the discovery call), the memory client
(it raises what the vector client raised), and the agent helper (spawn, read, cancel, messages, peers, payload),
the last through the REAL transport with only ``urlopen`` stubbed.
"""

import io
import json
import urllib.error
from email.message import Message
from unittest.mock import Mock

import pytest
import requests

import aetherfy_agent
from aetherfy_agent import _peers
from aetherfy_agent.exceptions import (
    AgentError,
    MailboxFull,
    MessageError,
    MessageRateLimited,
    MessageTooLarge,
    NotARun,
    PayloadTooLarge,
    PayloadUnavailable,
    PeerHasNoUrl,
    PeerLookupError,
    PeerNotFound,
    RecipientEnded,
    RunAccessDenied,
    RunCancelError,
    RunLineFull,
    RunNotFound,
    RunReadError,
    SpawnError,
    WaitTimeoutInvalid,
)
from aetherfy_memory import MemoryClient
from aetherfy_vectors import AetherfyVectorsClient
from aetherfy_vectors.exceptions import (
    AetherfyVectorsException,
    AuthenticationError,
    CollectionNotFoundError,
    NetworkError,
)
from aetherfy_vectors.utils import parse_error_response

RID = "req_3f9c1a7e5b2d4c60"
CP_RID = "0b6f1d52-8f3a-4c0e-9a57-2d41e6c8b7a3"


def vectordb_error(code, message="refused", **extra):
    """vectordb's error envelope, as backend/middleware/errorHandler.js and requestId.js answer it."""
    return {
        "error": {
            "code": code,
            "message": message,
            "details": {},
            "request_id": RID,
            "documentation_url": "https://docs.aetherfy.com/errors/" + code.lower(),
            **extra,
        }
    }


def control_plane_error(code, message="refused", **extra):
    """The control plane's error envelope: ``detail`` holds the code, the message and the request id."""
    return {"detail": {"code": code, "message": message, "request_id": CP_RID, **extra}}


def body_id(body):
    inner = body.get("error") or body.get("detail")
    return inner["request_id"]


# --------------------------------------------------------------------------- the vector API's parser


@pytest.mark.parametrize(
    "status, code",
    [
        (400, "VALIDATION_ERROR"),
        (400, "INVALID_FILTER"),
        (400, "INVALID_REQUEST_FIELD"),
        (401, "INVALID_API_KEY"),
        (403, "PERMISSION_DENIED"),
        (403, "PLAN_LIMIT_EXCEEDED"),
        (403, "AGENT_KEY_WORKSPACE_FORBIDDEN"),
        (403, "AGENT_ACCESS_LEVEL_INSUFFICIENT"),
        (403, "COLLECTION_PROTECTED"),
        (403, "AUTH_AGENT_KEY_OUT_OF_SCOPE"),
        (404, "COLLECTION_NOT_FOUND"),
        (404, "POINT_NOT_FOUND"),
        (404, "SCHEMA_NOT_DEFINED"),
        (404, "WORKSPACE_NOT_FOUND"),
        (404, "NOT_FOUND"),
        (408, "REQUEST_TIMEOUT"),
        (409, "COLLECTION_IN_USE"),
        (409, "COLLECTION_EXISTS_IN_OTHER_REGION"),
        (409, "CONFLICT"),
        (412, "SCHEMA_VERSION_MISMATCH"),
        (413, "PAYLOAD_TOO_LARGE"),
        (422, "VALIDATION_ERROR"),
        (429, "RATE_LIMIT_EXCEEDED"),
        (429, "STORAGE_LIMIT_EXCEEDED"),
        (500, "INTERNAL_ERROR"),
        (502, "BAD_GATEWAY"),
        (503, "SERVICE_UNAVAILABLE"),
        (504, "GATEWAY_TIMEOUT"),
    ],
)
def test_every_mapped_status_carries_the_headers_id(status, code):
    body = vectordb_error(code)

    error = parse_error_response(body, status, {"X-Request-Id": RID})

    assert error.status_code == status
    assert error.request_id == RID == body_id(body)
    assert "(Request ID: {0})".format(RID) in str(error)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(vectordb_error("INTERNAL_ERROR"), id="nested envelope"),
        pytest.param({"error": "Internal server error"}, id="string error"),
        pytest.param({"message": "Internal server error"}, id="flat message"),
        pytest.param(None, id="no body"),
        pytest.param("<html>Bad Gateway</html>", id="a page, not json"),
        pytest.param(["not", "an", "object"], id="a list"),
    ],
)
def test_the_id_does_not_depend_on_the_bodys_shape(body):
    """The header is on every answer; a body with no place for the id cannot hide it."""
    error = parse_error_response(body, 500, {"X-Request-Id": RID})

    assert error.request_id == RID


def test_the_header_is_the_source_when_the_body_names_another_id():
    """One source, the header: a body that disagrees is not consulted. (That the two are always equal is the
    servers' own guarantee, in their request-id middleware and its tests, not something this SDK checks.)"""
    body = vectordb_error("COLLECTION_NOT_FOUND")
    body["error"]["request_id"] = "req_somebody_elses"

    error = parse_error_response(body, 404, {"X-Request-Id": RID})

    assert error.request_id == RID


def test_an_answer_without_the_header_has_no_id_whatever_the_body_says():
    """THE CONTROL OF THE OLD READ. Before, the id was read from a top-level ``request_id`` in the body, which no
    server ever sent there. A body that carries that key (or the nested one) and a response with no header gives
    None: a parser reading either body key would turn this red."""
    body = vectordb_error("INTERNAL_ERROR")
    body["request_id"] = "req_top_level"

    assert parse_error_response(body, 500, {}).request_id is None
    assert parse_error_response(body, 500, None).request_id is None
    assert parse_error_response(body, 500).request_id is None


def test_a_header_that_is_not_text_is_no_id():
    assert parse_error_response({}, 500, {"X-Request-Id": ""}).request_id is None
    assert parse_error_response({}, 500, {"X-Request-Id": 7}).request_id is None
    assert parse_error_response({}, 500, Mock()).request_id is None


# --------------------------------------------------------------------------- the vector client


def answer(status, body, headers):
    response = Mock()
    response.status_code = status
    response.json.return_value = body
    response.content = json.dumps(body).encode("utf-8")
    response.headers = headers
    return response


def test_the_client_raises_with_the_headers_id(client, mock_requests):
    body = vectordb_error("COLLECTION_NOT_FOUND", "Collection 'docs' not found")
    mock_requests.request.return_value = answer(404, body, {"X-Request-Id": RID})

    with pytest.raises(CollectionNotFoundError) as excinfo:
        client.get_collection("docs")

    assert excinfo.value.request_id == RID == body_id(body)


def test_the_client_raises_with_the_id_of_an_auth_refusal(client, mock_requests):
    body = vectordb_error("INVALID_API_KEY", "Invalid API key")
    mock_requests.request.return_value = answer(401, body, {"X-Request-Id": RID})

    with pytest.raises(AuthenticationError) as excinfo:
        client.get_collection("docs")

    assert excinfo.value.request_id == RID


def test_a_request_with_no_answer_has_no_id(client, mock_requests):
    """A connection that never produced a response has no id to report."""
    mock_requests.request.side_effect = requests.ConnectionError("refused")

    with pytest.raises(NetworkError) as excinfo:
        client.get_collection("docs")

    assert excinfo.value.request_id is None


def test_the_region_discovery_failure_carries_the_headers_id(
    api_key, mock_requests, monkeypatch
):
    monkeypatch.delenv("AETHERFY_VECTORS_URL", raising=False)
    body = vectordb_error("INVALID_API_KEY", "Invalid API key")
    mock_requests.get.return_value = answer(401, body, {"X-Request-Id": RID})
    with pytest.raises(AetherfyVectorsException) as excinfo:
        AetherfyVectorsClient(api_key=api_key, api_region="eu-central-1")

    assert excinfo.value.request_id == RID == body_id(body)


# --------------------------------------------------------------------------- the memory client


def test_the_memory_client_raises_what_the_vector_client_raised(client, mock_requests):
    """MemoryClient has no transport of its own: a refusal from the server arrives with its id."""
    body = vectordb_error("INVALID_API_KEY", "Invalid API key")
    mock_requests.request.return_value = answer(401, body, {"X-Request-Id": RID})
    memory = MemoryClient(client=client)

    with pytest.raises(AuthenticationError) as excinfo:
        memory.namespace("docs")

    assert excinfo.value.request_id == RID == body_id(body)


# --------------------------------------------------------------------------- the agent helper, over the real transport

API_URL = "https://agents.aetherfy.com/api/v1"
RUN = "44444444-4444-4444-4444-444444444444"


@pytest.fixture
def on_a_machine(monkeypatch):
    monkeypatch.setenv("AETHERFY_API_URL", API_URL)
    monkeypatch.setenv("AETHERFY_API_KEY", "afy_test_key")
    monkeypatch.setenv("AETHERFY_AGENT_ID", "parent-agent-id")
    monkeypatch.setenv("AETHERFY_SPAWN_URL", API_URL + "/agents/{id}/spawn")
    monkeypatch.setenv("AETHERFY_PEERS_URL", API_URL + "/agents/{id}/peers")
    monkeypatch.setenv("AETHERFY_DEPLOYMENT_ID", RUN)
    monkeypatch.delenv("AETHERFY_SPAWN_PAYLOAD_PATH", raising=False)
    monkeypatch.setenv("AETHERFY_SPAWN_ID", RUN)
    monkeypatch.setattr(_peers, "cache", _peers.PeerCache(clock=lambda: 0.0))
    aetherfy_agent._pending_acks.clear()
    aetherfy_agent._pending_waits.clear()


def refuse(monkeypatch, status, body, retry_after=None, request_id=CP_RID):
    """The control plane answers with ``status``, ``body`` and the id in its header; only urlopen is stubbed."""
    headers = Message()
    if request_id is not None:
        headers["X-Request-Id"] = request_id
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)

    def urlopen(request, timeout=None):
        raise urllib.error.HTTPError(
            request.full_url,
            status,
            "refused",
            headers,
            io.BytesIO(json.dumps(body).encode("utf-8")),
        )

    monkeypatch.setattr(aetherfy_agent._http.urllib.request, "urlopen", urlopen)


def cancel_call():
    return aetherfy_agent.cancel(RUN)


AGENT_CASES = [
    pytest.param(
        lambda: aetherfy_agent.spawn("worker", {}),
        413,
        "RUN_PAYLOAD_TOO_LARGE",
        PayloadTooLarge,
        id="spawn: payload too large",
    ),
    pytest.param(
        lambda: aetherfy_agent.spawn("worker", {}),
        429,
        "AGENT_RUN_LINE_FULL",
        RunLineFull,
        id="spawn: run line full",
    ),
    pytest.param(
        lambda: aetherfy_agent.spawn("worker", {}),
        409,
        "AGENT_WORKER_PAUSED",
        SpawnError,
        id="spawn: any other refusal",
    ),
    pytest.param(
        lambda: aetherfy_agent.result(RUN),
        404,
        "DEPLOYMENT_NOT_FOUND",
        RunNotFound,
        id="read: not found",
    ),
    pytest.param(
        lambda: aetherfy_agent.result(RUN),
        403,
        "DEPLOYMENT_ACCESS_DENIED",
        RunAccessDenied,
        id="read: access denied",
    ),
    pytest.param(
        lambda: aetherfy_agent.wait(RUN),
        422,
        "DEPLOYMENT_WAIT_TIMEOUT_INVALID",
        WaitTimeoutInvalid,
        id="wait: timeout invalid",
    ),
    pytest.param(
        lambda: aetherfy_agent.result(RUN),
        403,
        "AUTH_AGENT_KEY_OUT_OF_SCOPE",
        RunReadError,
        id="read: any other refusal",
    ),
    pytest.param(
        cancel_call, 409, "DEPLOYMENT_NOT_A_RUN", NotARun, id="cancel: not a run"
    ),
    pytest.param(
        cancel_call,
        403,
        "AUTH_AGENT_KEY_OUT_OF_SCOPE",
        RunAccessDenied,
        id="cancel: out of scope",
    ),
    pytest.param(
        cancel_call, 500, "INTERNAL_ERROR", RunCancelError, id="cancel: any other"
    ),
    pytest.param(
        lambda: aetherfy_agent.send(RUN, {"x": 1}),
        413,
        "RUN_MESSAGE_TOO_LARGE",
        MessageTooLarge,
        id="send: too large",
    ),
    pytest.param(
        lambda: aetherfy_agent.send(RUN, {"x": 1}),
        429,
        "RUN_MESSAGE_RATE_LIMITED",
        MessageRateLimited,
        id="send: rate limited",
    ),
    pytest.param(
        lambda: aetherfy_agent.send(RUN, {"x": 1}),
        429,
        "RUN_MAILBOX_FULL",
        MailboxFull,
        id="send: mailbox full",
    ),
    pytest.param(
        lambda: aetherfy_agent.send(RUN, {"x": 1}),
        409,
        "RUN_MESSAGE_RECIPIENT_ENDED",
        RecipientEnded,
        id="send: recipient ended",
    ),
    pytest.param(
        lambda: aetherfy_agent.send(RUN, {"x": 1}),
        500,
        "INTERNAL_ERROR",
        MessageError,
        id="send: any other",
    ),
    pytest.param(
        lambda: aetherfy_agent.receive(timeout_seconds=0),
        429,
        "RUN_MESSAGE_RATE_LIMITED",
        MessageRateLimited,
        id="receive: rate limited",
    ),
    pytest.param(
        lambda: list(aetherfy_agent.messages()),
        404,
        "DEPLOYMENT_NOT_FOUND",
        RunNotFound,
        id="messages: not found",
    ),
    pytest.param(
        lambda: aetherfy_agent.agent_url("analyst"),
        404,
        "AGENT_NOT_FOUND",
        PeerNotFound,
        id="peers: not found",
    ),
    pytest.param(
        lambda: aetherfy_agent.agent_url("analyst"),
        409,
        "PEER_HAS_NO_URL",
        PeerHasNoUrl,
        id="peers: no url",
    ),
    pytest.param(
        lambda: aetherfy_agent.agent_urls(),
        500,
        "INTERNAL_ERROR",
        PeerLookupError,
        id="peers: any other",
    ),
    pytest.param(
        lambda: aetherfy_agent.payload(),
        404,
        "DEPLOYMENT_NOT_FOUND",
        PayloadUnavailable,
        id="payload fallback: refused",
    ),
]


@pytest.mark.usefixtures("on_a_machine")
@pytest.mark.parametrize("call, status, code, expected", AGENT_CASES)
def test_an_agent_error_carries_the_headers_id(
    monkeypatch, call, status, code, expected
):
    body = control_plane_error(code)
    refuse(monkeypatch, status, body)

    with pytest.raises(expected) as excinfo:
        call()

    assert type(excinfo.value) is expected
    assert excinfo.value.request_id == CP_RID == body_id(body)
    assert "(Request ID: {0})".format(CP_RID) in str(excinfo.value)


@pytest.mark.usefixtures("on_a_machine")
@pytest.mark.parametrize("call, status, code, expected", AGENT_CASES)
def test_an_agent_answer_without_the_header_has_no_id(
    monkeypatch, call, status, code, expected
):
    """THE CONTROL OF THE OLD READ for the agent helper: the body still holds ``detail.request_id``, the header is
    absent, and the id is None. Reading the body for it would turn this red."""
    refuse(monkeypatch, status, control_plane_error(code), request_id=None)

    with pytest.raises(AgentError) as excinfo:
        call()

    assert excinfo.value.request_id is None


@pytest.mark.usefixtures("on_a_machine")
def test_the_id_of_a_503_that_was_waited_out_is_the_last_answers(monkeypatch):
    """A RESOURCE_BUSY 503 is repeated once: the error reports the id of the answer that ended the call."""
    ids = iter(["req_first", "req_second"])
    sleeps = []

    def urlopen(request, timeout=None):
        headers = Message()
        headers["X-Request-Id"] = next(ids)
        headers["Retry-After"] = "1"
        raise urllib.error.HTTPError(
            request.full_url,
            503,
            "busy",
            headers,
            io.BytesIO(json.dumps(control_plane_error("RESOURCE_BUSY")).encode()),
        )

    monkeypatch.setattr(aetherfy_agent._http.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(aetherfy_agent._http, "_sleep", sleeps.append)

    with pytest.raises(SpawnError) as excinfo:
        aetherfy_agent.spawn("worker", {})

    assert sleeps == [1.0]
    assert excinfo.value.request_id == "req_second"


@pytest.mark.usefixtures("on_a_machine")
def test_an_agent_request_with_no_answer_has_no_id(monkeypatch):
    def urlopen(request, timeout=None):
        raise urllib.error.URLError(ConnectionRefusedError(111, "refused"))

    monkeypatch.setattr(aetherfy_agent._http.urllib.request, "urlopen", urlopen)

    with pytest.raises(aetherfy_agent.AgentTransportError) as excinfo:
        aetherfy_agent.result(RUN)

    assert excinfo.value.request_id is None
