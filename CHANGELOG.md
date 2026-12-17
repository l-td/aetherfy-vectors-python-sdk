# Changelog

All notable changes to the Aetherfy Vectors Python SDK will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.5.1] - 2026-12-17

### Fixed

- **An error's `request_id` is now filled.** Every answer of the vector API and of the agent API carries its request
  id in the `X-Request-Id` response header, and the error body repeats it. The SDK read a top-level `request_id` key
  that no answer has, so `request_id` was `None` on every exception. It is now the answer's `X-Request-Id`, on the
  vector client, the memory client and the agent helper (`spawn`, `result`, `wait`, `cancel`, `send`, `receive`,
  `messages`, `agent_url`, `agent_urls` and `payload`), and `str(error)` ends with `(Request ID: ...)`. Quote it when
  you contact support. A request that got no answer (no connection, a timeout) has no id, and `request_id` stays
  `None`. The agent exception classes accept an optional `request_id` keyword.

## [1.5.0] - 2026-11-23

Ships after 1.5.0, with messaging between running agents.

### Added
- **Messages between running runs.** `send(run_id, body)` puts a message in another run's mailbox, and `receive()`
  hands over this run's next message, or the end of a run it started (`Ended`, once per child, unless `wait` or
  `result` already saw it). `receive(timeout_seconds=...)` bounds the wait, and `0` only checks;
  `receive(from_run=...)` waits for one run's messages. A task run that waits past a short grace is suspended and is
  not billed until a message wakes it. A message is acknowledged when the run asks for the next one, so a run that
  starts again on a new machine (`restarted()`) is handed again what it had not finished with, and `messages()` reads
  the mailbox's whole history. `parent()` is the run that started this one. The service-run handle gains `send`,
  `receive`, `messages` and `parent`.
- A waiting `receive()` names the machine it runs on (`AETHERFY_INSTANCE_ID`, set by the platform), so a service
  release's wait is released on the machine that holds its handler.
- The mailbox the helpers read is the one `AETHERFY_DEPLOYMENT_ID` names, set by the platform on every machine: the
  current run on a task agent, the release on a service. So a service's own code reads its release's mailbox (naming
  `from_run`), what the runs its release spawned send to `parent()`.
- New types `Message`, `Ended` and `Sent`, and the refusals `MessageError`, `MessageTooLarge`, `MessageRateLimited`
  (`retry_after`), `MailboxFull`, `MessageStorageFull`, `RecipientEnded` and `SenderEnded`.

### Fixed
- **A spawn whose answer was lost no longer starts a second run.** Every `spawn()` now carries an id of its own
  (`request_id`), and the control plane answers a repeat of the same id with the run it already made, so the helper
  repeats a spawn whose answer did not arrive (a timeout or a dropped connection after the request was sent) without
  starting the child twice. Until the control plane that stores the id is deployed, the id is ignored.
- **The helper repeats a request only when that cannot do the work twice.** A request that never left (the name did
  not resolve, the connection was refused) is retried once, as before. One that may have arrived is retried once only
  for a call whose repeat gives the same result: a read, a cancel (a second cancel of the same run changes nothing), and
  a spawn that carries its id. `call_agent` already raised "may or may not have run" on such a failure and still does.
- **A request the control plane answers `503` with a `Retry-After` is repeated once, after it, when that cannot do
  the work twice.** `RESOURCE_BUSY` means nothing ran, so any request is repeated. `REQUEST_TIMED_OUT` and
  `SERVICE_UNAVAILABLE` can come partway through a request, so only a call whose repeat gives the same result is.
  A `Retry-After` longer than the request's own timeout is left to the caller, with the 503. A peer lookup with a
  last known address serves it at once instead; with none known, it repeats a `RESOURCE_BUSY` once before
  failing.

This release contains a change marked BREAKING below.

### Changed

- **A `503` with `RESOURCE_BUSY` is retried for every operation, a create or a
  delete included.** The vector API answers it only when its database had no
  connection for a request that had changed nothing yet, so nothing ran. The
  same wait after something ran is a `503` with `REQUEST_TIMED_OUT`, which is
  retried only for an operation whose repeat gives the same result, like any
  other `5xx`. Both wait for the `Retry-After` the answer carries.
- **A `500` is retried like the other `5xx`.** It was raised after one attempt for every
  operation, against this rule and the JS SDK. The error is on the server's side after it
  began, so part of the request may have run: it is repeated, up to 3 times, only for an
  operation whose repeat gives the same result (reads, upserts, payload writes), and a
  create or a delete is raised after one attempt.
- **A run over the account's in-flight limit waits in a line instead of being
  refused.** `spawn` now answers such a run with `status` `"waiting"`, and the
  run waits in the account's line (state `waiting`: no machine, nothing billed)
  until a slot frees. `wait` keeps holding through the time in the line and
  returns when the run ends. A run that goes straight to a machine is `"queued"`
  as before. The README no longer says Aetherfy never queues a run.
- **A run ends `completed`, `failed` or `cancelled`.** A run is `waiting` while
  it waits in the line and `active` while it executes. `Run.state` is still the
  platform's own string, so no enum was added, and the README samples branch on
  all three endings instead of only `"completed"`.
- `Spawn.job_id` is `None`, not the string `"None"`, for a run that waits in the
  line: it has no job yet. Its type is `Optional[str]`.

### Added

- **`Run.failure_code`: why a failed run failed, as the platform's code.** It is
  beside `error_message` (the sentence) on every run `wait`, `result`,
  `cancel` and `service_run` return, and is the value to switch on: for
  example `RUN_EXITED_NONZERO`, `RUN_OUT_OF_MEMORY`, `RUN_TIME_LIMIT_EXCEEDED`,
  or `PLATFORM_FAILURE` when the failure was the platform's, not the code's.
  `None` for a run that did not fail. `wait` and `result` still return a failed
  run rather than raise.
- **`Run.retry`: the platform retrying a run, and when.** While the platform
  retries a run's attempt that met a temporary unavailability, every run `wait`,
  `result`, `cancel` and `service_run` return carries a `RunRetry` (new, and
  exported from `aetherfy_agent`): `code` (`PLATFORM_TEMPORARILY_UNAVAILABLE`),
  `attempt` (the number of the attempt that will be made next), `max_attempts`,
  and `next_attempt_at`, a timezone-aware UTC `datetime`. `None` when nothing is
  being retried. A `retry` that does not have that shape reads as `None`, and
  `Run.raw` keeps what was sent.
- `RunAccessDenied` carries the code that arrived in `error_code`:
  `DEPLOYMENT_ACCESS_DENIED` as before, or `AUTH_AGENT_KEY_OUT_OF_SCOPE` from
  `cancel`. A READ that the agent's key may not make is still a plain
  `RunReadError` with that code, as before.

### Changed (breaking)

- **BREAKING: `TooManyRunsInFlight` is `RunLineFull`.** The in-flight limit no
  longer refuses a run, so `429 AGENT_RUN_CONCURRENCY_LIMIT_EXCEEDED` is gone,
  and so are the class and its code constant: there is no alias, and
  `except TooManyRunsInFlight` becomes `except RunLineFull`.
  `RunLineFull` is raised on `429 AGENT_RUN_LINE_FULL`, and only when the
  account's line itself is full. It is a `SpawnError`, as before, and carries
  `waiting_count`, `max_waiting_runs`, `in_flight_count`, `max_in_flight_runs`,
  `limit` and `retry_after`. The control plane sends no `Retry-After` with it, so
  `retry_after` is `None` unless a header is there, and nothing is retried for
  you.

### Added

- **`cancel(run_id)` stops a run**, waiting or executing, and returns a
  `Cancellation` (`run`, `outcome`, `message`, `cancelled_count`). `outcome` is
  `"cancelled"` (cancelled now), `"stopping"` (executing, being stopped; it ends
  `cancelled`) or `"already_finished"` (not an error). `cancelled_count` includes
  the runs started below it. It posts to `/deployments/{run_id}/cancel` with the
  agent's key. A release id is `NotARun` (`409 DEPLOYMENT_NOT_A_RUN`); no run is
  `RunNotFound`; another account's run or a run outside what the agent's key may
  cancel (the runs below its own run) is `RunAccessDenied`; anything else is
  `RunCancelError` carrying `error_code`.
- **`service_run(headers)` is the handle for a service's run handler.** Inside
  `POST /aetherfy/run`, `service_run(request.headers)` reads `X-Aetherfy-Run` and
  `X-Aetherfy-Run-Key` (case-insensitively, from a dict or Starlette's or
  Flask's headers) and returns a `ServiceRun` with `run_id`, `spawn`, `result`,
  `wait` and `cancel`: the same signatures, endpoints and errors as the
  module-level functions, authenticating with the run's own key, so what the
  handler starts belongs to the run. Headers without the id and key raise
  `NotAServiceRun`. The handle is explicit because an implicit context would be
  lost across threads and fall back to the release's key without an error. The
  module-level functions are unchanged and keep reading `AETHERFY_API_KEY`.
- `Spawn.position` (the place in the line, 1 being next; `None` unless the run
  is waiting) and `Spawn.raw` (the whole response body).
- New exports: `cancel`, `service_run`, `Cancellation`, `ServiceRun`,
  `HeaderSource`, `RunLineFull`, `RunCancelError`, `NotARun`, `NotAServiceRun`.

## [1.4.0] - 2026-11-15

### Added

- **Agents find each other at call time.** `aetherfy_agent.agent_url(name,
  fresh=False)` returns a peer's current public URL, `agent_urls(fresh=False)`
  returns `{name: url}` for every addressable peer of the agent's workspace, and
  `call_agent(name, path, method="GET", json=None, headers=None, timeout=30)`
  makes the request and returns a `PeerResponse` (`status`, `headers`, `text`,
  `json()`). Both lookups are remembered in the process for
  `PEER_CACHE_SECONDS` (30); `fresh=True` skips that. `call_agent` looks the
  peer up again once, and only when the address it used is gone (the name does
  not resolve, the connection is refused, or the edge's `404` `AGENT_NOT_FOUND` /
  `AGENT_NOT_REACHABLE`); every other status is returned as it came, and a reset
  or a timeout raises `AgentTransportError` without a repeat, because the peer
  may have acted.
  When the control plane cannot answer a lookup (429, 5xx, no connection), the
  last address known for that peer is returned and the control plane is not asked
  again before its `Retry-After`, kept between `PEER_RETRY_FLOOR_SECONDS` (5) and
  `PEER_RETRY_CAP_SECONDS` (60); with no known address the failure is raised. A
  404 or 409 answer drops the known address, and `fresh` is never answered from
  memory.
  The Aetherfy key is sent to the lookup and never to the peer. A peer the workspace does not have is `PeerNotFound`
  (`404 AGENT_NOT_FOUND`), one nothing listens on is `PeerHasNoUrl`
  (`409 PEER_HAS_NO_URL`), anything else is `PeerLookupError` carrying
  `error_code`. Reads `AETHERFY_PEERS_URL`, a template like
  `AETHERFY_SPAWN_URL`.

## [1.3.0] - 2026-10-23

This release contains changes marked BREAKING below. They ship in a minor
version, not 2.0.0, because the package has no users yet; the labels stay
because they are true.

### Changed (breaking)

- **BREAKING: a plan limit is `403 PLAN_LIMIT_EXCEEDED`, and it is the
  `QuotaExceededError`.** The body is `{code, message, upgrade_url, limit,
  allowed, current}`: `limit` names the limit (`max_collections`), `allowed` is
  the plan's number (`False` for a feature the plan lacks, `None` for no cap),
  `current` the usage now (`None` for a yes/no feature) and `upgrade_url` where
  to raise the cap. `QuotaExceededError` carries `limit`, `allowed`, `current`
  and `upgrade_url`. There is no separate `quota_type`: `limit` is the one name
  of what ran out, and the storage quota (`429 STORAGE_LIMIT_EXCEEDED`) is told
  apart by its `error_code`, with `limit` `None`.
  `MemoryClient.create_namespace` raises it when the collection it creates hits
  the limit. **`limit` changed meaning**: it is the limit's name (a string), no
  longer the plan's number; read `allowed` for the number.
- **BREAKING: a dict `vectors_config` names its dimension `size`, and only `size`.**
  `create_collection` no longer reads the qdrant-client-era `vector_size` key; a
  dict without `size` raises `ValueError` naming the `size` key and the keys it
  was given, before any request.
- **BREAKING: the `400 COLLECTION_LIMIT_EXCEEDED` mapping is removed.** The
  server no longer sends that code; a 400 with it is a `ValidationError` like
  any other 400.
- **BREAKING: a 403 is no longer an `AuthenticationError`.** `AuthenticationError`
  is the 401 ("the key is wrong"). A 403 ("the key is fine, this is not allowed")
  is a new `PermissionDeniedError`, and every 403 code the SDK knows has its own
  subclass, mapped by code first and then by status:
  `AccessLevelInsufficientError` (`AGENT_ACCESS_LEVEL_INSUFFICIENT`: `workspace`,
  `level`, `required_level`), `CollectionProtectedError` (`COLLECTION_PROTECTED`:
  `collection_name`), `AgentKeyOutOfScopeError` (`AUTH_AGENT_KEY_OUT_OF_SCOPE`:
  `agent_id`, `required_scope`) and `AgentWorkspaceForbiddenError`
  (`AGENT_KEY_WORKSPACE_FORBIDDEN`: `workspace`), which now extends
  `PermissionDeniedError`. An unknown 403 code is a plain `PermissionDeniedError`.
  Every error keeps the server's code in `error_code` and the whole body in
  `details`. `QuotaExceededError` stays outside this family: the key may do the
  thing, the account is at its cap. Code that caught `AuthenticationError` for a
  403 catches `PermissionDeniedError`.
- **BREAKING: the SDK no longer checks a filter's clause names.** A plain-dict
  filter is sent as written, and the API answers an unknown key (`mustNot`,
  `fitler`) with a 400 that the SDK raises as `InvalidFilterError` or
  `InvalidRequestFieldError`, instead of raising `ValidationError` before the
  request. The old local check refused `min_should`, which the API accepts; it
  and `Filter(min_should=...)` now work. The API's message names the key's path
  and the nearest valid key.

### Added

- `InvalidFilterError` (400 `INVALID_FILTER`: `field`, the key's JSON path;
  `key`; `suggestion`, the nearest valid key or `None`) and
  `InvalidRequestFieldError` (400 `INVALID_REQUEST_FIELD`: an unknown member of
  a request body, or one the endpoint does not support such as `update_filter`
  on an upsert; the same three fields). Both are `ValidationError`s.
- `Filter.min_should`.
- **`Retry-After` is honoured, on a 503 and on a 429.**
  `ServiceUnavailableError.retry_after` and `RateLimitExceededError.retry_after`
  carry the seconds the server asked for in the `Retry-After` header (a number
  or an HTTP date; `None` when absent or unreadable; no body field is read).
  A retried request waits exactly that long instead of its own backoff, and a
  429 that carries one is waited for as well (it used to wait the jittered
  backoff and could come back before the server was ready). An ask longer than
  the retry cap (30 seconds, or the `max_delay` the caller set) is not cut to
  the cap: nothing is retried and the error is raised with its `retry_after`,
  for the caller to decide. The call's own deadline still applies. An absent
  or unreadable header keeps the exponential backoff.

- **The agent helper reports a refusal's `Retry-After`.** `SpawnError`,
  `TooManyRunsInFlight` and `RunReadError` carry `retry_after`, the seconds the
  control plane's `Retry-After` header asked to wait (`None` when absent or
  unreadable). The helper still never retries a spawn or a read itself (a spawn
  repeated after the control plane recorded it would be a second run); a caller
  that retries waits at least that long, since a repeat before it is refused again.

### Fixed

- `QuotaExceededError` for the storage quota (`429 STORAGE_LIMIT_EXCEEDED`)
  always had `current` and `limit` empty: the numbers are under
  `error.details` as `current_bytes` and `limit_bytes`. They are now `current`
  and `allowed`.
- Comments and docstrings that said the API forwards a request body without
  checking it. It refuses an unknown member or filter key.

## [1.2.2] - 2026-10-16

### Fixed

- **An exception rebuilt from a server's answer lost its code.** `delete_schema()`
  caught the server's 404 and raised a fresh `SchemaNotFoundError` with
  `error_code` None (the server said `SCHEMA_NOT_DEFINED` or
  `COLLECTION_NOT_FOUND`), so code branching on `e.error_code` never matched. It,
  and every other place that raised a different exception in place of a server
  error, now carries the server's `error_code`, `status_code`, `request_id` and
  `details` (`utils.server_fields`): the 412 "Schema changed" `ValidationError`
  of an upsert whose retry failed (code `SCHEMA_VERSION_MISMATCH`), the
  `ValidationError` in a `PartialUpsertError`'s failed list for a rejected
  chunk, and the region-discovery error for a non-200 answer. The single-chunk
  400 is still a `ValueError` (its documented type); the server's error, with
  its code, is now its `__cause__`.
- A test reads the package and fails when an `except` block raises an SDK
  exception that does not carry the code, unless the case is listed with a
  reason (transport failures and client-side checks have no server answer).

## [1.2.1] - 2026-10-15

This release contains changes marked BREAKING below: every collection now
lives in a workspace. They ship in a patch version, not 2.0.0, because the
package has no users yet (owner ruling, 2026-10-14); the labels stay because
they are true, and they are why code written against 1.2.0 needs the changes
described here.

### Changed (breaking)

- **BREAKING: every collection lives in a workspace; there is no workspaceless
  client.** `workspace="auto"` (the default) now addresses the agent's
  workspace by **id**, from `AETHERFY_WORKSPACE_ID`, at
  `/api/v1/workspace-ids/{id}/...`; a workspace name goes to
  `/api/v1/workspaces/{name}/...`. `workspace=None`, an empty name, and
  `"auto"` outside an agent (`AETHERFY_WORKSPACE_ID` unset) raise `ValueError`
  at construction, saying to pass a workspace name or run inside an Aetherfy
  agent. Before, `"auto"` read `AETHERFY_WORKSPACE` (the name), which is no
  longer read or injected, and fell back to no workspace; every request
  without a workspace now answers 400 `WORKSPACE_REQUIRED`. Every account
  starts with a workspace named `default`.
- **BREAKING: `workspace` and the new `workspace_id` are read-only
  properties** on `AetherfyVectorsClient` and `MemoryClient`. `workspace` is
  the name, or None when the client was built from the id.
- **BREAKING: collection names are unique per workspace, not per account.**
  `invoices` in two workspaces are two collections.
- **BREAKING: schema calls use the collection's own routes**
  (`.../collections/{name}/schema[/analyze]`); the old `/api/v1/schema/...`
  mount answers 400 `WORKSPACE_REQUIRED`.
- **BREAKING: an unknown workspace raises `WorkspaceNotFoundError` instead of
  reading as empty.** `collection_exists()` and `delete_field_index()` return
  False only for 404 `COLLECTION_NOT_FOUND`; `get_schema()` returns None, and
  `delete_schema()` raises `SchemaNotFoundError`, only for
  `COLLECTION_NOT_FOUND` or `SCHEMA_NOT_DEFINED`; `merge_metadata()` /
  `delete_metadata_keys()` (client and memory) no longer turn it into
  `PointNotFoundError`; and the memory layer's `namespace()` raises
  `NamespaceNotFoundError` only for a missing collection. Each decided on
  the 404 status alone, so a mistyped workspace read as "not there".
- **BREAKING: a 403 other than `AGENT_KEY_WORKSPACE_FORBIDDEN` is an
  `AuthenticationError`** (it was the base `AetherfyVectorsException`), as in
  the JS SDK: e.g. 403 `AUTH_AGENT_KEY_OUT_OF_SCOPE` from
  `get_usage_stats()` with an agent's key (an account-only route).
- **BREAKING: any 422 is a `ValidationError`** (it was the base class), e.g.
  `COLLECTION_SDK_MANAGED`; and 404 `SCHEMA_NOT_DEFINED` is a
  `SchemaNotFoundError`.
- **BREAKING: `AgentWorkspaceForbiddenError.workspace` is None only for a
  workspace addressed by id** (`workspace="auto"`); there are no "collections
  in no workspace" any more.
- **BREAKING (`aetherfy_agent`): `Spawn.workspace` is a required `str`**, the
  spawned agent's workspace name; it is never None.
- **The memory layer's threads collection is `__threads__` in each
  workspace**, as in 1.2.0 (`aetherfy_memory.models.THREADS_COLLECTION`). The
  per-workspace `__threads__<workspace>` name, `THREADS_COLLECTION_PREFIX` and
  `threads_collection_name()` that were briefly on the unreleased branch are
  gone and never shipped. Aetherfy refuses to move or rename a threads
  collection (`COLLECTION_SDK_MANAGED`); an agent that moves to another
  workspace leaves its conversations in the old one's `__threads__`.

- **BREAKING: when a request is retried follows one rule, the same as the JS
  SDK** (`aetherfy_vectors/retry_policy.py`, and the README's table). A
  refusal before anything ran (503 `WORKSPACE_LOOKUP_UNAVAILABLE`,
  `COLLECTION_LOOKUP_UNAVAILABLE`, `PLACEMENT_UNAVAILABLE`; a connection
  never made; 429 with a Retry-After) is retried for every operation. An
  ambiguous failure (a read timeout, a reset after sending, any other 5xx) is
  retried only for reads and writes keyed by id; `create_collection`,
  `delete_collection`, `delete`, `delete_schema` and `delete_field_index`
  raise it after one attempt. A 4xx is never retried. Before, only POST and
  PUT requests were retried, on any 5xx or transport error, so reads by GET
  (`get_collection`, `collection_exists`, `get_schema`, ...) never were, and
  `create_collection` and point deletes were repeated after an ambiguous
  failure. `get_usage_stats` now goes through the same request path: a
  transport failure is a `NetworkError` / `RequestTimeoutError` like every
  other call (it was an `AetherfyVectorsException` saying "Failed to
  retrieve usage statistics"). `NetworkError` and `RequestTimeoutError`
  carry `request_sent` (False when the request never left).
  `aetherfy_vectors.utils.retry_with_backoff` takes the operation's class
  (`retry_policy.REPEATABLE` or `ONCE`, required) and decides through the
  same rule; its `retry_condition` (type-only by default) is gone.
  `aetherfy_vectors.exceptions.is_retryable_error`, which classified by type
  alone and which nothing used any more, is removed: `retry_policy` decides.
  `retry_with_backoff` and the classes it takes, `REPEATABLE` and `ONCE`, are
  exported from `aetherfy_vectors` itself, as the JS root exports
  `retryWithBackoff` and `RetryClass`; the README shows the same example in
  both languages.

- **BREAKING: a missing point on the payload routes is `PointNotFoundError`
  by code.** vectordb re-wraps Qdrant's own 404 (a point that does not
  exist) as `NOT_FOUND`; `set_payload`, `overwrite_payload` and
  `delete_payload` raise it as `PointNotFoundError` (carrying the code), and
  so `merge_metadata` / `delete_metadata_keys` and the memory layer's do.
  Before, any 404 without a known type on those calls was turned into
  `PointNotFoundError`; a 404 without a code is now the `NotFoundError`
  fallback like anywhere else.

### Added

- **`NotFoundError`** (`aetherfy_vectors`, re-exported at the root): the
  parent of `CollectionNotFoundError`, `PointNotFoundError`,
  `SchemaNotFoundError` and `WorkspaceNotFoundError`, and what a 404 whose
  `error_code` the SDK does not know arrives as (it was the base
  `AetherfyVectorsException`), carrying the code.
- **`WorkspaceNotFoundError`** (`aetherfy_vectors`, re-exported at the
  root): 404 `WORKSPACE_NOT_FOUND`, with `.workspace` (the name sent) or
  `.workspace_id` (the id sent). Not retryable.
- **`AgentWorkspaceForbiddenError` (`aetherfy_vectors`, re-exported at the
  root), with `.workspace`**: the vector API refuses an agent's injected key a
  workspace it was not granted (403 `AGENT_KEY_WORKSPACE_FORBIDDEN`;
  `workspace` names it, or is None when it was addressed by id). The error
  says how to grant access (the agent's page in the dashboard, or
  `afy access <agent> --add <workspace>`). Not retryable.
  `AGENT_ACCESS_UNAVAILABLE` (503) arrives as the existing retryable
  `ServiceUnavailableError`.
- The workspace-required codes, mapped on `code`: 400 `WORKSPACE_REQUIRED`
  (`ValidationError`); 409 `ADDRESSED_AN_ALIAS`, `COLLECTION_NAME_TAKEN`,
  `COLLECTION_NAME_IS_AN_ALIAS` (`ConflictError`); and the retryable 503s
  `WORKSPACE_LOOKUP_UNAVAILABLE`, `COLLECTION_LOOKUP_UNAVAILABLE` and
  `PLACEMENT_UNAVAILABLE` (`ServiceUnavailableError`, retried with backoff).

### Not in the SDK

- Renaming a collection, and moving one to another workspace: the dashboard
  or the CLI (`afy collections update`). The SDK exposes no collection
  update; code still using a collection's old name gets
  `CollectionNotFoundError`.

### Fixed

- `clear_schema_cache(name)` cleared nothing on a workspaced client: it
  removed the bare name, and the cache is keyed by the workspace-scoped one.
- After a 412 (the schema changed), strict schema re-validation before the
  retry was skipped on a workspaced client: the refreshed schema was looked up
  by the bare name and not found.

### Changed
- `PartialUpsertError`'s message no longer counts the points of a failed chunk
  as failed: it reports them as of unknown outcome. A chunk that timed out or
  lost its connection may have been written, and the server writes a large
  chunk in parts, so a refusal can come after part of it was written. The
  message now says so, and that retrying the upsert is safe because it
  replaces points by id. Only the message changed: the class, `.saved`,
  `.total` and `.failed` are as before.

### Documentation
- **BREAKING (platform): an agent's injected `AETHERFY_API_KEY` is no longer
  the account on the Aetherfy agents API.** The control plane now answers it
  403 `AUTH_AGENT_KEY_OUT_OF_SCOPE` on every route outside the routes listed at
  [docs.aetherfy.com/platform/api-keys](https://docs.aetherfy.com/platform/api-keys#agent-scoped-keys-issued-by-aetherfy),
  and on a listed route whose path names another agent or another agent's run.
  The `aetherfy_agent` helpers call only listed routes and are unaffected; code
  in an agent that used the key for anything else (deploying, listing agents,
  secrets, workspaces) now gets that 403. To give an agent account access on
  purpose, create a key yourself, store it as one of the agent's secrets under
  a name of your own (the `AETHERFY_` prefix is reserved), and send that key
  instead. On the Aetherfy vector API the injected key still acts for the whole
  account.

### Documented
- `result()` and `wait()` called with the agent's own `AETHERFY_API_KEY` on a
  run it may not read get that 403, which arrives as `RunReadError` with
  `error_code` `AUTH_AGENT_KEY_OUT_OF_SCOPE` -- not `RunAccessDenied`, which
  stays `DEPLOYMENT_ACCESS_DENIED` (another account's run). The SDK's own
  behaviour is unchanged.

## [1.2.0] - 2026-10-04

This release contains changes marked BREAKING below. They ship in a minor
version, not 2.0.0, because the package has no users yet (owner ruling,
2026-09-24); the labels stay because they are true, and they are why code and
data written against 1.1.0 need the changes described here.

### Changed
- **BREAKING (wire): `DistanceMetric.EUCLIDEAN` is `"Euclid"`, not
  `"Euclidean"`.** `"Euclid"` is the API's own name: a collection created with
  it reads back `"Euclid"`, where `"Euclidean"` never round-tripped (it was
  stored and returned as `"Euclid"`, so comparing a collection's distance to
  the constant's value silently failed). The API now refuses `"Euclidean"` with
  400 `VALIDATION_ERROR` (field `vectors`), so a 1.x SDK cannot create a
  Euclidean collection against it. The member's name is unchanged, and
  `create_collection` still accepts `"euclidean"` and `"euclid"` in any case,
  sending `"Euclid"`.
- **BREAKING (wire): `search()` sends `POST /collections/{name}/points/query`**
  instead of Qdrant's retired `/points/search`, which the API now refuses with
  410 `ROUTE_RETIRED`. The call, its arguments and its return value are
  unchanged: the vector goes in the body as `query`, every other argument keeps
  its wire name (`limit`, `offset`, `filter`, `with_payload`, `with_vector`,
  `score_threshold`, `params`), and the matches are read from `result.points`.
  `QDRANT_COMPAT["search"]` is unchanged (it classifies qdrant-client's
  `search()` arguments, and those did not change). An SDK older than this
  breaks on search against the current API.
- **`create_field_index` returns only once the index is built**, re-sending the create while the server answers "acknowledged"; new `timeout=` bounds the wait, 600 s by default and never unbounded (then `RequestTimeoutError`; a `timeout` that is not a finite number above 0 raises `ValidationError`); each create or `delete_field_index` request gets a 45 s HTTP timeout, since the server may hold it 25 s plus a forward; an "acknowledged" the server did not hold is re-sent only after a 1 s to 10 s pause; `delete_field_index`'s docs now say it returns True for a field that was never indexed.
- **BREAKING: `AetherfyVectorsClient(...)` raises `TypeError` for an argument
  it does not name.** The constructor ended in a `**kwargs` that nothing read,
  so any unknown argument was accepted and dropped. `region=` was renamed to
  `api_region=` on 2026-06-29, and a caller still passing
  `region="eu-central-1"` got no error and no warning, just a client routed to
  the default endpoint instead of the region they asked for. That call now
  fails at construction. Rename `region=` to `api_region=`. There is
  deliberately no deprecated alias: it would keep alive the name that caused
  the misrouting. A typo (`api_regoin=`) fails the same way, and so does a
  `QdrantClient` constructor argument (`host=`, `port=`), which the migration
  replaces rather than carries over.
- **BREAKING: the vectors client's methods accept only their own parameters
  and the qdrant-client parameters of the same method.** `create_collection`,
  `upsert`, `delete`, `retrieve`, `scroll`, `count`, `delete_collection`,
  `get_collection`, `get_collections` and `collection_exists` also swallowed
  unknown keywords. A name that qdrant-client 1.15.1 does not have for that
  method now raises `TypeError`. A name it does have is handled as the
  README's new compatibility table says, and the table is the contract:
  - **accepted, no effect** where our behaviour already gives the caller what
    they asked for: `wait` on point writes (every write is committed before the
    call returns) and `close(grpc_grace=...)`.
  - **refused** (a `TypeError` naming the argument and the reason) where
    ignoring it would change what the caller gets: `ordering` other than
    `'weak'`, `shard_key_selector`, `consistency`, `search(append_payload=False)`,
    and every storage, index, sharding and replication setting of
    `create_collection`. Passing the value that already describes our
    behaviour (qdrant's own default) is accepted.
  - **honoured**: `timeout=` on `create_collection`, `delete_collection`,
    `retrieve`, `scroll`, `search` and `count` is a deadline for the WHOLE
    call, as qdrant-client's is: each attempt gets only the remaining budget,
    a backoff sleep that would overrun it is not taken, and no attempt starts
    after it. (Counting it per attempt would have let `timeout=5` take ~18 s
    across three retries and their backoff.) The constructor's `timeout`
    keeps its meaning, a per-attempt bound with writes retried up to 3
    times. `scroll(order_by=...)` orders by a payload key.
  `set_payload`, `overwrite_payload`, `delete_payload`, `search` and `close`,
  which had no `**kwargs`, now also accept their qdrant-client arguments on
  the same terms. `get_collections`, `get_collection`, `collection_exists` and
  `delete_collection` lost `**kwargs` entirely: qdrant-client gives them no
  argument beyond the ones they name.

  The classification lives in `aetherfy_vectors/qdrant_compat.py` and is
  derived, not trusted: a test reads every parameter from qdrant-client's real
  signatures at the version pinned in `requirements-dev.txt` and fails if one
  is neither named by our method nor classified.
- **BREAKING: parameters past the order qdrant-client shares are
  keyword-only.** Five methods took positional arguments in a different order
  from qdrant-client 1.15.1, so a migrated positional call bound its values to
  the wrong parameters without any error:
  `search` (third positional: our `limit`, qdrant's `query_filter`),
  `scroll` (second: `limit` / `scroll_filter`), `create_collection` (third:
  `distance` / `sparse_vectors_config`), `retrieve` (fifth: `timeout` /
  `consistency`) and `count` (fourth: `timeout` / `shard_key_selector`).
  Everything after the prefix the two orders share is now keyword-only, so
  such a call raises `TypeError`. Pass those arguments by keyword:
  `client.search("c", vec, limit=5)`, not `client.search("c", vec, 5)`. A test
  derives the rule from qdrant-client's real signatures: every method's
  positional parameters must be a prefix of qdrant-client's.

### Removed
- **`Thread` has no payload-schema methods.** `get_schema`, `set_schema`,
  `delete_schema`, `analyze_schema`, `refresh_schema` and `clear_schema_cache`
  moved from the shared `_Scope` base to `Namespace`. A schema belongs to a
  collection, and a thread no longer has one to itself, so
  `thread.set_schema(...)` would have imposed a schema on every other thread in
  the workspace. Removed rather than left lying; `MemoryClient.clear_schema_cache()`
  is unchanged.

### Changed
- **BREAKING: a thread is a payload scope, not a collection.** Every thread in a
  workspace now lives in ONE collection (`__threads__`) with `thread_id` as a
  payload key, and every per-thread operation is a filtered operation over it.
  The old model gave each thread its own collection, so threads counted against
  `plans.max_collections` — a Free account (limit 3) got THREE CONVERSATIONS,
  EVER, and the fourth `create_thread` raised `COLLECTION_LIMIT_EXCEEDED` and
  fired the "you hit your plan limit" email. Creating a thread now consumes no
  collection slot.

  - `create_thread(thread_id)` no longer accepts `vector_size` or `distance`.
    One collection has one of each; they come from
    `MemoryClient(thread_vector_size=384, thread_distance=DistanceMetric.COSINE)`
    and are fixed when the threads collection is first created. Passing the old
    keywords is a `TypeError`. `create_namespace` keeps both — a namespace is
    still one collection.
  - `list_threads` / `listThreads` is de-duplicated: creating a thread is a
    check-then-write, so two callers racing the exists-check can both write a
    marker. Nothing else notices, but the listing would have named the thread
    twice.
  - Creating a thread writes one MARKER point, which is what makes an EMPTY
    thread exist: `thread_exists`, `list_threads` and `ThreadAlreadyExistsError`
    keep the behaviour they had. The marker is never a message — `history`,
    `iter_history`, `search`, `count`, `iter` and a filtered `delete` all
    exclude it.
  - `Thread.clear()` is a delete-by-filter on that thread's rows, not a
    collection drop. It keeps its old meaning (the thread stops existing) and
    leaves every sibling thread intact. `Namespace.clear()` still drops its
    collection.
  - A `filter` you pass to a `Thread`'s `search` / `count` / `iter` / `delete`
    is COMBINED with the thread's own clause, never substituted for it, so it
    can narrow a thread's results but cannot reach another thread's messages.
  - `retrieve`, `delete` by id list, and the three metadata writers refuse ids
    belonging to another thread: a thread's point ids are unique within the
    shared collection, not within the thread. `delete` enforces this
    SERVER-side, addressing `{thread_id AND has_id}` in one request; the
    metadata writers read first, because a filter that matches nothing is a
    success and they are documented to raise `PointNotFoundError`.
    `retrieve` cannot be filtered at all — Qdrant's point-request takes ids
    only — so it filters what came back.
  - `delete([])` returns True without a request where it used to send one.
    For a thread that is a safety property: an id list becomes a `has_id`
    clause, and an empty one must never reach the engine.
  - `get_thread(id)` reports the shared collection's config with `name` set to
    the thread id and `points_count` set to that thread's own message count.
  - `Thread`'s reserved metadata keys gain `thread_id` and `thread_marker`.
  - New `ThreadVectorSizeMismatchError` when the threads collection already
    exists at another dimension — it names the dimension that is there instead
    of surfacing later as a bare dimension error on the first write.
- **`_Scope.count`'s `filter` accepts a `Filter` as well as a dict**, matching
  `search` and `iter`, which always did.

### Added
- **`aetherfy_vectors` exports every exception it raises.** `ValidationError`,
  `PointNotFoundError`, `RequestTimeoutError` and `NetworkError` were raised by
  the client (and `PointNotFoundError` by a memory `Thread`'s and `Namespace`'s
  metadata writers), and `CollectionNotFoundError` is built from a 404, yet none
  of the five was importable from the package root — only from
  `aetherfy_vectors.exceptions`. All five are in `aetherfy_vectors.__all__` now,
  matching the JavaScript root. `tests/test_public_surface.py` makes the class
  structural: every SDK exception raised anywhere in `aetherfy_vectors`,
  `aetherfy_memory` or `aetherfy_agent` must be exported from the root of the
  package that defines it, and so must every exception class a package defines
  under its own base — which covers the classes only `parse_error_response`
  builds, invisible to a search for `raise`.
- **`ConflictError`, for a 409 with no more specific class.** Parity with the
  JavaScript SDK, which has always had it. `COLLECTION_IN_USE` and
  `COLLECTION_EXISTS_IN_OTHER_REGION` keep `CollectionInUseError` and
  `CollectionInOtherRegionError` (neither is a `ConflictError` subclass, as in
  JavaScript); every other 409 used to arrive as the bare
  `AetherfyVectorsException` and is now a `ConflictError` carrying the backend's
  code in `error_code`. It subclasses `AetherfyVectorsException`, so
  `except AetherfyVectorsException` still catches it and it is still not
  retried. The one observable difference is to code comparing the exact type
  (`type(e) is AetherfyVectorsException`).
- **`create_field_index` / `delete_field_index` on `AetherfyVectorsClient`.**
  `PUT /collections/{name}/index` and
  `DELETE /collections/{name}/index/{field_name}` have been on the backend (and
  replicated) all along, but no SDK exposed them. A filter on an unindexed
  payload key is scanned, not looked up, so any key you filter on for every
  read wants one. `field_schema` defaults to `"keyword"` and is forwarded
  verbatim.

### Release needed
- **Publish together with the API that refuses `/points/search`.** Published
  1.x `search()` calls `/points/search` and gets 410 `ROUTE_RETIRED` from that
  API; this version calls `/points/query`, which that API serves. Push the
  vectordb change and publish this release in the same window.
- **Breaking, in a minor release.** The changes above remove
  `create_thread`'s `vector_size` / `distance` parameters and the `Thread`
  schema methods, and change where a thread's data lives. Threads written by
  1.1.0 live in per-thread collections that 1.2.0 does not read; there is no
  migration and no shim, which is fine while the SDK has no users.
- **The published 1.1.0 does not recognise `AGENT_RUN_CONCURRENCY_LIMIT_EXCEEDED`.**
  It still matches the old code, so against the current platform a full
  runs-in-flight limit reaches 1.1.0 callers as a plain `SpawnError` instead of
  `TooManyRunsInFlight`, the one spawn refusal worth retrying. Publish this
  version before anyone relies on that retry.

### Planned Features
- Additional distance metrics support
- Streaming search results
- Bulk export/import utilities
- Enhanced analytics dashboards
- Integration with popular ML frameworks
- CLI tools for management operations

## [1.1.0] - 2026-09-07

### Added
- **`aetherfy_agent` — what code running on an Aetherfy agent does.** A new
  top-level module in this same distribution, beside `aetherfy_vectors` and
  `aetherfy_memory`:

  - `payload()` reads this run's input. The file named by
    `AETHERFY_SPAWN_PAYLOAD_PATH` first, then the documented HTTP fallback
    when the machine could not write it; `{}` for a run given no input, which
    is the normal case for a scheduled fire.
  - `machine()` returns the run's `MachineShape` — `vcpus`, `memory_mb`,
    `region` — as whole numbers rather than the strings the environment
    carries.
  - `fan_out(fn, items, width=None, kind="threads")` runs an in-machine pool
    and returns results in INPUT order, re-raising the lowest-indexed failure
    rather than swallowing it. The default width follows the POOL, because
    the pool already declares the shape of the work: `kind="threads"` mostly
    waits, so it defaults to `vcpus * 8`; `kind="processes"` is only worth
    its pickling cost for CPU-bound work, so it defaults to `vcpus` — one
    worker per core. It prints one line to stdout before running, so a run's
    width is visible in its logs afterwards.
  - `spawn(child, payload=None)` runs a different task agent.
    `413 RUN_PAYLOAD_TOO_LARGE` becomes `PayloadTooLarge` (carrying
    `payload_bytes` / `max_bytes`) and
    `429 AGENT_SPAWN_CONCURRENCY_LIMIT_EXCEEDED` becomes
    `TooManyRunsInFlight`, the one refusal worth retrying. THE STATUS AND
    THE CODE TOGETHER select the type: a 413 or 429 carrying any other
    code, or none, becomes a plain `SpawnError` reporting the code and
    message that actually arrived, rather than wearing a code the platform
    never sent. Every other status becomes `SpawnError` with the
    platform's stable `error_code` too.
    `TooManyRunsInFlight` carries `in_flight_count`, `limit` (which plan
    limit was hit, `"max_in_flight_runs"` today) and `max_in_flight_runs`
    (its value, `None` on a plan that declares no cap). The cap is the
    ACCOUNT's, set by the plan — not a per-agent spawn ceiling.
  - `write_result(value)` returns this run's answer to whoever started it.
    The mirror of `payload()`: a file named by `AETHERFY_SPAWN_RESULT_PATH`,
    nothing over the network. It refuses over the machine's inline cap
    (`AETHERFY_RUN_INLINE_MAX_BYTES`, one number bounding the payload and the
    result alike) with `ResultTooLarge` carrying `result_bytes` /
    `max_bytes` — the platform would have dropped the value and recorded
    `result_error` instead, and a value discarded silently is a value the
    caller never learns to shrink. It refuses `NaN` and the infinities, which
    Python's `json` would otherwise write as tokens no other JSON reader
    accepts. When `AETHERFY_SPAWN_RESULT_PATH` is absent there is nowhere to
    put an answer, and that raises `NotRunningOnAgent` rather than no-opping:
    a library that silently discards the one value it was called to deliver
    is worse than one that says so. That one error explains the two ways a
    machine can lack the path — no inline cap, or a `service` agent, which
    has no runs to answer from — instead of the module's usual "the platform
    sets this before your entrypoint starts", which is true of every other
    variable it reads and not of this one.
  - `result(run_id)` reads one run back — `state`, `result`, `result_error`,
    `has_result`, and the rest of the object verbatim in `Run.raw`.
  - `wait(run_id, timeout_seconds=30)` is the same read with the waiting done
    server-side, holding ONE request open instead of polling. `1..60`,
    checked here before anything is sent, so a bad argument costs no round
    trip. A TIMEOUT IS NOT AN ERROR: the run comes back exactly as it stands
    and `state` is what tells the two apart. Unlike every other call in this
    module it does not retry a dropped connection — a retry would hold a
    second full timeout and hand back a run up to twice as late as the number
    the caller passed.
  - `WAIT_TIMEOUT_MIN_SECONDS`, `WAIT_TIMEOUT_MAX_SECONDS` and
    `WAIT_TIMEOUT_DEFAULT_SECONDS` are public, and are public in the
    JavaScript helper too — a caller sizing its own loop around `wait()`
    reads the bound rather than copying the numbers out of an error message.

  Reading a run maps its refusals the way `spawn()` does, on the status AND
  the code together: `404 DEPLOYMENT_NOT_FOUND` is `RunNotFound`,
  `403 DEPLOYMENT_ACCESS_DENIED` is `RunAccessDenied`,
  `422 DEPLOYMENT_WAIT_TIMEOUT_INVALID` is `WaitTimeoutInvalid`, and anything
  else — including those statuses carrying another code — is `RunReadError`
  reporting what actually arrived. The plain read and the waiting read refuse
  identically, because upstream they are one loader behind two routes.

  Every id this module puts in a URL path is percent-encoded. Left raw, an
  id carrying a slash or a `..` normalises into a request to a DIFFERENT
  route before it leaves the process, and the answer is then parsed as
  though it were the object that was asked for — a wrong object read as the
  right one, silently. Encoded, the platform answers 404. This covers the
  payload fallback's spawn id as well as the two run reads.

  Each of these was already a documented platform contract that every task
  hand-rolled; none of them is a new protocol. The module adds NO dependency:
  its HTTP is `urllib` from the standard library. Every request sets an
  explicit `User-Agent`, because urllib's default is blocked at the edge and
  produces a 403 that reads exactly like an auth failure.

  The standard runtime image preinstalls this distribution, so a plain agent
  gets the helper with nothing in its requirements, and a version the customer
  pins wins over it.

### Fixed
- `UsageStats` now describes the response `GET /api/v1/analytics/usage`
  actually serves: `storage_bytes_used`, `storage_limit_bytes` (`None` on an
  unlimited tier), `collections_count`, `collections_limit` (also `None` on an
  unlimited tier — one sentinel for both),
  `tier`, `active_regions` and `usage_percentage`. The nine fields it declared
  before (`current_collections`, `max_collections`, `current_points`,
  `max_points`, `requests_this_month`, `max_requests_per_month`,
  `storage_used_mb`, `max_storage_mb`, `plan_name`) were never served by
  anything, so `client.get_usage_stats()` raised `KeyError` on every genuine
  200 — the unit tests passed only because they mocked the invented payload.
  The derived `*_usage_percent` properties are gone with the fields they
  divided; the endpoint's own `usage_percentage` is the only percentage it
  reports. A live e2e call now pins the shape
  (aetherfy-e2e-tests `tests/sdk/test_usage_stats_sdk.py`).

## [1.0.0] - 2026-08-17

First public release on PyPI. The work that had accumulated under
`[Unreleased]` is folded in here: `1.0.0` had never been published, so there
is no earlier release for these changes to be "changes since".

### Added
- `search_params` on `client.search()` and `Namespace`/`Thread.search()` —
  engine params sent verbatim as the body's `params`, e.g.
  `search_params={"hnsw_ef": 256}` to trade latency for recall. Omitting it
  leaves the default body unchanged. Works against every deployed backend:
  the API has always forwarded the search body verbatim, so there is no
  version gate.
- `client.count()` accepts a `Filter` object, not only a plain dict —
  matching `search`, `scroll` and `delete`. A `Filter` passed to `count`
  previously reached the wire un-serialized.
- Drop-in replacement for qdrant-client with API compatibility.
- Global vector database operations with automatic replication, intelligent
  caching, and routing.
- Built-in usage statistics and limit tracking.
- Comprehensive error handling with a detailed exception hierarchy.
- Batch operations, complex filtering, context-manager support, and a
  thread-safe client.
- Type hints throughout, with `py.typed` markers on both packages.

### Changed
- `client.search()` no longer ends in `**kwargs`: unknown keyword arguments
  now raise `TypeError` instead of being silently dropped from the request
  body — the same contract `scroll_iter` already had. (`Namespace`/
  `Thread.search()` were already keyword-only.)
- `validate_point_id` now enforces the server's point-id rule client-side:
  an id must be an unsigned integer `<= 2**53 - 1` or a UUID string in any
  of the four Qdrant-accepted forms (canonical, simple 32-hex, braced,
  `urn:uuid:`). Invalid ids raise `ValidationError` with the same wording
  as the server's 400 `INVALID_POINT_ID` response. This does not change
  which ids work — ids the validator now rejects were already rejected by
  the server; the error just surfaces before the request is sent. The
  `2**53 - 1` bound mirrors the server's JSON-number parse layer
  (IEEE-754 doubles), not a Python `int` limitation.
- Filter clauses serialize in a fixed order (`must`, `must_not`, `should`)
  regardless of the order the caller wrote them. Server cache keys are
  derived from the request body bytes, so two callers expressing the same
  filter differently now share one cache entry.
- An unrecognized filter clause raises `ValidationError` instead of being
  forwarded. This closes the dict escape hatch: `Filter.to_dict()` was
  always correct, but `search`/`scroll`/`count`/`delete` also accept a plain
  dict and used to send it to the engine unexamined. A caller who wrote
  `{"mustNot": [...]}` — the JavaScript SDK's spelling — had the entire
  exclusion clause dropped with no error and no warning, and got back
  exactly the points they meant to exclude. The error names `must_not` as
  the correct key.
- Minimum supported Python is 3.9 (3.8 is end-of-life and was dropped from
  the support matrix).

### Fixed
- **`MemoryClient` ignored `AETHERFY_VECTORS_URL`.** Its `endpoint`
  parameter defaulted to the literal default URL rather than `None`, and
  `AetherfyVectorsClient` treats any explicit endpoint as
  highest-precedence — so the constructor always looked like a caller
  asking for the global endpoint. The control plane injects
  `AETHERFY_VECTORS_URL` on every agent machine, which meant a deployed
  Python agent using memory silently talked to the default endpoint instead
  of its regional one. Resolution order is now identical to
  `AetherfyVectorsClient`: explicit argument, then the environment
  variable, then the default. The JS SDK was never affected.
- Memory SDK: `Namespace.add`/`add_many` and `Thread.add`/`append_many` no
  longer `str()`-coerce an explicit `id`. An integer id (a valid
  unsigned-integer point id) now reaches the wire as an `int` instead of
  being turned into a numeric string like `"42"` — which the point-id
  validator rejects. A non-int/non-UUID explicit id is passed through and
  correctly rejected by the upsert validator. Return types widen from
  `str`/`List[str]` to `Union[str, int]` / `List[Union[str, int]]`, and
  `Message.id` accepts `Union[str, int]`.

### Packaging
- Added `aetherfy_memory/py.typed`. `setup.py` declared it in
  `package_data`, but the marker file did not exist, so type checkers
  treated the whole memory package as untyped.
- Added `MANIFEST.in`. `find_packages(exclude=["tests*"])` governs the wheel
  only; the sdist was built from setuptools' default sweep and shipped the
  entire test suite, so the two artifacts of one release disagreed about
  what the package contained.
- Corrected the repository URLs, which pointed at a
  `github.com/aetherfy/aetherfy-vectors-python` repository that does not
  exist.

### Core Features
- `AetherfyVectorsClient` - Main client class with a qdrant-client compatible API
- Collection management (create, delete, list, info)
- Point operations (upsert, retrieve, delete, count)
- Vector search with filtering and pagination
- Usage statistics and quota monitoring
- API key authentication with environment variable support
- Automatic request routing, failover and retry

### Models and Types
- `VectorConfig` - Vector configuration with size and distance metric
- `Point` - Vector point with ID, vector, and payload
- `SearchResult` - Search result with score and metadata
- `Collection` - Collection information and configuration
- `UsageStats` - Usage statistics and limits
- `Filter` - Query filter for search operations
- Comprehensive exception hierarchy for error handling

---

For upgrade instructions and breaking changes, see the documentation at
<https://docs.aetherfy.com/vectors>.
