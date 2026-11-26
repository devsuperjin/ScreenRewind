# Security & Privacy

Screen history can contain source code, credentials, internal systems and personal
data. Privacy is a P0 feature, implemented in the capture path — not bolted on.

## Consent and control

- First run has `privacy.require_consent: true` and `capture.enabled: false`:
  nothing is captured until the user runs `recall consent` (or accepts in the UI),
  which explains that screenshots are stored locally and that a downscaled image +
  OCR text is sent to the configured embedding server.
- Consent is stored in SQLite (`settings.consent_granted`) and can be revoked
  (`recall consent --revoke`), which immediately pauses capture.
- Capture can be paused/resumed at any time (`recall service pause|resume`, tray),
  and the tray/status bar always shows the current state.
- Screen lock pauses capture (`privacy.pause_on_screen_lock`, logind
  `LockedHint`); sleep/lock never silently keeps recording.
- No data leaves the machine except the embedding request described above. The
  server is stateless and must not persist request bodies.

## Filters (all in `client/recall/capture/privacy.py`)

- **Application exclusion** (`privacy.excluded_applications`): glob matching on the
  window class, e.g. `keepassxc`, `*bank*`.
- **Window title exclusion** (`privacy.excluded_window_patterns`): Python regexes,
  matched case-insensitively.
- **Sensitive content detection** on OCR text: private-key blocks, AWS access keys,
  GitHub/Slack/OpenAI style tokens, bearer tokens, `password|secret|token|api_key =`
  assignments, Luhn-valid card numbers.
- **Policy** (`privacy.sensitive_content_policy`):
  - `skip` (default): the whole snapshot is discarded — metadata, image, task;
  - `redact`: OCR blocks containing the match are replaced by `[REDACTED]` **and**
    the corresponding image regions are painted black before storage/upload. OCR
    text and pixels are always redacted together; a redacted text is never paired
    with an unredacted image.

**Limitation (explicit):** pattern matching cannot guarantee that every secret is
detected (screenshots of unlabelled secrets, non-Latin text, custom formats,
obfuscation). Do not treat this as a data-loss-prevention guarantee. For high-risk
work, add the application to the exclusion list or pause capture.

## Transport

- The embedding server binds `127.0.0.1` by default. For remote deployments use
  TLS and an API key (`RECALL_EMBEDDING_API_KEY`, `embedding.verify_tls`).
- The API key is read from the environment only; it is never written to YAML,
  SQLite, logs or the repository (`.env` is git-ignored; `.env.example` is empty).
- Request/response bodies are never logged. Log lines contain counts, durations,
  status classes and fingerprint digests only.
- The server refuses to log or persist screenshots/OCR/query text.

## Local IPC

- Unix domain socket in `$XDG_RUNTIME_DIR/recall` (mode `0700` directory, `0600`
  socket).
- Every accepted connection is checked with `SO_PEERCRED`; only the same UID is
  served. Other connections are closed without a response.
- No TCP listener is opened by the client.

## Local data

- Data directory `0700`, config `0600`, screenshots `0600`.
- Deleting a snapshot removes metadata, images, queued task and vector entries,
  across fingerprint tables even when the embedding server is offline.
- Retention (`storage.retention_days`) and quota (`storage.quota_gb`) bound the
  footprint; `recall storage cleanup` reports what was removed.
- `recall storage cleanup` removes orphan files left by crashes.

## Wayland

The portal owns consent: the user explicitly picks monitors/windows, and the
ScreenCast session is reused via a restore token rather than re-prompting. Recall
does not bypass compositor security, and reports missing global window metadata as
`null` instead of inventing it.

## Out of scope / residual risk

- Root/administrator on the same machine can read the data directory.
- A compromised embedding server could inspect request data; keep it local or
  under your control.
- OCR may misread text, which can affect both retrieval and sensitive filtering.
