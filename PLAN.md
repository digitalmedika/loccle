# Loccle — Rencana Pengembangan

Loccle adalah AI Agent SDK berbasis Rust yang mencontoh harness SDK Cline
(`../cline/sdk`).

## Pemetaan arsitektur cline → loccle

| cline (TypeScript)  | loccle (Rust)       | Tanggung jawab                                                    |
| ------------------- | ---------------------- | ----------------------------------------------------------------- |
| `@cline/shared`     | `loccle::types`     | Kontrak tipe: `AgentMessage`, part, usage, event, model contract  |
| `@cline/llms`       | `loccle::llms`      | Provider/gateway, pembuatan `AgentModel` dari `providerId`        |
| `@cline/agents`     | `loccle::{agent, hooks, tool}` | Runtime in-memory: iterasi, event, tools, dan hooks |
| `@cline/core`       | `loccle::core` (*)  | Stateful: session, storage, default tools, compaction             |

(*) sedang dikembangkan. Untuk sementara semua modul ada di satu crate; nanti bisa
dipecah menjadi cargo workspace (`loccle-shared`, `-llms`, `-agents`, `-core`)
dengan arah dependensi yang sama seperti cline (`shared ← llms ← agents ← core`).

## Tahapan

### Tahap 1 — Agent sederhana, OpenAI-compatible ✅ selesai
- [x] Tipe dasar (`types`): `AgentMessage`, `AgentMessagePart`, `AgentUsage`,
      `AgentModelEvent`, `AgentModelRequest`, `AgentModel` trait,
      `AgentRunResult`, `AgentEvent`.
- [x] Provider `openai-compatible` (+ alias `openai`): Chat Completions streaming
      via SSE, parsing text / reasoning (`reasoning_content`/`reasoning`) /
      tool-call delta / usage / finish reason.
- [x] Gateway `llms::create_model(ProviderConfig)` (mirip `createGateway(...).createAgentModel`).
- [x] `Agent::new(AgentConfig { provider_id, model_id, api_key, base_url, .. })`
      dan bentuk lanjutan `AgentConfig { model: Some(Arc<dyn AgentModel>), .. }`.
- [x] `agent.run(input)`, `agent.continue_run()`, `agent.subscribe(listener)`,
      `agent.abort_handle()`, `agent.snapshot()`, `agent.restore(messages)`.
- [x] Event: run-started, message-added, turn-started, assistant-text-delta,
      assistant-reasoning-delta, assistant-message, usage-updated, turn-finished,
      run-finished, run-failed.
- [x] Contoh `examples/simple.rs` dan unit test (mock model + parser SSE).

### Tahap 2 — Tools ✅ selesai
- [x] `AgentTool` trait + builder bertipe kuat `create_tool` / `try_create_tool`
      (`name`, `description`, `input_schema`, `execute(input, ctx)`), termasuk normalisasi
      schema & normalisasi argumen JSON double-encoded sesuai schema.
- [x] Loop tool: eksekusi tool call, pesan `tool` berisi `tool-result`, lanjut iterasi,
      `success_context` (`<hook_context source="ToolSuccess">`), dan per-turn `metrics`.
- [x] `max_iterations`, eksekusi `Sequential`/`Parallel` (dengan sequential barrier antar
      grup paralel), `timeout`, serta pemulihan error tool / JSON argumen tidak valid.
- [x] Event `ToolCallDelta` (throttled 1x/detik), `ToolStarted`, `ToolUpdated`, `ToolFinished`,
      serta `snapshot` pada setiap `AgentEvent`.
- [x] `lifecycle.completes_run` + `CompletionPolicy` (`require_completion_tool` & `completion_guard`).
- [x] Contoh `examples/tools.rs` + unit & integration test HTTP SSE multi-turn.

### Tahap 3 — Hooks & Plugins ✅ selesai
- [x] `AgentRuntimeHooks` (7 tahap): `before_run`, `after_run`, `before_model`, `after_model`
      (termasuk HTTP `X-Request-ID`), `before_tool`, `after_tool`, `on_event` (mendukung
      `stop` → `Aborted`, `skip`, override `input`/`result`/`options`/`policy`, & `append_context`
      `<hook_context>`).
- [x] `AgentRuntimePlugin::setup` + helper `create_plugin` → inisialisasi lazy satu kali untuk
      kontribusi tools + hooks (dipertahankan lintas `restore()`).
- [x] `prepare_turn` (`prepare_turn_handler`) → proyeksi `messages` & `system_prompt` per request
      tanpa mengubah transcript tersimpan, lengkap dengan `emit_status_notice` (`StatusNotice`)
      dan `previous_request_input_tokens`.
- [x] Tool policy & approval: `ToolPolicy` (`enabled`, `auto_approve`), wildcard `"*"`, propagasi
      `policy_dependencies`, `request_tool_approval` (`approval_handler`), dan `TOOL_REJECTION_SUFFIX`.
- [x] Contoh `examples/hooks_and_plugins.rs` + unit & HTTP integration tests.

### Tahap 4 — Ketahanan (robustness) ✅ selesai
- [x] Retry error provider sementara dengan backoff yang dapat dibatalkan.
- [x] Klasifikasi error: `context_window_exceeded`, `auth`, `unknown`.
- [x] Recovery overflow context window melalui `prepare_turn`; recovery `max-tokens`
      dengan pemadatan konteks atau permintaan respons lebih ringkas.
- [x] Steering: `consume_pending_user_message` untuk mengambil pesan tertunda dan
      `notify_pending_user_message` untuk menginterupsi stream aktif.
- [x] Contoh `examples/robustness_and_steering.rs`, unit test, dan integration test HTTP.

### Tahap 5 — Provider tambahan (`llms`) — sebagian selesai
- [x] `anthropic`: Messages API native via SSE, tool lokal, hasil tool bergambar, penggunaan cache, dan klasifikasi error.
- [x] `model_tools` terpisah dari tool lokal, seperti Cline. Anthropic mendukung `web_search_20250305`, sitasi, dan kelanjutan `pause_turn`; tool lokal dengan nama sama tetap diutamakan.
- Berbeda dari Cline, adapter Anthropic langsung memakai HTTP. Blok pencarian disimpan di metadata untuk replay; replay signed thinking di luar respons yang memerlukan metadata tersebut belum didukung.
- [x] `gemini`: `streamGenerateContent` via SSE, tool lokal, hasil bergambar, usage dan thought signature untuk replay, serta `googleSearch` dan metadata grounding. Normalisasi versi URL mengikuti `providers/vendors/google.ts` Cline.
- [x] `openai-responses` (+ alias Cline `openai-native`): Responses API via SSE, tool lokal, hasil bergambar, usage, reasoning summary, dan `web_search`. Output item yang didukung, termasuk reasoning terenkripsi, disimpan untuk replay lokal.
- Berbeda dari Cline, kedua adapter langsung memakai HTTP dan membaca opsi native tanpa pemetaan katalog. Alias lama `openai` tetap memakai Chat Completions agar tidak merusak konfigurasi yang ada. Responses tidak memakai `previous_response_id` untuk kelanjutan sesi.
- Provider yang belum didukung: OpenRouter dan Ollama.
- Katalog model (`ModelInfo`: context window, harga, kapabilitas) & perhitungan biaya.

### Tahap 6 — Core (stateful) — sedang dikerjakan

**Prioritas: sesi, persistensi, dan riwayat pesan lokal.** Acuan: `ClineCore.ts`
(`get`, `listHistory`, `readMessages`, `readLiveMessages`) dan `session/services/persistence-service.ts`.
Sebelumnya hanya ada `Agent::messages`/`restore`, simpan–muat transcript manual dan sidecar compaction.
- [x] Store sesi berdasarkan ID: buat, lihat daftar, baca, simpan dan hapus tanpa mengelola path sendiri
      (`SessionStore`, tulis atomik + fsync direktori, validasi ID menolak path traversal).
- [x] Sesi terkelola: buat/resume dengan konfigurasi runtime baru; simpan riwayat kanonik otomatis
      (`ManagedSession`, termasuk `SessionSaveError` yang mempertahankan hasil run asli).
- [x] Message history lokal: baca transcript tersimpan (`read_messages`, `read_message_page`),
      daftar/pencarian (`list_history`, `search_messages` dengan peringkat BM25 ala FTS5 `bm25()`,
      snippet bertanda `[ ]`, dedup satu hit per sesi, batas 1–200), serta riwayat live
      (`SessionLiveHistory`, `ManagedSession::read_live_messages`).
- [x] Fork dan graph sesi: `SessionStore::fork_session` menyalin riwayat kanonik penuh atau
      bagian sebelum giliran pengguna yang dipilih ke ID baru. `session_graph` membaca hubungan
      dari `metadata.fork` (acuan: `session/fork-metadata.ts`), termasuk referensi ke sumber yang
      sudah dihapus. Tidak menyalin workspace atau sidecar compaction; checkpoint sumber hanya
      dicatat sebagai asal-usul. Graph ini tidak mencakup relasi sub-agent atau tim.
- [x] Metadata riwayat kaya: `read_history_record` dan `list_history_records` menambahkan judul,
      prompt, provider/model, dan agregat token/biaya (acuan: `runtime/host/history.ts`). Metadata
      tersimpan diprioritaskan; fallback usage menghitung metrik yang masih ada di transkrip,
      bukan seluruh biaya historis jika pesan sudah dipangkas. `list_history` tetap ringan.
- [x] Proyeksi pesan khusus UI: `read_display_messages` menampilkan metadata `modelToolActivities`
      sebagai blok tool, mengikuti `ClineCore.readDisplayMessages`. Resume, fork, dan compaction
      tetap memakai riwayat kanonik. Proyeksi memakai tipe dan payload JSON tool Loccle dan
      hanya membaca aktivitas yang sudah tercatat; tidak menambah dukungan provider native.
- [x] Backend penyimpanan alternatif: `SessionPersistenceAdapter` memisahkan record sesi dari
      artefak transkrip, mengikuti adapter file/SQLite Cline di `session/services/`. Default tetap
      manifest JSON; feature `sqlite` menambah SQLite dengan pembaruan status berbasis CAS atomik.
      Format Loccle tidak kompatibel dengan penyimpanan Cline dan tidak ada migrasi otomatis.
- [x] Checkpoint per turn: `checkpoint_hooks` mengambil snapshot workspace sekali per giliran user
      sebelum request model pertama (gerbang `iteration == 1`, agen root, `count_user_runs` sadar-span),
      snapshot stash-shaped berbentuk commit 2/3 parent di bawah ref privat
      `refs/loccle/checkpoints/{session}/{run}` dengan fallback HEAD; riwayat tersimpan di
      `metadata.checkpoint` manifest. Pemulihan lewat `ManagedSession::restore_checkpoint` memangkas
      transkrip ke giliran tersebut, memulihkan workspace, dan menolak restore bila `HEAD` sudah bergerak.
- [x] Pemulihan setelah crash saat run aktif: `SessionManifest` menyimpan `pid`, `status`, `status_lock`
      (CAS), `ended_at`, `exit_code`; sesi non-terminal milik proses yang sudah mati direkonsiliasi menjadi
      `failed` dengan metadata `terminal_marker*` plus satu baris `hooks.jsonl`, dan `resume` mengklaim
      sesi untuk proses baru. Transkrip yang tertinggal tetap dilengkapi lewat `read_live_messages`.

**Tool dan layanan core lainnya:**
- [x] Host tool opt-in `read_files`: pembacaan teks per rentang baris dan gambar
      (PNG, JPEG, GIF, WebP) sebagai input multimodal untuk model yang mendukungnya.
- [x] Host tool opt-in `search_codebase`: batch regex dengan hasil per query, lokasi, dan konteks baris.
- [x] Host tool opt-in `run_commands`: batch shell non-interaktif di cwd, hasil per perintah, tanpa retry.
- [x] Host tool tulis opt-in mengikuti Cline: pilih `apply_patch` untuk patch berbasis konteks
      (add/update/move/delete), atau `editor` untuk create/replace/insert. Keduanya tanpa retry.
- [x] Host tool opt-in `fetch_web_content` dan `skills`: pengambilan batch HTTP/HTTPS paralel
      (konversi HTML-ke-teks, pretty-print JSON, batas ukuran/karakter, isolasi error per URL)
      serta penemuan/eksekusi `SKILL.md` (workspace, global, managed plugin `managed.json`,
      Agent Plugin `plugin.json` tervalidasi ketat, dan deskripsi `Available skills:` dinamis per turn).
- [x] Host tool opt-in `ask_question`: pertanyaan klarifikasi tunggal dengan 2–5 opsi jawaban,
      menunggu respons user tanpa batas timeout (tetap responsif terhadap `abort()`), tanpa retry,
      validasi jawaban kosong/dibatalkan, injeksi `<hook_context source="ToolSuccess">` otomatis,
      serta dukungan jawaban teks verbatim maupun multimodal (teks + lampiran gambar).
- [x] Host tool penyelesaian terminal opt-in `submit_and_exit`: untuk mode otonom/non-interaktif
      (dipasangkan dengan `CompletionPolicy::require_tool()` dan eksklusif dari `ask_question`),
      validasi `summary` (≥ 10 karakter) + `verified`, `lifecycle.completes_run = true`,
      timeout default `15s`, tanpa retry, serta dukungan verifier kustom (`VerifySubmitExecutor`).
- [x] Simpan/muat transcript sesi lokal dan pulihkan ke `Agent` melalui `core`.
- [x] Compaction per request mengacu pada `cline/sdk/packages/core/src/extensions/context`:
      strategi basic mempertahankan prompt dan merangkum aktivitas yang dibuang;
      strategi agentic memakai model peringkas. `auto_basic_compaction` memperhitungkan
      batas input, system prompt, schema tool, dan usage sebelumnya. Sliding window hanya alternatif.
- [x] `persisted_compaction` menyimpan proyeksi di sidecar lokal untuk digunakan kembali
      lintas request dan saat sesi dipulihkan. Fixture sesi Cline menguji pemulihan prefix
      dan penyambungan pesan baru tanpa mengubah transcript asli. Format sidecar khusus SDK ini.
- [x] MCP (`core::mcp`, mengacu pada `@cline/shared/src/mcp.ts` & `@cline/core/src/extensions/mcp/*`):
      - Kontrak timeout (`DEFAULT_MCP_TIMEOUT_SECONDS = 60`, clamp `[1, 3600]`, connect budget `10s`),
        normalisasi nama tool (`{server}__{tool}`, sanitasi karakter & batas 64 karakter + sufiks hash SHA-1),
        normalisasi `McpToolAnnotations`, dan filter visibilitas MCP Apps (`ui://`, `McpAppsRuntime`).
      - `InMemoryMcpManager` (lock per server, cache `tools/list` TTL 5s, deteksi perubahan transport/timeout,
        pembacaan resource paralel saat `call_tool` berjalan, dan `dispose()` agregat).
      - Wrapper `create_mcp_tools` (`ToolResultPolicy::CacheOversized`), `create_disabled_mcp_tool_policies`,
        `load_mcp_tools` / `load_mcp_tools_from_settings_file` (isolasi error per server paralel), dan `mcp_plugin`.
      - Loader `mcp_settings.json` (format nested, legacy stdio, legacy URL/`http`→`streamableHttp`,
        upgrade otomatis `npx mcp-remote <url>` ke Streamable HTTP native, toggle `disabled` atomik,
        toleransi sibling cacat pada `resolve_mcp_server_registration`, dan normalisasi server plugin).
      - Klien transport native tanpa dependensi SDK MCP eksternal: `StdioMcpClient` (newline JSON-RPC 2.0
        dengan fallback framing `Content-Length` dan eskalasi shutdown stdin → SIGTERM → SIGKILL),
        `StreamableHttpMcpClient` (JSON + SSE, `Mcp-Session-Id`, `MCP-Protocol-Version`, proteksi header lintas-origin
        saat redirect, dan deteksi HTTP 401/403), serta `SseMcpClient` (`event: endpoint` + `event: message`).
      - Penyimpangan disengaja: alur OAuth browser interaktif (`authorizeMcpServerOAuth` / server callback lokal)
        dan handler RPC Hub Cline tidak disertakan di lapisan SDK; token OAuth tersimpan di settings tetap
        didukung sebagai header Bearer dan statusnya dapat dibaca via `get_mcp_server_oauth_status`.
- [x] Delegasi satu kali lewat `core::spawn_agent_tool`, mengikuti `team/spawn-agent-tool.ts` Cline:
      input `systemPrompt`/`task`, percakapan terpisah dengan identitas parent, panggilan paralel
      yang ditunggu, deadline default 300 detik, tanpa retry, dan hasil teks/iterasi/alasan selesai/usage.
      Host memilih konfigurasi child per panggilan, termasuk tools, hooks, policy dan approval;
      tools dan riwayat parent tidak diwariskan otomatis. Pembatalan parent menghentikan child.
      Observer lifecycle/event tersedia; `SessionStore` opsional menyimpan transkrip dan status child
      terpisah dengan `metadata.subagent`. Tidak mencakup teammate, antrean tugas, atau Hub Cline.

### Tahap 7 — Packaging — sedang dikerjakan
- [x] Tegaskan batas `core` terhadap runtime: feature `core` aktif secara default;
      `--no-default-features` mengompilasi runtime dan provider tanpa layanan stateful.
      `sqlite` mengaktifkan `core`. API default dan jalur import tetap sama.
- [x] Dokumentasikan lapisan API, multi-turn, event, dan semantik hasil run di rustdoc
      dan README. Contoh README masuk doctest.
- [ ] Evaluasi pemisahan `loccle-core` ke Cargo workspace jika perlu distribusi terpisah;
      pertahankan `loccle` sebagai façade agar jalur import lama tetap tersedia.
- [ ] CLI contoh.
