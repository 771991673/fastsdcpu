# nas-icon-mcp — FLUX.3 Image Klein icon MCP (experiment)

Slim OpenVINO service that exposes FLUX.3 Image Klein as an MCP icon
generator for AppMaster. Built and tested 2026-12-31 on a QNAP
TS-253D; **verdict: not viable on that NAS** (see below). Kept in the
repo so it can be rerun on an Intel N100 box, which is the next test.

## Architecture

- `server.py` — FastAPI + OpenVINO only (no torch/FastSD UI stack).
  Pipeline: `OVFlux3KleinPipeline` from the FastSD OpenVINO backend,
  model `rupeshs/flux3-image-klein-int4-ov`, 512x512, 2 steps,
  upscaled/finalized to a 1024x1024 opaque PNG (single hero subject,
  no text, per-style gradient background).
- MCP streamable-HTTP at `POST /mcp` — tools `generate_icon`
  (subject, style, background, seed, steps) and `get_system_info`.
- `POST /api/icon` — AppMaster-compatible FastSD provider endpoint
  (same request shape as the fork's `/api/icon`), so AppMaster works
  unchanged by pointing its FastSD URL at this service.
- `GET /health` — reports requested vs actual OpenVINO device, all
  visible devices, RAM/swap, model-loaded state, last timings and
  any GPU error. It always tells the truth about CPU fallback.
- `GET /results/{name}` — generated PNGs.
- Concurrency 1 (single generation at a time), env-configurable:
  `DEVICE=GPU|CPU`, `ALLOW_CPU_FALLBACK=1`, `MODEL_ID`, `STEPS`,
  `SIZE`, `HF_HOME`, `RESULTS_DIR`, `PUBLIC_BASE_URL`, `HF_TOKEN`.
- Licence: FLUX Kommunity License — commercial output generation
  only for qualifying users under US$5M gross annualized revenue
  (incl. affiliates), with output review/filtering condition.
  Fine at Sai's current scale; not unlimited. Text encoder Apache-2.0.

## QNAP TS-253D experiment — verified facts (2026-12-31)

Hardware: Celeron J4125, Intel UHD Graphics 600 (Gen9.5, 12 EU),
20GB RAM installed (19.38GiB usable), QTS 5.2.10, Container Station,
`/dev/dri/renderD128` passthrough, data on DataVol1 (SSD was full).

What worked:

- GPU **visible** to both OpenCL (`clinfo`: UHD Graphics 600
  `[0x3185]`) and OpenVINO (`available_devices` = CPU J4125 +
  GPU UHD 600 iGPU).
- Server up on `:8010`, `/health` 200, MCP `POST /mcp` 200.
- Model download completed: 5.3GB cache, 15 files.

What killed it:

- Model download took **~44 min** unauthenticated from Hugging Face.
  Use `HF_TOKEN` next time.
- Load/OpenVINO-compile/first-inference then ran **>20 min** with no
  result, saturating the whole NAS: QTS "Connection Lost — server
  is busy", Peach (media server on the same NAS) starved from
  healthy 303 to unreachable. Sai ordered the container stopped to
  recover Peach.
- **No icon was produced. GPU inference is not proven** — only GPU
  visibility. Whether it was Gen9.5 GPU-compile hanging or CPU
  fallback thrashing swap could not be distinguished because the
  synchronous server blocked `/health` and logs during generation.
- The requested "building movie" test icon never got queued; the
  first generation occupied the service the whole time.

Conclusion: FLUX.3 Klein int4 exceeds the TS-253D's practical
envelope. Cloudflare `flux-1-schnell` remains AppMaster's default
icon provider; Windows RTX 4070 Ti SUPER is the FLUX-class lane
that actually works today.

## Pitfalls found (all fixed in v3 / to fix next)

1. **QNAP YAML validator rejects `mem_limit`, `memswap_limit`,
   `cpus`** — "Configure resource limitations in Advanced
   Settings". Set limits in Container Station Advanced Settings /
   container settings after creation instead.
2. **Debian trixie removed `intel-opencl-icd`** (0 hits in
   main/contrib/non-free/non-free-firmware) and slim images have
   **no `curl`** → bootstrap restart-loop. Fix: bookworm base
   (`intel-opencl-icd 22.43` in main, supports Gen9.5; NEO dropped
   Gen9 in 24.39, legacy1 = 24.35), fetch source with python
   `urllib`, make apt OpenCL install **non-fatal** (log WARN,
   continue to CPU fallback, record error in `/health`).
3. **`/app` permission crash**: entrypoint drops to uid 1000 but
   extracted files were unreadable → `Permission denied` loop.
   Fix: `chmod -R a+rX /app && chown -R 1000:1000 /app` before start.
4. **CodeMirror typing mangles YAML** (blank lines inserted,
   Validate fails). Always **upload the compose file**, never type
   or paste into the QTS editor.
5. **Synchronous server blocks `/health`** during download/compile/
   inference — no observability exactly when you need it, and the
   host starves with no limits. Next version must have: async /
   threadpool health that always answers, generation progress
   state, hard generation timeout + cancel, and container CPU/mem
   limits set before first generate.
6. **Unauthenticated HF download is slow** (~44 min / 5.3GB).
   Pre-download with `HF_TOKEN`, or bake/copy the model cache.

## Rerun plan: Intel N100

Sai will test on another N100 machine. Why it should go better:
N100 = Alder Lake-N, UHD Graphics 24EU **Gen12** — properly
supported by current Intel NEO/OpenVINO GPU runtime, unlike
Gen9.5 maintenance-only. Still a low-power iGPU: expect minutes
per icon at best, not seconds; the question is whether it
completes without saturating the host.

Setup checklist:

- [ ] RAM 16GB+ recommended (model needs 8–9GB system RAM at
      512px per upstream; plus OS/host services).
- [ ] Use `compose.n100.yaml` (generic, env-configurable, no
      hardcoded NAS IP/volume). Set `PUBLIC_BASE_URL`, data volume,
      and `HF_TOKEN` via `.env` (never commit the token).
- [ ] Current Debian/Ubuntu `intel-opencl-icd` or Intel NEO —
      no need for the bookworm pin on Gen12. Verify `clinfo`
      shows the N100 UHD Graphics and OpenVINO lists GPU.
- [ ] `/dev/dri/renderD128` passthrough + correct group
      permissions for the runtime uid (render node is often
      `root:render 0660`; add the group or prepare permissions
      in entrypoint, then drop privileges).
- [ ] Pre-download the model with `HF_TOKEN` before first
      generate; keep cache on fast local disk.
- [ ] Set container CPU/memory limits **before** first generate
      (generic compose includes `mem_limit`/`cpus` — valid on
      plain Docker, rejected only by QNAP's validator).
- [ ] Health endpoint must stay responsive during generation;
      if it blocks, that is a fail, fix async first.
- [ ] Hard generation timeout (suggest 10 min) + cancel path.

Benchmark protocol:

1. Cold: container start → `/health` (record devices, RAM).
2. First generate: model load/compile time, device actually used
   (health + logs), peak RAM/swap, host impact (other services
   still responsive?).
3. Warm: 512px / 2-step icon x3, median latency, visually
   inspect each 1024 PNG (single subject, no text, opaque).
4. GPU vs CPU: repeat with `DEVICE=CPU`, compare; GPU claim
   requires device proof, not just visibility.
5. Success criteria: warm icon completes in a usable time
   (target < 3 min), host stays responsive, health never blocks,
   quality beats the rejected FastSD v1 icons. Otherwise record
   the numbers and stop — do not leave it saturating the host.

## AppMaster wiring

- GUI: Settings → AI → Image generation → Icon provider =
  FastSD, FastSD URL = `http://<host>:8010`.
- CLI: `FASTSD_URL=http://<host>:8010 bun run icon:generate --
  --subject "..." --project <dir>` (or `--url` flag).
- MCP client snippet:

```json
{
  "mcpServers": {
    "nas-icon-mcp": {
      "url": "http://<host>:8010/mcp"
    }
  }
}
```

- Cloudflare Workers AI `flux-1-schnell` remains the default
  provider; this service is an experimental local fallback lane.
  LAN-only, no public exposure.

## Files

- `server.py`, `entrypoint.sh`, `requirements.txt`,
  `test_server.py`, `Dockerfile`
- `compose.qnap-v3.yaml` — final QNAP compose (bookworm,
  urllib fetch, apt non-fatal, /app permission fix)
- `compose.n100.yaml` — generic N100/Docker compose
- Older QNAP composes kept for history; v1/v2 contain the
  pitfalls above, do not reuse them as-is.
