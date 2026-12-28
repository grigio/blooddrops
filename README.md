# Crimson Rain · Blood Drop Bench

An interactive 3D scene for the browser: thousands of glossy red drops fall continuously into a dark obsidian basin filled with crimson liquid, splash into crowns and jets, and send ripples across the surface.

The physics runs in **Blood** compiled to WebAssembly. The page is a dependency-free WebGL2 client served by a small **Blood** HTTP server.

**Live page:** https://grigio.github.io/blooddrops/

Built with Blood 0.0.25 and dependency-free WebGL2.

## Run it

```sh
blood run .                 # serves http://localhost:8080/
blood run . -- 9000         # custom port
PORT=9000 blood run .       # or via environment
```

Open the printed URL in a WebGL2 browser (Chrome, Firefox, Safari 15+). A GPU is recommended; the page also runs on software WebGL at lower frame rates.

## Deploy

Every push to `main` (and manual `workflow_dispatch` runs) publishes the contents of `web/` to GitHub Pages through `.github/workflows/pages.yml`, live at https://grigio.github.io/blooddrops/. The workflow checks out the repo, configures Pages, uploads `web/` as the Pages artifact and deploys it. All asset references in `web/` are relative (`style.css`, `app.js`, `sim.wasm`, `fonts/...`), so the page works from the `/blooddrops/` subpath. Rebuild `web/sim.wasm` before pushing if `sim.blood` changed.

## Controls

| Input | Action |
| --- | --- |
| **1** / **2** / **3** or the **1K / 10K / 25K** buttons | Switch the flow rate: 1,000, 10,000 or 25,000 drops per minute |
| **V** or the **VSYNC / UNCAPPED** switch | Choose display-locked frames (VSYNC) or uncapped benchmark frames (UNCAPPED, default) |
| **Drag** on the scene | Orbit the camera (with inertia, pitched within safe limits) |
| **Click / tap** the liquid | Release a large heavy drop at that spot (pointer position is ray-cast onto the pool) |
| **Idle** for a few seconds | The camera drifts back into a slow orbit |

Hovering the pool shows a reticle and switches the cursor. Clicking outside the pool, or dragging, never creates a drop.

## What is on screen

- **Frame telemetry panel**: live FPS, frame time, 1% low FPS, simulation time per frame, a 4 second FPS history chart, and counts of falling drops, splash droplets and total impacts. The **VSYNC / UNCAPPED** switch picks how frames are paced:
  - **UNCAPPED** (default) schedules frames through a `MessageChannel` task instead of `requestAnimationFrame` and waits on `gl.finish()` each frame, so the readout reports real render throughput instead of the display refresh rate. At 1440 x 900 on an Intel Arc B390 this reads about 1,900 fps at 1K, 1,500 fps at 10K and 970 fps at 25K, with the history chart rescaling to fit.
  - **VSYNC** uses `requestAnimationFrame`, locking frames to the monitor (60 fps on a 60 Hz panel, 120 fps on a 120 Hz panel) so you can compare capped and uncapped pacing.
- **Flow rate panel**: current rate in drops per minute and per second, with three rate buttons (Drizzle / Downpour / Tempest).
- **3D scene**: instanced falling drops, instanced splash droplets, animated liquid crown films and Worthington jets at every impact, a 128 x 128 wave + glow field displaced on the liquid surface, a glowing obsidian goblet, and a polished floor with spill light and contact shadows.
- **Rendering pipeline**: HDR (`RGBA16F`) scene target, 3 mip-level bloom chain, ACES tonemapping, FXAA, written directly against WebGL2 with no JS libraries, no CDN and locally bundled fonts.

## Architecture

```
package.blood   manifest, entry point, FFI symbol allow-list
sim.blood       simulation engine (namespace blooddrops_bench.sim) -> web/sim.wasm
main.blood      static HTTP server for web/ (namespace blooddrops_bench)
web/index.html  page structure
web/style.css   responsive HUD styling
web/app.js      WebGL2 renderer, HUD, input, chart, wasm bridge
web/sim.wasm    compiled simulation (checked in)
web/fonts/      Instrument Serif, Manrope, JetBrains Mono (woff2)
```

### Simulation (`sim.blood`)

All state lives in one `@repr(C)` struct; JavaScript only holds a pointer and calls the exports listed in `package.blood`.

| Export | Purpose |
| --- | --- |
| `sim_state_size` | size in bytes of the `Sim` struct |
| `sim_init(s, seed)` | reset state, default rate 10,000/min |
| `sim_set_rate(s, index)` | select 0 = 1k, 1 = 10k, 2 = 25k drops per minute |
| `sim_spawn(s, x, z, power)` | queue a heavy manual drop over `(x, z)` |
| `sim_step(s, dt, tex, drops, splash, crowns, jets, telemetry)` | advance physics and fill output buffers |

Each step:

1. **Emission**: `spawn_acc += rate_dpm * dt / 60`; the integer part is spawned and the fraction kept, so the long-run rate is exact for any frame pacing (1k, 10k and 25k per minute).
2. **Falling drops**: ballistic integration at 11 u/s², with radius-dependent impact power. Drops that touch the surface seed a crater-like ripple (a dip ringed by a raised lip, so propagating rings stay crisp), throw a crown ring of droplets and fine mist, and heavier drops punch up a jet. Manual drops are much heavier and produce a 46-droplet crown, 12 fast jets, 16 mist sparks and a strong ripple.
3. **Splash sheets**: every impact also spawns a short-lived crown film (a thin liquid ring thrown up and out, with 5 to 9 fingers ending in beads) and, above a power threshold or for manual clicks, a rebound Worthington jet (a tapering column with a swollen head). The simulation tracks their age, radius, height and seed; the GPU draws them as procedural triangle strips with finite-difference normals, Fresnel rims, flow streaks and a fading alpha blend so the pool shows through.
4. **Splash droplets**: ballistic particles with per-particle life and velocity-stretched shapes; flagged droplets (about one third of crown drops) add tiny secondary ripples when they land back in the pool, and fast ones stretch along their flight direction.
5. **Wave + energy field**: a damped 2D wave equation on a 128 x 128 grid whose outer rim is pinned to zero, plus a decaying glow energy channel. It is uploaded as an `RG16F` texture that the liquid shader samples for normals, height and subsurface glow.
6. **Packing**: the wave texture, drop instances (8 floats each), splash instances (8 floats each), crown instances (8 floats each), jet instances (8 floats each) and a 10-float telemetry block are written into `ArrayBuffer` views shared with JavaScript.

The simulation clamps `dt` to 50 ms per step, so physics stays stable during hitches and tab switches. Its integration floor is 0.5 ms; the client banks real frame time and only steps when at least 0.5 ms has accumulated, so simulation time tracks wall-clock time in both VSYNC and UNCAPPED modes.

### Server (`main.blood`)

A single-threaded static server that answers `GET` and `HEAD` for a fixed route table (HTML, CSS, JS, wasm, four font files), returns `204` for `/favicon.ico`, `405` for other methods, `404` for unknown routes, and reads nothing outside `web/`. It reads the port from the first CLI argument, then `PORT`, then defaults to `8080`.

### Client (`web/app.js`)

- `Simulation` bridges the wasm exports, allocates buffers (`drops_out`: 1024 instances, `splash_out`: 3072, `crowns_out`: 256, `jets_out`: 128, wave texture: 16384 x 2 floats) and runs a short warm-up so the pool is already alive when the page appears.
- `Renderer` builds the scene: full-screen gradient backdrop, polished floor, lathe-built goblet, displaced liquid disc (ring-clipped with anti-aliased edges), instanced drops and splash beads, plus instanced crown film and jet meshes (procedural unit grids shaped in the vertex shader and drawn alpha-blended). It renders into an HDR target, runs the bloom chain (1/2, 1/4, 1/8 resolution), composites with ACES and a vignette, then applies FXAA. If float color buffers are unavailable it falls back to `RGBA8`.
- **Frame pacing**: the frame loop has two modes. VSYNC requests `requestAnimationFrame`; UNCAPPED posts the next frame on a `MessageChannel` port (a task, not a display-synced callback) and calls `gl.finish()` after each render so the next timestamp reflects the full GPU cost. Switching modes bumps a generation token, cancels any pending `rAF` and drops stale channel messages, so only one loop can be active.
- **Hot loop hygiene**: camera matrices, render options, byte views of the wasm buffers and stats objects are preallocated and reused, so uncapped frames do not allocate beyond one small telemetry sample.
- Framing adapts to the viewport: desktop, tablet, portrait phone and short landscape each get a camera distance and lens shift that keeps the basin clear of the HUD.
- `Telemetry` computes FPS over the last half second, frame time as its reciprocal, 1% low over a rolling 4 second window (recomputed four times a second so sorting never costs frames) and smoothed sim time. Zero-length timestamp deltas are kept because `performance.now()` is quantized to 0.1 ms and fast frames can share a timestamp. The 4 second chart aggregates samples into 60 ms buckets, which keeps the trace readable and cheap at 1,000+ fps.

## Build and test

```sh
blood check
blood test

# rebuild the simulation module after editing sim.blood
blood build blooddrops_bench.sim.main --target wasm32-unknown-unknown --emit cdylib -o web/sim.wasm
```

`blood run .` compiles and launches the server from source; only `sim.blood` changes require rebuilding `web/sim.wasm`.

## Verified behaviour

Tested with Chromium (hardware Intel Arc B390 via Vulkan) and WebGL2:

- **UNCAPPED** at 1440 x 900: median 1,944 / 1,475 / 968 fps at the 1K / 10K / 25K settings; at 10K idle, about 1,400 fps, 0.7 ms average frame, 1% low around 400 fps, `sim_step` about 0.03 ms per frame.
- **VSYNC** at 60 Hz: 60.0 fps, 16.7 ms average frame, 1% low 59.5 fps, measured on the same scene without touching the rate.
- Measured render calls per second agreed with the telemetry readout within 0.5% in UNCAPPED mode; switching modes repeatedly left exactly one active loop.
- Observed spawn rates over 2 s intervals: 987 / 9,982 / 25,012 drops per minute for the 1K / 10K / 25K settings; simulation time matched wall time to 0.01 s in every interval (2.01 s wall vs 2.01 s sim), so the 0.5 ms integration floor does not speed up the pool at 1,000+ fps.
- Click on the pool increments `manual_hits` (after the drop falls and lands) and adds a large drop; click outside the pool and drag gestures do not.
- Dragging changes yaw and pitch with inertia; idle orbit pauses on interaction and resumes after roughly 5.6 s of rest.
- Rate buttons and keys 1/2/3 keep the active styling, `aria-pressed` state, and the drops-per-minute / per-second readouts in sync. The VSYNC / UNCAPPED buttons and the V key keep their active styling and `aria-pressed` state in sync too.
- Layouts checked at 1440 x 900, 1280 x 720, 1024 x 768, 768 x 1024, 390 x 844, 360 x 640 and 844 x 390 with no overflow, no clipped HUD children, and no console or WebGL errors.

## Notes

- No external JS libraries, trackers or CDNs. Fonts are self-hosted under the SIL Open Font License.
- `window.__crimson` exposes a small debug handle (`sim`, `renderer`, `cam`, `state`, `telemetry`, `setFpsMode`) used for automated checks.
- `blood test` runs the six unit tests: rate mapping and numeric clamping in `sim.blood`, plus route table, request parsing, response heads and port resolution in `main.blood`.
