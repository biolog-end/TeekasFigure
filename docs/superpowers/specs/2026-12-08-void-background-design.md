# Void background ("Фон — пустота")

## Intent

The canvas starts black, so dark parts of the target are free: the search never
has to cover them. That is unfair to the brushes. With the toggle on, an
uncovered pixel is *nothing*, not black: it costs the maximum error where the
target has color and nothing where the target is transparent. Works in the main
algorithm (images, video, MobPainter proposals) and in Static Screen.

## Decided with the user

- Toggle **"Фон — пустота"**, off by default.
- Empty pixel over an opaque target costs **E = error between pure black and pure
  white** in the active metric (BT.709 or OKLab, current luma weight).
- Empty pixel over a transparent target costs 0.
- Shapes may spill onto transparent target pixels for free (the "made of pictures"
  look is fine). A nested toggle **"Оставлять прозрачность прозрачной"**, shown only
  when the main toggle is on, makes any coverage there cost E instead.
- No fourth color channel in the comparison.

## Approach

Only one sensible way; alternatives were dropped:

- Composite the canvas over the target instead of black: the display would have to
  undo it, and video targets change every frame.
- A separate coverage buffer: the canvas is already RGBA and the composite blend
  already accumulates coverage in alpha (`One, OneMinusSrcAlpha`).

**Chosen:** the canvas stays the black-composited color `c` it is today. In void
mode it is cleared to `(0,0,0,0)`, so its alpha is the coverage `γ`. Every
scoring site computes per pixel, with target `t` and target alpha `τ`:

    ĉ     = c + (1 − γ)·t                  // the empty part looks like the target
    error = τ·err(ĉ − t) + E·[τ·(1 − γ) + K·(1 − τ)·γ]      // K = keep-transparent

With the toggle off, `γ = 1`, `τ = 1`, `E = 0` → exactly today's numbers.

Why this form: painting a shape blends `ĉ` exactly like the canvas
(`ĉ' = a·m·s + (1 − a·m)·ĉ`), and the void term is linear in the added coverage.
So the BT.709 error stays quadratic in (opacity, color), and every closed-form
solver keeps working unchanged: `eval_solve`/`solve_paint`, Static Screen `eval_ab`
(A, B) and `solve_tint` just read `ĉ` instead of `c` and add one linear term.

Partial coverage: in BT.709 `err(ĉ − t) = γ²·err(c/γ − t)`, so a 60%-covered
pixel costs 0.36 of its color error plus 0.4·E. That is slightly different from a
plain 60/40 split, and it is what keeps the solvers exact. Partial target alpha
mixes both rules by `τ`.

## Touch points

- Settings: `void_background`, `keep_transparent` (serde defaults off), UI
  checkboxes, a `BENCH_VOID` / `BENCH_KEEP_TRANSPARENT` env for the bench harness.
- Canvas: `clear_canvas` clears to transparent in void mode. Static Screen
  composite writes coverage into alpha.
- GPU: `mse_eval.wgsl` (`prepare_lab`, `eval_mse`, `eval_solve` + the opacity slope in
  `solve_paint`/`solved_score`), `static_eval.wgsl` (`eval_ab`, `solve_tint`,
  `frame_errors`). Uniforms gain the two flags.
- CPU: `canvas_error` (video deaths, visibility, bench metrics) and
  `CandidateGenerator::set_canvas` (the aim-at-error map) use the same formula.
- On screen the void stays black (the blit is forced opaque).
- Export keeps the void transparent: saved PNGs (images, video frame sequences,
  Static Screen frames) get alpha = coverage and color unpremultiplied (`c / γ`);
  the progress GIF gets 1-bit transparency. MP4 (x264 yuv420p) cannot carry alpha,
  so the assembled video shows the void as black.

## Not changed / known limits

- MobPainter still sees the black canvas as its input (it was trained on that), so
  it will not point at dark areas that are now uncovered. The app's own scoring
  decides, so this only weakens its proposals.
- Video targets have no alpha: everything must be covered, including black.
- Minecraft / Happy Wheels exporters are untouched.

## Verification

- Unit tests: GPU score of a shape equals the CPU `total_error` difference in void
  mode (both metrics, with and without K, partial-alpha target).
- Static Screen exactness check (sampled off) still matches in void mode.
- Toggle off reproduces today's scores bit-for-bit on the existing tests.
- One visual run on Bad Apple and on a transparent PNG.
