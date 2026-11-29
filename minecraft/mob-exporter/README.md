# TeekasFigure Mob Tools

Fabric, Minecraft Java 1.21.1, Java 21. Fabric API is not required.

Put `teekasfigure-mob-tools-0.1.4.jar` in this Minecraft installation's `mods` folder.
Remove the older TeekasFigure JAR first; keep only one version installed.
Open a singleplayer world and press Escape. Two buttons appear in the lower left:

* **Mob brushes** exports transparent 512×512 PNGs of the actual vanilla mob
  models, viewed directly from above, facing north. Mobs are also captured in
  their vanilla colors: sheep wool and shulkers in every dye, llamas in every
  carpet, tropical fish patterns, and natural looks such as horse coats, cat,
  wolf, rabbit, parrot, axolotl, frog, fox, mooshroom, panda and villager types.
  The game paints them; nothing is recolored afterwards. Captures are saved in
  `teekasfigure_exports/mobs_top_.../` beside this installation's `saves` folder.
  **Open export folder** opens the previous export even after reopening the menu.
  **Copy folder path** copies its path to the clipboard. Geometry and mob IDs are
  included in `mob_mapping.json`; capture failures are listed in its `errors`.
* **Mob video** opens `scene.json` from TeekasFigure's output. Use Browse to select the file, or paste its path / drop scene.json into the screen;
  then click **Start scene**. Validation runs on
  a background thread before changing the world. The mob budget defaults to 256;
  you can enter a higher value if Minecraft has enough memory.

In TeekasFigure, open **Minecraft / scene export → Import mobs from Minecraft**
and select the folder containing `mob_mapping.json`. The application copies the
images into a separate library, selects it, enables original colors and JSON
export, disables recoloring, nonuniform scale, opacity and fade interpolation.
Rotation is enabled because the captures are from above. Choose the target image
or video and generate. The complete `output/scene_.../scene.json` can then be
opened in the mod. No Python, datapack or command block is required.

Playback uses actual mob entities with AI, physics, damage, idle animation and
sounds disabled for this session. A black block-display entity provides the
background without modifying world blocks. Later shapes are placed above older
shapes where their alpha silhouettes overlap. Disjoint silhouettes can share a
height; transparent holes do not force a separate layer. The player moves above
the stage in Creative mode with flight enabled, facing straight down. The whole
stage starts at Y=2048 or at least 1024 blocks above the world's build ceiling,
whichever is higher (and stays above a player already flying higher). Ground is
outside the viewing far plane when the camera resets to the stage.
Orthographic projection matches image sizes across the different layer heights.
The player can fly, land, fall and turn normally. Menus close after Start scene.
The HUD is hidden automatically; F1 toggles it. Clouds, entity shadows and view
bobbing are temporarily disabled, particles minimal, view distance at most 2
chunks, simulation distance at most 5, and FPS at most 60. Existing lower values
are preserved. Viewing settings are restored on Stop, disconnect or game exit.
Controls offer pause/resume, reset camera,
orthographic/perspective toggle, and stop. **Stop and restore** removes the
session's entities and chunk tickets and restores the player's starting position
and game mode. Playback also stops when the owner disconnects or the server closes.

This version supports a local singleplayer world. It does not send scenes to a
remote dedicated server. Resource packs must match those used during capture;
shaders or different lighting can change the result. Baby and pose variants are
not captured. Audio is not
imported. During background validation the decoder packs each frame's alpha-aware
layers once, writing a compact temporary binary cache with an offset index.
Playback bulk-reads cached records on one worker and prefetches the next frame;
it does not parse JSON or repack skipped frames. Only current/prefetched frames
are in RAM. Stop and failed/cancelled loading close and remove the temporary file.
The cache needs temporary disk space with a 256 MiB reserve and a bounded heap
budget for its index.

The playback clock starts after the first frame is assembled, uses elapsed real
time and excludes explicit playback pauses. Outdated frames are skipped if the
world cannot keep up, preserving duration instead of stretching the video.
Unchanged actors keep their IDs; retired actors are reused for new shape IDs of
the same mob type. Only changed transforms, scales and poses are applied. World
updates still have a 4 ms budget per server tick, with no extra eight-spawn cap;
this is not a guarantee that every scene can achieve its source FPS. Only playback
mobs use a one-tick network tracking interval; ordinary mobs are unaffected.
Parsed ownership/pose/scale is cached until tracked metadata changes, including
in the rendering path. The player menu reports actual scene frames/s and skipped
frames, which are separate from rendering FPS. Server-driven entity updates can
run at most once per server tick (normally 20/s).
Chunk loading is requested with tickets and checked without
blocking; a 20-second chunk timeout cancels playback. Stage scale is uniform,
with individual mob scales at most 8 and total stage height at most 128 blocks.

**Options → Delete other loaded entities** is OFF by default. Enabling it
irreversibly discards all currently loaded non-player entities in every dimension
before playback, including mobs, dropped items, item frames, boats and displays.
Discarding does not create drops. Unloaded chunks are not edited. Stop does not
restore these deleted entities.

If the client or server stops responding during playback for ten seconds, a
background diagnostic writes `teekasfigure_exports/playback-stall.txt` containing
thread stacks and deadlock information. Normal playback only updates heartbeats.

Version 0.1.3 bypasses vanilla camera-box recession for orthographic frustums.
That perspective-only loop cannot terminate for narrow orthographic scenes and
was freezing the render thread. Existing scene packages can be used unchanged.
Version 0.1.4 adds the elevated stage, frame cache, actor reuse and real-time
scheduling described above. Re-exporting brushes or regenerating scenes is not
required for these playback changes.

Build the JAR with JDK 21: `gradlew.bat assemble`. This release was assembled
without running regression tasks or launching Minecraft; in-game FPS remains
to be measured on the target machine.

Bundled translations work without a resource-pack loader; native TinyFD dialogs
work with AWT disabled. New bat captures use a horizontal flight pose, axolotls
spread their legs, and axolotl/tadpole fins have a small roll to expose their
zero-thickness polygons to an exact top-down camera. The same poses run in the
world. Re-export and re-import the brush set to use these new poses; old scene
packages retain their old poses for compatibility.
