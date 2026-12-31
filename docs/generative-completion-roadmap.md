# Generative scene completion: roadmap

*Written 18 December 2026. Status (31 December): 6b's two training seeds are trained, their checkpoints chosen on Town01, and both tested: the Town10HD test (slightly under 6a: −0.005 / −0.004 F, mean over sampling seeds, and under it at every sampling seed; one town, no CI) and the step 7 check on the 10 AV2 places (both seeds 0.008 F under 6a, still +0.164 over the baseline); numbers reviewed (section 4, steps 6b and 7). Their 3D and camera figures are drawn and reviewed, not yet checked by the person. Status (29 December): step 6a is done and decided. Its CPU part (the CarlaCola re-simulation, training windows, the Town01 validation town, teacher samples, the scorer and the two teachers' code) was checked by the person. PatchScene trained for 24 h on 4 GPUs (25–26 December) and SSC-Priors for 31 h on one (26–28 December). Checkpoints and SSC-Priors' threshold were chosen on Town01, Town10HD was tested once, and the person checked the pictures. The person decided to continue to 6b, with PatchScene only, and to start step 7 on AV2 beside it (decision log, 28 and 29 December). Step 7's design-check read on the 10 training places is done and its numbers reviewed (PatchScene dF +0.171 at 0.2 m, 10/10 places); the person checked its pictures. Report-only camera checks of what the score cannot see are done and reviewed on the 10 design places (PatchScene's off-tree sky-contradicted share 2.5–3.1% vs 1.1%, a lower bound); the person checked the sky-mask sheet, the sky-hallucination sheet and the 3D views. 6b's data is built (904 samples, 1,589 with 6a's); its sheets were reviewed and checked by the person, who gave the go for its training (29 December). Its training started the same evening on 2 GPUs per seed, the person's choice (seed 0 on GPUs 0 and 2, seed 1 on GPUs 1 and 3), which makes 6b against 6a confounded (data and global batch). On 30 December the person kept 2 seeds, for a backup on 31 December: each gets the full checkpoint choice, then the step 7 check and the Town10HD test, expected done about 10:00 on 31 December. Before that (23 December): steps 1 and 2 are done, the CPU part of step 3 is done and its pictures were checked, step 4 is done and reviewed (with a camera check and a clustering check) but its pictures are not yet checked by a person, a segmentation check of step 4 (LitePT and SAM3) is done and reviewed, its wrong-vehicle sheet was checked by the person, and a combined filter decided from it is built and reviewed; the person checked its sheets and kept it for people only (vehicles keep their box points), and it now runs on every sweep. Step 5 (one export format) is done and reviewed; the person asked for camera checks of its changed and ground layers, which are done and reviewed; the person checked all of them (24 December): the ground pictures and all 50 changed-voxel picks, keeping every call. The CARLA simulation covers four towns. A review on 20 and 21 December corrected several numbers from 20 December (decision log). Later phases are only outlined.*

**Project goal.** Train an image-only feed-forward geometry model (Instant NuRec style). A generative head starts from noise and outputs the complete scene, including surfaces the cameras did not see. A LiDAR completion model is the teacher. It is used only in training, and its completed cloud is never encoded into tokens.

**Goal of Phase 1.** Find out whether a LiDAR completion teacher, retrained on synthetic cities, adds correct hidden surfaces to our own merged LiDAR. Phase 1 trains no student.

**Related docs:** `claude/lidar-completion-teacher-models.md` (which teachers and why), `claude/geometry-generative-completion-survey.md` (related work), `claude/a6-mmtrellis-procedure.md` (vehicle pooling), `claude/gaussian-fm-plan.md` (ground rules).

**The "done when" thresholds and the stop rules are guides, not strict gates.** A step can pass with a missed number, or fail with a good one. A stop rule that triggers means "look closely and decide", not an automatic stop. After every step, the results are visualized and a person checks them before the next step starts (see section 4).

## 1. Decisions so far

| Topic | Decision |
|---|---|
| Static layer | Merge several trips of the same place |
| Dynamic layer | Stays in its own log, accumulated along box tracks |
| Parked cars | Removed from the static layer and kept with their own log |
| AV2 alignment | Reuse the existing transforms. Check them, and refit only the groups that fail |
| Ground and road | TerraSeg gives ground. Road = TerraSeg ground + our camera road label |
| LitePT | Back in as a measurement in step 4, beside SAM3 camera instance masks (decided 2026-12-22; it was dropped on 2026-12-18). Its Waymo weights learned from human point labels, and there are none for AV2 or nuPlan |
| Held-out CARLA town | Town10HD (decided 2026-12-21) |
| 6a score | Reported per height band (decided 2026-12-21) |
| Teachers to train | 6a: PatchScene, with SSC-Priors as the non-generative control. GCA only if 6a looks promising (decided 2026-12-20). 6b: PatchScene only; SSC-Priors and GCA are left out (decided 2026-12-29) |
| 6b towns | Training adds Town04, Town06 and Town07 to Town02, 03 and 05. Town01 stays the validation town; Town10HD stays the test town, for its second and last use (decided 2026-12-29) |
| Use | Internal research only, never commercial (decided 2026-12-20) |
| Training data | Synthetic only (CarlaOcc). Real logs are for testing |
| Vehicle completion | Outside Phase 1. Step 4 only prepares the data |

## 2. Datasets and their jobs

| Order | Dataset | Trips in one frame | Boxes | Job |
|---|---|---|---|---|
| 1 | **AV2** | Our transforms, one rigid transform per log | Dataset boxes, training splits only | Multi-trip merge and held-out-trip test |
| 2 | **nuPlan** | Same city coordinates, needs re-registration | Auto-labelled by an offline system | More multi-trip places |
| 3 | **Waymo** | Not guaranteed | Dataset boxes, training splits only | Single-trip test on a LiDAR setup the teacher never saw |
| Synthetic | **CarlaOcc** | Simulated trips | Known | Teacher training and the only test of fully hidden surfaces |

nuScenes is not used in Phase 1. Its poses have a [fixed height](https://arxiv.org/pdf/2604.25405), which gives errors on roads that are not flat.

**nuPlan notes**
- About 120 of its roughly 1,282 hours have [sensor data](https://autonomousvision.github.io/py123d/datasets/nuplan).
- [MTGS](https://github.com/OpenDriveLab/MTGS) (Apache-2.0) has code that registers trips with KISS-ICP. It flags a trip that differs from its logged path by more than 0.5 m on average or 1 m at either end. This catches only failures, so also apply the check in step 2.
- Five LiDARs are merged into one cloud. Version 2 of the [point file](https://github.com/motional/nuplan-devkit) stores a LiDAR ID per point. Our files have it (`lidar_info`, checked 2026-12-20 on one log). But only 2 Hz is on disk (380 of 3,800 sweeps in that log), so full-rate data needs a download.
- TerraSeg was not trained on nuPlan. Check its output by eye first.

**Waymo notes**
- The [documentation](https://waymo.com/intl/fil/open/data/perception/) puts the origin of the global frame where the vehicle started. The location field gives only the city. No paper that merges Waymo trips was found.
- Quick check: plot the raw poses of all segments in one city. If paths overlap and walls match, Waymo can move to multi-trip.
- *Found 2026-12-20:* the mapnn repository already answers part of this (`tools/maptrv2/gen_waymo_geosplit.py`). Segments share a frame in x and y (151 log pairs within 5 m), but not in height. Multi-trip needs a height fit first.

## 3. Rules

1. **Reserved places.** Keep all 150 AV2 geo-val logs out of tuning, including the 61 dev logs. Also remove every other log that covers the same places. Make the same kind of list for nuPlan and Waymo. Split by place, not by log.
2. **Boxes.** Dataset boxes are allowed on training splits only. On reserved places use detector tracks. For AV2, the training split is geo-train, including the logs of AV2's official val split that it holds (decided 2026-12-21).
3. **No human semantic labels** for training or for tuning thresholds (lidarseg, Waymo point labels, Occ3D, HD maps).
4. **Source tag on every point.** Observed or generated. Measured points are always kept. Generated points never enter occupancy or map labels.
5. **Statistics.** The unit is the place, or the town for CARLA. Report a 95% bootstrap CI over places. With only one test town, report its value without a CI. Use 3 seeds for the final teacher comparison.

## 4. Phase 1 steps

### After every step: visualize and verify
1. Make the pictures listed below and report them next to the numbers.
2. A person looks at them and decides: continue, fix, or stop.
3. Write the decision and the reason in the decision log. This matters most when the decision goes against the number.

| Step | What to show |
|---|---|
| 1. Audit | Map of the places and trips. Merged cloud with 1, 2, 3 … trips, new surface in a different colour |
| 2. Alignment | Top view and side cuts through walls, poles and road, one colour per trip, before and after any refit |
| 3. Static layer | Merged cloud coloured by label. Removed points in a separate colour, to see trails and wrongly removed surfaces |
| 4. Dynamic layer | Pooled vehicles in the box frame, moving next to parked. Single-frame pedestrians |
| 5. Export | Occupied / free / unknown slices, one AV2 place next to one CARLA scene |
| 6. Teachers | Input, each model's output and the CARLA truth side by side. Hidden surfaces and points in free space highlighted. Several samples per scene |
| 7. Real test | Input trips, completed cloud and held-out trip overlaid. Correct, missed and wrong surfaces in different colours |

- Use the same places and the same camera views every time, so that results can be compared.
- Always include the worst cases by number and a few random ones, not only good examples.
- Until the final test in step 7, show training places only. Looking at reserved places while tuning is also a leak.

### Step 1. Audit the places
- From `adjacency.json`, count AV2 training places with 3 or more trips.
- Choose about 10 of them: straight roads, intersections and slopes.
- Merge 1, 2, 3 … trips and measure the new surface that each trip adds, in 0.2 m voxels.

*Done when* the table of places and coverage exists.
*Stop rule (guide):* if extra trips add little new surface, consider single-trip merges and skipping multi-trip work on nuPlan.

**Result (2026-12-20).** Code in `world-x/scene-completion`, pictures in `world-x/outputs/completion/step1/figures/`.
- 45 groups (331 logs) are usable after setting aside geo-val, geo-test, the official test split, 5 logs in no split and 22 training logs within 120 m of geo-val or geo-test. The full list is `step1/reserved.json`.
- A group is not one place: its trips often share only part of their paths. The unit is therefore a *spot* (50 m radius). 95 spots in 36 groups have 3 or more trips.
- New surface per trip, median over spots: trip 2 adds 21%, trip 3 5.2%, trip 4 2.8%, trip 5 1.6%, trip 6 1.2%. Two halves of the same trip differ by 0.5% (median over spots, in the same unit as the gains). Trips 2 to 6 add more than that at every spot, trip 7 at 14 of 17 spots. *(Corrected 2026-12-21: the first version compared the gains with a noise level of 1.5% in another unit, and said that from trip 5 on the gain was noise.)*
- Surface that only one trip saw, which the first version of step 7 scored: median 2.2% of the merge (4.0% at spots with exactly 3 trips). It is at or below the noise level at 4 of 95 spots (first version: 39).
- With one input trip, the other trips add a median of 20.4% of the merge (mean over input trips, 95 spots). This is what step 7 now scores.
- The 10 chosen spots and fixed camera views are in `step1/views.json`.

### Step 2. Check the alignment
- Apply the existing transforms to full-height clouds.
- Measure the gap between trips on walls and poles. The September 2026 fit already used them, so this is a check but not an independent test. (Corrected 2026-12-20: only the older fit used paint, crosswalks and curbs alone.)
- Report along-road, sideways and height error separately.
- For groups that fail, refit with walls and poles added.

*Done when* the median gap is around 8 cm or less, about half of a 0.156 m teacher voxel. If a group still misses this after the refit, look at the overlay and decide whether to keep it.

*Why this check is needed.* The notes of July 2026 say that some collections look misaligned. A toy test points to one possible cause. On a synthetic straight road with a 0.5 m offset, fitting on paint and curbs left a mean along-road error of 0.145 m (worst 0.521 m, 8 seeds). Sideways error was below 1 cm. Adding walls and poles reduced the along-road error to about 1 mm. Real places with intersections should do better than this toy case.

**Result (2026-12-20).** Pictures in `step2/figures/`, all pairs in `step2/pairs.parquet`.
- There are two transform files. Use only `PseudoMapTrainer/RoGS/datasets/av2/multi_trip_collections/transforms.json`. The copy in `/home1/irteam/data/av2/` is an older fit that moves logs by up to 597 m.
- 1,215 trip pairs at 171 spots in all 45 groups: the median wall gap is 3.5 cm. The median leftover shift is 1.6 cm along the road, 1.8 cm sideways and 1.4 cm in height. The measurement itself is good to about 1 cm (median) and 4 cm (95%).
- 39 pairs (3%) at 21 spots exceed 8 cm, at most 11.8 cm, mostly sideways. The same two logs can agree at one spot and differ at the next, so shifting a whole log would not fix them. Whether a small rotation would was not tested, and no refit was done.
- Leaving out 25 of 607 trip-at-spot entries removes every pair above 8 cm. 92 of the 95 spots keep 3 or more trips.
- Control: with the older file, the same check reports shifts of 59 cm (`train_033`) and 49 cm (`train_006`).
- *Decided 2026-12-20:* leave out the 25 misaligned trip-at-spot entries, keep all groups. In the 10 chosen places this is one trip in `train_002_000` (11 stay) and one in `train_013_000` (6 stay).

### Step 3. Build the static layer
The current static cloud is not enough. It keeps only road points in a thin height band, so buildings, poles and trees are missing.

1. Keep all points at full height, with sweep ID, trip ID and sensor origin.
2. Remove everything inside the boxes of movable objects, with a small margin. Include parked cars.
3. Apply a free-space check for objects without a box. Cast rays from each sensor origin, and drop a point if several other sweeps saw through its place. Protect ground seen at a low angle and thin poles.
4. Compare trips. Mark places that changed (construction, new parked objects) as "changed".
5. Label ground with TerraSeg on single sweeps, then add the camera road label.

*Done when* no visible trails remain in the 10 places, checked by eye, and the share of removed static points is reported.

**Result, CPU part (2026-12-21).** Items 1 to 4 are done for the 10 places. Item 5 (TerraSeg) waits for a GPU. Code in `scene_completion/static_layer.py`, labels per trip in `step3/<spot>/`, pictures in `step3/figures/`.
- Each point gets its ray origin from its firing time (both sensors, 5 ms slots), and rays are traced through 0.2 m voxels. Points get one of four labels:
  - *in a box*: inside the box of a movable object, parked cars included. Bollards and signs stay static.
  - *seen through by its own trip*: in at least 3 of the trip's sweeps a ray passed through the voxel with no return nearby, and these are at least 80% of the sweeps that either saw through it or had a return nearby.
  - *changed*: at least one other trip saw through the voxel, and at least as many as have static surface there.
  - *static*: everything else.
- The free-space check never removes points in the ground voxel or the one above it, that is 0.2 to 0.4 m over the ground (the *ground guard*).
- The thresholds were tuned on 3 places (`train_015_000`, `train_094_000`, `train_165_000`). Medians over the other 7, range in brackets:
  - Test against the boxes: the free-space check alone, ignoring boxes, flags 97.7% (95.2 to 98.5%) of the points in moving objects' boxes that lie above the ground guard. Counting the points under the guard (wheels, lower bodies), which only a box removes, it flags 89.6% of the whole object (86.7 to 93.1%). For parked cars: 92.1% above the guard, 83.9% of the whole car (72.9 to 90.6%). The own trip alone flags 40% of the moving points and almost none of the parked ones (at most 0.09%). Parked cars need the other trips.
  - Static surface removed, by the number of other trips that have static surface at the same place (box-free points above the guard):

    | Other trips with surface here | 0 | 1 | 2 | 3 | 4 or more |
    |---|---|---|---|---|---|
    | Share of the points | 1.1% | 1.7% | 1.2% | 1.4% | 94.4% |
    | Removed | 87.6% | 60.6% | 70.2% | 25.3% | 0.6% |
    | Range over the 7 places | 57 to 98% | 33 to 92% | 17 to 86% | 2 to 66% | 0.04 to 2.4% |

    Where 4 or more other trips confirm a surface, 0.6% of it is removed (by eye, mostly in tree crowns). Where fewer confirm it, the layer removes most of it, because as many other trips saw through it. These are about 5% of the points and probably include real changes, but without truth this cannot be told apart from wrong removals.
  - Box margins (0.25 m) remove another 1.07% (0.74 to 1.35%) of the points above the guard where 2 or more other trips have static surface: probably walls, hedges, poles and curbs next to cars (not checked).
  - Voxels above the ground that 3 or more trips hit and that keep no static point: 2.35% (1.4 to 4.8%, worst `train_000_000`). This is a different check, not a stricter one: it misses partial losses and surface seen by fewer trips.
- Ground and road are kept. Of the points within 0.3 m of the geometric ground, 93 to 97% stay static, 3 to 7% lie in a box (under and next to cars, since boxes reach 0.25 m below their bottom), and none are removed by the free-space check. 98.7 to 99.9% of the 0.2 m ground cells keep at least one ground point (95.9% in `train_094_000`, which has 3 trips). Road and other ground are told apart only in item 5.
- In the pictures (checked by the agents, and OK'd by a person on 2026-12-21), no vehicle trails remain. A few car-sized blobs remain in the parking lot of `train_050_000`, probably cars without boxes that were parked there in every trip, which no free-space check can remove. Tree crowns are thinned but kept.
- With only 3 trips, `train_094_000` flags less: 82% of the moving points and 30% of the parked ones above the guard.
- Steps 1 and 2 still remove bollards and signs, which step 3 keeps (0.07 to 0.15% of the points). This is harmless, but inconsistent.

### Step 4. Build the dynamic layer
- **Vehicles:** pool points in the box frame within one log. Reuse the A6 refinement: time offset search of ±50 ms, then per-frame box refinement in x, y and yaw.
- **Pedestrians and riders:** keep single frames. They change shape, so rigid pooling smears them.

*Done when* moving vehicles are at most about 1.5 times as thick as parked ones (the A6 check) and look clean by eye. *(Changed 2026-12-21, for the person's check: the thickness ratio passes even with no correction, so it cannot fail. The gate is now the up/down check below, set before its numbers on the untuned places were seen.)*

**Result (2026-12-21).** Code in `scene_completion/dynamic_vehicles.py` and `dynamic_people.py`, outputs and pictures in `step4/vehicles/` and `step4/people/` (`figures/`). One reviewer agent checked both and reproduced the main numbers. Numbers are medians over the 7 untuned places, with the range over places in brackets.
- *Timing.*
  - AV2 corrects each sweep for ego motion to the sweep time, but a point fires up to 107 ms later. The up and down LiDARs pass the same direction about 50 ms apart, so a moving object leaves two copies, speed × 50 ms apart.
  - Each point now goes into the box pose interpolated to its own firing time plus δ = −60 ms. The box annotated at a sweep shows the object about 60 ms later.
  - δ was chosen on the 3 tuning places by the share of points of vehicles faster than 4 m/s that fall in their box: 97.3% at −60 ms (flat from −75 to −55 ms), 86.0% at δ = 0 and 94.8% with sweep timing.
  - The review found that the best δ depends on direction: about −85 ms ahead of the ego, −50 ms behind. One value is kept for the whole package (`av2.DELTA_NS`).
- *Vehicles.* Points are pooled per track in the box frame, with a ground cut 0.15 m above the box bottom, then refined with A6's 4-DoF ICP. Point timing replaces A6's time search.
  - The untuned places have 649 moving tracks (median speed at least 1 m/s), 547 parked and 244 stop-and-go (813, 694 and 306 in all 10 places). Articulated buses and trailers bend, so they are left out of the medians.
  - *Up/down check.* On moving tracks, the gap between the two LiDARs' copies of an end face must not follow speed (|slope| ≤ 0.1), and must be at most 1.5 times that of parked cars:

    | Stage | Slope | Gap, moving / parked | Passes |
    |---|---|---|---|
    | Sweep timing | 0.69 | 22.0 / 3.6 cm (6.1×) | no |
    | Point timing + δ | 0.004 | 2.9 / 3.7 cm (0.79×) | yes |
    | + ICP (final) | 0.005 | 3.0 / 3.6 cm (0.83×) | yes, at every place (0.71 to 0.93×) |

  - Thickness, moving / parked: 1.26 with sweep timing, 1.19 with point timing, 1.18 (1.01 to 1.25) after ICP.
  - End-face spread (secondary, noisy per track): moving 17.4 → 9.3 cm, parked 10.2 → 9.2 cm.
  - *Not met: clean by eye for every fast vehicle.* Some fast cars and buses still show layers along the track, for example a bus at 7.5 m/s with an end-face spread of 34 cm. The up/down check cannot see this error between sweeps, because δ and ICP move a sweep's up and down points together. Only the end-face spread sees it, and ICP partly fits that.
  - Other defects: clutter on trucks, and sparse far buses. Points inside a neighbouring box stay in a pool, which is rare except for cab and trailer: one cab keeps the trailer face behind it, 14% of its pool.
  - Dropped after review: a per-sweep shift along the track. It improved the numbers it was tuned on, but also lowered the end-face spread of parked cars, which have no motion error (10.45 → 8.21 cm). Fitted on one end, it made the other end worse (3.38 → 4.23 cm, better on only 36% of tracks).
- *Pedestrians and riders.* Single frames in the box frame, with the ground cut 6 cm above a plane fitted per frame.
  - Counts: 1,382 pedestrian tracks in the untuned places. 22 of 26 riders are paired with their bicycle, motorcycle or wheeled device. Of the two-wheelers, 22 are ridden, 92 parked and 10 unridden (all 10 places).
  - Points in the 0.25 m margin outside the box: 4.66% (4.02 to 12.17%). 53.4% (48.0 to 64.8%) of frames have at least 20 points in the box. A frame has a median 217, 88, 35, 16 and 9 points at 0–10, 10–20, 20–30, 30–40 and 40–60 m.
  - Point timing closes the gap between the two LiDARs' copies: pedestrians 6.5 → 2.3 cm, bicyclists 19.3 → 3.4 cm, motorcycles 53.1 → 1.9 cm.
  - Ground left within 0.1 m above the cut: 0.15% of the body in the margin, 1.76% under the box. Feet stay in the pictures.
- *Static surface near objects (both).* A point counts as static if at least 2 other trips have static surface in its 0.2 m voxel (step 3).
  - In a box's margin such points are removed. Inside the box they are only flagged, and never within 0.4 m of the ground under the box.
  - Why: removing them inside the box deleted a real pedestrian at a bus stop, where buses had stood on other trips. Without the 0.4 m guard, 35 to 50% of the points below 0.2 m on moving objects (feet, wheels) were flagged.
  - The cost: clutter inside boxes stays in the body, flagged, for example a hedge, a glass door, a fence through a dog's box and a tree over a parked car.
  - Removed in the margin: for vehicles, 0.017% of moving pools, 0.19% of parked (up to 3.6%) and 0.37% of stop-and-go; for people, 1.57% (1.03 to 2.73%) of the body. The rule applies only inside step 3's grid, which holds 88.8% (63 to 97%) of the moving vehicle pools.
- *Not fully held out.* The end-face measure, the dropped shift's guards and the end-face constants were designed by looking at 6 cars from untuned places. The static rule for people was decided with pictures that include untuned places.
- *Step 3 caveat.* Standing people without boxes, at places where people often stand, may count as static surface in step 3. The camera check below found one: a person standing at a shop window, mostly flagged static. Not measured.
- *Camera check (2026-12-22).* Every instance in the step 4 figures is also drawn on the ring camera images of 4 of its frames (`figures/*_cam.png`, made by `scene_completion/camera.py`). The points are moved with the box track to the image time, and projected pinhole: the images are already undistorted, and the AV2 API also ignores the distortion coefficients. Reviewed.
  - A parked car on every vehicle sheet works as a control: its points sit on it in every frame where it is visible. No frame shows a timing miss. Where points sit off an object, the object is hidden behind a nearer one, the box is wrong, or the pool holds clutter.
  - What the images add: a point belongs to an object only by lying in its box (plus the margin, ground and static rules above); there is no clustering or segmentation. So whatever lies in the box stays: the trailer face behind a truck cab, a sign standing in a parked car's box, a bus in the next lane inside an oversized shuttle box, scenery in an armoured truck's pool, people walking next to each other, planters and door frames in the margin. How much of the pooled points this is was not measured.
  - The two standing pedestrians flagged 100% static at 30 m are a glass door and a hedge next to the people, not bus stops.
  - Some annotated boxes are off: the shuttle's box is about 1 m too wide and 0.8 m too tall, and its heading is 2.2° off its motion. One pedestrian box is offset toward a street tree for 1.2 s, and most of its outside points are the tree.
  - Two of the three moving two-wheelers without a rider are parked; their boxes drift 1.1 to 1.4 m over 8 to 10 s, just past step 3's 1 m rule.
- *Clustering check (2026-12-22).* How often does an object's frame fall apart into separate clusters, and are the extra clusters other objects? Reviewed.
  - Method (`scene_completion/clusters.py`, the `clusters` stage of both modules): single linkage with a link radius of max(0.3 m, 2 × range × the gap between the point's beam row and its neighbours), from the point's own LiDAR. The main cluster has the most points in the tight box. A frame is split when clusters of at least 3 points outside the main one hold at least 10% of its points. Each split is tagged by whether a cluster reaches the tight box or lies only in the margin. 30 split and 10 unsplit frames per module were judged on the camera images (`figures/clusters_*_cam.png`, calls in `clusters_validation.csv`).
  - Vehicles, median over the 7 untuned places: 3.3 / 10.4 / 31.8 / 42.4% of frames split at 0–10 / 10–20 / 20–40 / 40–60 m. Splits lying only in the margin are at most 0.4%. Of 30 judged splits, 17 are the vehicle itself cut at glass, roof or interior, 5 the vehicle cut by something in front of it or across an empty pickup bed, 2 another object (a kerb row, a neighbouring parked car), 6 unclear. All 10 unsplit frames show only the vehicle.
  - People: 1.0% of frames split (0.2 / 0.8 / 1.3 / 0.7% by band). Splits lying only in the margin: 5 other objects, 0 the person, 1 unclear. Splits reaching the box: 5 other objects, 11 the person (mostly legs or feet cut off), 8 unclear.
  - The named cases from the camera check: the trailer face behind the truck cab is its own cluster (33% of frames); the sign in the parked car's box does not form a cluster but cuts the car in two; the next-lane bus and the armoured truck's spill do not show at all (the spill appears only in the pool, not in single sweeps); the glass door, hedge, dog fence and lamp-post bike never split off; the sign above one pedestrian does (24 of 74 frames).
  - Reading: clustering is not a usable filter. A vehicle split is mostly the vehicle itself, and clutter that touches a person stays joined. Only for people are margin-only clusters reliably clutter, and they are rare (0.2% of frames).
  - Found on the way: AV2 logs number their lasers in two orders. 67 of 78 logs use firing order, like the logs the beam table was measured on; 11 number by elevation (one shared permutation). The up/down block is the same in every log, which is all that steps 1 to 4 use; the clustering check looks beams up per log (`clusters.laser_map`). The first runs used the wrong rows in those 11 logs, and a mirrored rule for the down LiDAR; both were fixed and rerun.
- *Segmentation check (2026-12-22).* Which of an object's points do SAM3 camera masks and LitePT call the object? Measured on the same frames, not combined, membership unchanged. Reviewed.
  - Method (`scene_completion/semantics.py`, `sam3_masks.py`, the `semantics` stage of both modules): every 10th sweep (1 Hz), 8,652 ring images. SAM3 (image model, 12 text prompts, default score 0.5, untuned) gives instance masks. A frame's points go into the camera that sees most of its box, at the image time. Per point: in the object's mask (self), hidden behind a nearer LiDAR return outside the mask, in another instance's mask (other), or in no mask (none), plus the pixel distance to the object's mask. LitePT: the existing LitePT-S (Waymo) labels per point.
  - Vehicles (13,814 frames), median over the 7 untuned places, 0–10 / 10–20 / 20–40 / 40–60 m: SAM3 finds no mask in 0.4 / 1.4 / 4.5 / 7.8% of frames (box trucks 12.7%, large vehicles 10.6% over all bands). In found frames, other is 0.5 / 1.5 / 1.7 / 1.9% and none 2.8 / 3.4 / 3.5 / 4.4% of in-image points. LitePT calls 6.9 / 2.0 / 6.4 / 49.9% of points not vehicle. Inside the vehicle's own SAM3 mask it still says building on 40% at 40–60 m (and on a box truck at 12 m), so that share is LitePT's error.
  - People (8,328 frames): SAM3 finds no mask in 9.5% (strollers 34%). In found frames other is 2.4% and none 10.9% of visible points; 53% of the none points lie 3–10 px from the person's mask, 85% at 40–60 m. LitePT calls 17.8% of body points not a person, mostly building.
  - Judged on 40 frames per module by the agents; the reviewer re-judged 9 people frames and 13 vehicle frames and agreed: SAM3's mask is on the right object in 35 of 40 people frames and none wrong (re-judged: 34 and 1 wrong, see below). For vehicles, 10 masks are wrong: 6 on large vehicles (a large vehicle, a cement mixer and a half-hidden bus get a small car's mask) and 4 on a car hidden behind a wall (ed978b), where SAM3 masked an unannotated car beside the box. The agents had called those 4 "right?"; the person corrected them on 2026-12-22. LitePT's "not the object" calls are mostly its own error: 17 of 20 people frames, all 20 far-vehicle frames. SAM3's "not the object" points on random frames sit mostly on the object's own mask edge; its real catches are a car door, a cabinet, a wall, a lamp post and branches. **Re-judged (2026-12-22):** the first people sheets drew each point in another point's colour (point table and drawn points paired in different orders; 20–60% of points), so all 40 + 8 people panels were judged again on fixed sheets (a regression test covers the pairing; the vehicle sheets were never affected, all 74 judged vehicle frames checked). 5 people calls changed: SAM3's mask is now right in 34, can't tell 3, no mask 2, and wrong in 1 (9ac8bf30, the neighbour's mask; the object's points lie in a stroller mask). LitePT wrong in 17 of 20, the random frames' edge misses and the crowd check's worst 8 (7 right, 1 can't tell) are unchanged. The tables never changed.
  - Against clustering: of the frames clustering split, SAM3 places the people's margin-only extra clusters in no mask (81% of their points), and LitePT calls them vegetation or building.
  - Wrong-vehicle check (2026-12-22, the vehicles' counterpart of the people's crowd check; the `wrongveh` stage, reviewed). Of 13,128 found vehicle frames with the box centre in the image, the centre lies in the chosen mask in 85.1%, only in another instance's mask in 11.1% (0–10 m 1.7%, 20–40 m 14.6%) and in no mask in 3.9%. Agents judged 8 worst and 10 random frames of each kind (`figures/semantics_wrong_vehicle.png`): the mask is on another vehicle in 0 of the 10 random "other only" frames and in 1 of the 10 random "neither" frames. "Other only" is almost always a car behind an occluder: SAM3 masks its visible sliver and the centre lands on the occluder. "Neither" is mostly a mask split by a pole or a person, or a box truck with only its cab masked; on the 40-frame sheet it catches all 10 wrong masks (precision 10/14). Of the 4 wrong masks on the new sheet, 2 lie on an annotated neighbour, which a one-to-one match of boxes to masks would fix, and 2 on cars that have no box. The depth of the LiDAR returns inside the chosen mask against the box's depth looked like a separator on the new sheet (4 wrong cases, judged after the fact) but fails on the 40-frame sheet (right masks from −20.7 to +24.6 m; the cement mixer's wrong mask lies on a nearer car), so no rule follows from it.
  - Reading: SAM3's masks are a usable "is this the object" signal for people and regular vehicles, if edge misses within about 10 px are forgiven; they fail on large and unusual vehicles, and on an object the camera cannot see, where SAM3 may mask the car beside it. LitePT's labels are not usable for this on people or on vehicles beyond 40 m. How to combine them was decided on 2026-12-22 (decision log); the result is the next bullet.
  - *Combined filter (2026-12-22, the `combine` stage of both modules, reviewed).* A frame is filtered by SAM3 where SAM3 found the object (vehicles: and the box centre lies in its mask): points in another instance's mask, and points in no mask farther than 10 px from the object's mask, are dropped; hidden points and points outside the camera image are kept. Every other frame keeps its box points. LitePT filters nothing. Only the 1 Hz sampled sweeps have SAM3 masks, so the filter exists only there.
    - Vehicles: SAM3 filters 91.8% of frames (97.7% of points). 1.9% of points are dropped (2.1% on the untuned places, 0.4–3.6% per band and size); no frame loses all its points. Judged by an agent: of the 8 heaviest drops, 3 are wrong (a pickup whose bike rack is dropped: SAM3 masks only the body), 2 right, 3 can't tell; of 8 random frames, 1 right (a coupled trailer's front), 6 drop 1–160 points too small to judge, 1 drops nothing. The reviewer leans wrong on one of those (a ladder rack).
    - People: SAM3 filters 91.0% of frames (94.0% of points). 6.5% of points are dropped (another instance's mask 2.1, no mask beyond 10 px 4.5), against 11.6% under the verdict's own 3 px edge. Judged: of the 8 heaviest drops, 4 right and 4 wrong; of 12 random frames, 7 right, 3 wrong (the person's own edge, 2–5 points each), 2 can't tell. Almost every wrong drop is a point in another instance's mask: the person's edge in the mask of something behind it, or of a car in front whose outline the hidden test misses, and one wrong-person pick.
    - Known limits: loads carried above a vehicle (racks) are dropped; an object's edge in a neighbouring instance's mask is dropped; 15% of the vehicle points in SAM3 frames lie outside the camera image and are kept unchecked.
    - Used for people only (the person, 2026-12-22, after checking the sheets; decision log). Checked against the tables the same day. Vehicles: one pickup (7a7b66, rack and canopy) holds 15.6% of all dropped vehicle points, and the judged wrong drops outweigh the right ones 14,444 to 399 points; leaving it out, the judged drops are right in 3 frames and too small to judge in the rest. Kept by box points: 0.8% of vehicle points in another instance's mask, among them people beside a car, a neighbour in the box margin and a coupled trailer's front. People: 43% of the dropped points come from frames that lose at least a fifth of their points, where the judged drops are right 394 to 109 points (a car door, a wall, the car beside, a person above a scooter); in the other frames the judged drops are a few points each, right 15, wrong 12 and can't tell 14. The filter exists on the 1 Hz sweeps only, about a tenth of the people points. Since 2026-12-23 it runs on every sweep (step 5 result).
  - Known limits: one camera per frame (27% of vehicle points at 0–10 m fall outside it); an occluder the LiDAR did not hit, such as glass, is missed (a car top seen over a nearer SUV reads other, not hidden); points inside the object's mask count as self even if a same-class object stands in front (upper bound 5.6% of people self points at 40–60 m, 2.8% of vehicles').
- Source tags per point come with the export format (step 5).

### Step 5. One export format
The format is the same for real and synthetic scenes:
- static points with trip ID, sweep ID and source tag
- sensor origins and poses
- occupied / free / unknown state per voxel, at 0.1 m and 0.2 m
- dynamic objects per log, in the box frame
- masks for removed objects and for changed places

*Done when* one AV2 place and one CARLA scene load through the same data loader.

**Result (2026-12-23).** Done and reviewed. The 10 AV2 places and the 37 CARLA spots are written in one format, one folder per scene in `step5/<scene>/` (18 GB). `train_000_000` (12 trips) and Town03 `spot_36_8` (3 trips) load through the same loader. The loader is `scene_completion/scene.py`: pure numpy, with the format in its docstring. Code is in `export.py`, plus the 0.1 m carve in `static_layer.py`. The 7 Town10HD spots are exported but flagged held out, and appear in no picture or printed table.
- **Contents of each scene:**
  - `scene.json`: the frame, grid sizes, trips, code tables, split flags (tuned places; held-out town) and rule parameters.
  - Per trip:
    - every return with its sweep, laser, firing slot, label, box code and source tag (all *observed* today);
    - the sweep poses and sensor origins;
    - a 0.2 m and a 0.1 m grid of state (unknown / free / occupied), sweep count and object code.
  - Per scene: the changed and ground grids, the ground flag (per column: seen, filled in, or more than 0.3 m off its input; added 2026-12-23), the smooth ground (per column, off the 0.2 m levels; added 2026-12-24), and `vehicles.npz` and `people.npz` in the box frame. These are two files, not one, so the people part can be rewritten alone.
  - CARLA adds the true poses and the mesh truth (0.2 m only).
  - The two kinds of scene differ only in those and in the number of firing slots of the sensor origins (22 vs 1).
- **States.**
  - *Occupied*: a voxel with a static or changed return.
  - *Free*: step 3's seen-through rule, not occupied, and more than 0.3 m over the ground.
  - *Unknown*: everything else.
  - The 0.1 m grid covers the same extent with 8 sub-voxels per 0.2 m voxel, and uses step 3's thresholds unchanged (3 sweeps, 80%).
  - Times are ns on the LiDAR clock. A point's time is its firing time; a box pose's time is the instant it holds the object.
- **Checks.**
  - The new carve code reproduces step 3 bit for bit at 0.2 m on two logs.
  - Faster counting gives the same 0.1 m counts as the plain code.
  - Step 3's merge reproduces.
  - The reviewer recomputed the grids at both sizes, on both kinds of scene.
  - Box-frame points placed back at their firing time land on step 3's box returns of the same sweep. Medians on `train_000_000` / `train_013_000`:
    - moving vehicles 8 / 5 mm (on `train_013_000`: p90 24 mm, p99 7 cm);
    - parked vehicles 6 / 8 mm;
    - people 0 mm.
    
    The vehicle residual probably comes from step 4's per-sweep correction, which interpolating the poses blends.
  - The review also found two faults, fixed on 2026-12-23 before any use:
    - The box poses' times were off by 60 ms for vehicles but not for people.
    - In 3 places, every trip without people shifted the people frame index by one entry, so 1,462 frames pointed at another frame's points.
    
    The loader check now tests every group's lengths and index in all 47 scenes.
- **Shares of voxels** inside the 50 m disc, occupied / free / unknown in %. Medians over the 7 untuned AV2 places and the 23 fair CARLA training-town spots (no tunnels or elevated roads). "One trip" is the median over trips.

  | | 0.2 m, one trip | 0.2 m, merged | 0.1 m, one trip | 0.1 m, merged |
  |---|---|---|---|---|
  | AV2 | 0.94 / 15.8 / 83.3 | 2.34 / 25.2 / 72.4 | 0.36 / 12.7 / 86.9 | 1.16 / 18.1 / 80.7 |
  | CARLA | 0.76 / 18.1 / 80.8 | 1.07 / 21.6 / 77.4 | 0.33 / 14.8 / 84.9 | 0.53 / 17.3 / 82.3 |

  - Merged free ranges over places: AV2 19.2 to 53.1% (0.2 m) and 13.7 to 39.4% (0.1 m); CARLA 10.2 to 31.4% and 8.4 to 24.1%.
  - Free space is sparser at 0.1 m because the thresholds were not changed (section 8).
- **Free space against the CARLA truth** (3 spots, one per town). Free voxels that the mesh says are occupied:
  - 0.01 to 0.06% at 0.2 m, at most 0.013% at 0.1 m.
  - They are mostly 0.5 to 6 m up, and farther out than free space in general.
  - About half are foliage in Town05; very few are in Town02. The cause of the rest was not traced.
- **Changed.**
  - AV2: 2.00% of the static and changed points (0.80 to 3.33% over the 10 places; changed voxels are 12.3% of the occupied ones on the untuned places).
  - CARLA, where nothing changes between trips, so every changed point is false: 0.07% (0.00 to 1.44%, the highest being Town03 `spot_36_8`).
  - The reviewer found the cause on `spot_36_8`, sampling 40 voxels per trip:
    - Another trip's rays skim along a wall at a median of 1.3 to 8.3°. They pass through the empty part of a 0.2 m voxel that holds the wall, and end 23 to 96 m beyond it. That trip sees the wall edge-on, so it has no return nearby to protect the voxel.
    - Three wall and sculpture meshes hold 85 to 97% of these points.
    - The cause is not foliage, not pose error (2 cm or less) and not one-sided meshes.
  - The ground guard prevents this on the road. Walls have no guard, so AV2 facades probably get it too (not measured).
- **People on every sweep.**
  - SAM3 ran on 24,109 more images in 3.6 hours: 0.53 s per image, against 0.28 measured earlier, because the GPU was shared with training.
  - SAM3 now decides 89.1% of the people points (9.1% before), and finds the person in 91.0% of the frames.
  - It drops 6.59% of the points: 6.55% at 1 Hz, 6.60% on the other sweeps. At the 1 Hz sweeps the result equals the earlier one exactly.
  - Frames under 20 points (5.4% of the points) are not filtered and carry their own mode.
  - New sheet:
    - Worst 8: 5 right, 2 can't tell, and 1 wrong. The wrong one is a food cart that no prompt names. In the one frame where SAM3 matched it (to the vendor) it loses 845 of 899 points, which is 0.6% of the track.
    - Random 8: 3 frames lose 20 of 501 points at the person's own edge, the case the person accepted.
  - Parked bicycles lose 19.1%. On 9 frames from 6 of their 65 tracks, the dropped points are a lamp post, a cabinet, bollards and a signpost: right.
  - One ridden wheeled device loses 11.9%; not inspected.
- **Known quirks.**
  - In CARLA, box code 1 also covers CarlaCola vending machines, which `carla_mesh.VEHICLE` matches (section 8). It covers every parked-car hit inside the 50 m disc; the fair Town03 spots have none in range.
  - `ground` is the lowest observed surface per column, smoothed with an 8.2 m opening. Over raised areas the road cannot see, it can sit metres off the terrain: +4.3 m on the terrace in `spot_36_8`, where the lowest surface seen is trunks and canopy. "Height over ground" is wrong there. The voxels under it stay unknown, not free.
- **Cost:**
  - 0.1 m carve: 219 s per AV2 log (median, 77 logs, 3 workers), and 5.3 GB of counts.
  - CARLA step 3: 90 min at 0.2 m and 79 min at 0.1 m.
  - Export: about 25 min for AV2 and 20 min for CARLA, on 2 workers, at most 4.2 GB per worker.
  - Disk per scene: AV2 940 MB (215 to 1,661), CARLA training towns 213 MB.
- **Pictures** in `step5/figures/`:
  - occupied / free / unknown slices at 0.5, 1.5, 3 and 6 m over the ground, plus a cut across the road;
  - `train_000_000` next to `spot_36_8`, one trip and merged, at 0.2 m and at 0.1 m (100 m and 24 m windows);
  - the most-unknown, most-changed and random cases (`cases_0p2.png`).
  
  They were checked by the agents and the reviewer, not yet by a person. The people sheet is `step4/people/figures/combined_cam_all.png`.
- **Camera checks (2026-12-23), asked for by the person before deciding on changed and ground.** Code: `camera.scene_T_city` / `project_scene` (a scene point into an AV2 trip's ring image), `cam_view.py`, `mesh_view.py`, `changed_view.py`. Reviewed: every finding fixed, last check approved.
  - The step 5 pictures carry the ego and the 7 camera wedges on every map, with the matching images (`pair_cams.png`, `cases_0p2_cams.png`). CARLA has no camera; a render of the mesh from the same pose stands in.
  - **Changed voxels in every trip's images** (`figures/changed/<place>.png`, `judgments.csv`). Per place, the 3 largest 26-connected clusters and 2 drawn with chance proportional to size. One panel per trip shows the view its own LiDAR sees best: at the time of its returns when it has 50 or more of them, with hidden voxels marked.
    - Over the 50 clusters of the first sheets (before the step 3 fix; that file is kept in `before_step3fix/step5/figures/changed/`), judged by an agent and spot-checked by the reviewer: 26 real changes (15 seasonal: leaf-on against leaf-off months apart; 10 transient: unboxed parked cars and buses, unboxed people, tents, patio furniture, pipe sections, steam; 1 tree cut back), 12 surfaces still there (glass, wires, porous crowns, edges), 12 can't tell (mostly crowns where each season sees through what the other hits).
    - By the shape of the merged surface around them, 69 to 89% of AV2's changed voxels are scattered (foliage-like), 2.2 to 12.3% lie on walls, and 0.5 to 6.3% (typically 1 to 2%) on walls that the seeing-through trips met within 10° (the CARLA grazing cause). Free voxels inside crowns are not a threshold artefact: median 10 to 60 free sweeps.
    - Nearer passes see slightly more occupied (rank correlation −0.17 over 372 trips), about equally for real, still there and can't tell.
  - **Box timing in step 3** (`static_layer.py:202` tests boxes at the sweep time, without step 4's −60 ms): 9,920 static returns over the ground (0.0025%) and 3,595 of 792,715 changed voxels (0.45%) come from objects a box at firing time + δ would have removed. None of the 50 clusters is such a leak. Fixed and rerun 2026-12-23 (below).
  - **Slot defect in step 3** (`static_layer.py:201`): a return fired before its sweep's timestamp gets slot −1, so its ray starts at the last slot's origin (107.5 ms later, about 1 m at 10 m/s), and the export stores slot 255, which `slot_ns` and `origin` cannot index. 31,456 returns in 32 trips (0.005%). CARLA is not affected (one slot). Fixed and rerun 2026-12-23 (below).
  - **Ground estimate in the images** (`figures/ground/`, wireframe every 1 m, coloured by estimate minus its input, the lowest voxel with returns). Checked by the person 2026-12-24, together with `figures/ground_smooth/`: OK.
    - AV2: on observed columns it lies on road and sidewalk (the sweep's lowest returns a median 0.07 to 0.12 m above it). Patches 1 m or more over the input (1 to 70 m² per place) are single low voxels in the input. Columns 1 m or more under the input (248 to 862 m²) are 69 to 94% overhangs with seen-through air below (crowns, a garage's open decks, facades over glass); raised areas flattened by the opening are rare (raised plaza planters in `train_000_000`, about 100 m² at +1.2 m; a house roof). The raised lot behind `train_000_000`'s retaining wall is followed. Gap-filled columns (609 to 2,968 m² per place, mostly behind facades) cannot be checked against the images.
    - CARLA `spot_36_8`: the terrace top is 8.25 m over the street; on 1,661 m² the estimate floats 3.4 / 5.6 / 12.5 m (p10/50/90) over it, 92% of those columns gap-filled. Nearby, 471 m² of grass sit at street level, 8.15 m under it. Building roofs are marked and left out.
- **Step 3 fix and rerun (2026-12-23).** Both step 3 defects are fixed in `static_layer.py` and reviewed. The slot is clipped to 0–21. Each point is tested against the moving boxes at its slot's centre + δ (`firing_slot`, `track_paths`, `box_codes`); parked boxes stay at the sweep time, and a moving box wins where the two overlap. The export adds `ground_flag` (decision log). Everything was rerun after the RoGS training ended: step 3 at 0.2 m, the merge and the 0.1 m carve (1.8 hours on 4 and 3 workers), step 4 people and vehicles, the AV2 export, the CARLA ground-flag pass, and every picture (done 21:17). The old outputs are in `outputs/completion/before_step3fix/`. The comparison, reviewed and approved, is in `before_step3fix/compare/` (`report.txt`, `crosstab.txt`, `height_split.txt`); the picture is `step3/figures/boxfix_before_after_train_000_000.png`.
  - Slots: the 31,456 returns at 255 are now in slot 0. Positions, sweeps and lasers are identical on every trip.
  - Box codes over the 77 trips (659,230,597 returns): 222,553 returns entered a moving box and 140,425 left one (the camera check predicted 222,530 entering). 1,039 moved from a parked box to a moving one and 1,233 the other way, where the two overlap. The changes lie on the roads where cars drive; in one sweep, a car's front face (235 returns) was outside its own box before and is inside it now.
  - Static layer: 127,835 static returns are now in a moving box, and 116,062 released ones are static. 96% of both lie in the ground guard (0.4 m or less over the ground): road under the box. Above it, 5,661 car returns left the static layer and 5,112 returns joined it.
  - Merged grid inside the disc: 8,406 voxels (0.002%) changed state at 0.2 m and 20,201 (0.001%) at 0.1 m. At 0.2 m, 3,331 voxels stopped being changed and 2,540 became changed. Ground: at most 65 columns per place (0.033%) moved, all by 0.2 m except one column by 0.4 m.
  - Step 4: tracks, poses and people frames are identical. Vehicle points +11 of 100.0 million; vehicle static points −105 (all in `train_015_000`); kept people points +7 of 7.49 million. All 7 judged sheets (4 vehicle, 3 people) show the same frames as before, so their judgments carry over.
  - Export: the statistics move by at most 0.7% (relative). The CARLA scenes are byte-identical except for the new flag.
  - Ground flag inside the disc, by column, seen / filled in / off: AV2 60.6 / 28.1 / 11.2%, CARLA training towns 70.9 / 26.2 / 2.9%.
  - Changed-voxel sheets (`figures/changed/`): the sampling is unchanged (3 largest and 2 random per place, seed 0), but the rerun added, removed and resized small changed clusters in every place, which moved the seeded draw. All 50 judged clusters still exist (Jaccard 0.9996 or more), and no pick is a leak. 33 picks stay on the sheets with their calls (the 30 largest and 3 random); two reasons were updated for new numbers. 17 random picks are new; their calls are an agent's proposals, spot-checked by the reviewer (5 of 17). The person checked all 50 on 2026-12-24 and kept every call, correcting one reason: at `train_025_001` cluster 8218 no one sits, and in cea5f5c2 a bike parked between the bench and the camera hides 4 of its 10 voxels. `judgments.csv` now holds the 50 picks of the new sheets: 23 real changes, 11 surfaces still there, 16 can't tell. The largest picks are unchanged (19 / 5 / 6); the random ones are 4 / 6 / 10 (old random picks 7 / 7 / 6). The 17 dropped judgments (6 / 6 / 5), under their new ids, are in `judgments_off_sheet.csv`.
- **Majority-vote check of changed (2026-12-24), asked for by the person.** Changed is already a vote of the trips (static surface there, or seen through), but the point's own trip does not vote and a tie counts as changed: a voxel is changed when the trips that saw through it are one fewer than those with surface (2 hit it, 1 sees through: changed). A read-only check of a strict majority (more trips seeing through than with surface, every trip voting) on the current labels; nothing rerun. Script and tables in `outputs/completion/step3/vote_check/` (`vote.py`, `summary.txt`, per cluster `judged_vote.csv`). Not reviewed.
  - AV2, 789,796 changed voxels in the disc: a majority saw through 61.9%, tie 19.5%, a majority has surface 18.6% (9.2 to 69.8% per place, the most at the 3-trip `train_094_000`).
  - The judged clusters (the 50 on the sheets and the 17 off them), share of voxels a majority saw through: real and transient 86% (9 of 11 clusters mostly so), real and seasonal 65% (9 of 17), surfaces still there 60% (12 of 17), can't tell 55% (12 of 21), the cut-back tree 48%. The vote does not separate real changes from surfaces still there, because most trips also see through glass, wires and porous crowns. A merged state set by the vote would clear 12 of the 17 surfaces still there along with the transient objects. The calls were only looked at, not used to choose a rule (rule 3); the person checked the 17 new ones on the sheets afterwards and kept every call; the 17 off the sheets were made on the old sheets.
  - CARLA training towns (30 scenes, 3 trips each, every changed voxel false): a majority has surface 58%, tie 26%, a majority saw through 16%.
  - Counting sweeps instead of trips (seen-through share of all trips' sweeps over one half) is worse: 79% of AV2's changed voxels and 77% of the surfaces still there go to seen through.
  - Decided 2026-12-24 (decision log): the rule stays as it is.
- **Smooth ground (2026-12-24), asked for by the person** after the ground pictures: on flat road and sidewalk the wireframe shakes (`train_050_000`, `below_1m.png`). Reviewed and approved.
  - Cause (`outputs/completion/step3/ground_steps/`): step 3's estimate is built from voxel indices, so every column sits on a 0.2 m level (100% of columns). On the seen columns with 20 or more returns, 79–84% sit at their own returns' level, a median 4–5 cm under them, and 16–21% sit one level lower, a median 0.20 m under (`train_050_000` / `train_000_000`): where the road lies near a voxel boundary, the lowest voxel over all trips and the 8.2 m opening keep the lower level, in 1,300–2,800 small patches per place. The road itself is smooth (neighbouring columns differ by a median 2 mm, p99 3 cm). From a camera about 1.7 m up, a 0.2 m dip 8 m away moves a wireframe line about 1 m along the road.
  - Export: `grid_0p2.npz` gains `ground_smooth` (`export.ground_smooth`, spec in `scene.py`). On columns whose ground flag is 0, with 3 or more returns: the mean height of the returns outside movable boxes, of every trip, within 0.1 m of the mean of the input voxel's returns; then a Gaussian of 0.2 m over those columns only (it blurs a 0.15 m kerb by about 0.05 m on each side). Every other column: the estimate plus the offset of the nearest such column. `ground` stays as it was and remains the reference of step 3's guard and the free rule. An export-only pass (`export ground_smooth`) added it to all 47 scenes; every other array was checked byte-identical, and `export check` requires it. On AV2's seen columns it lies a median 6 to 10 cm over the estimate (0.1 m or more over it on 30–48%); on CARLA a median 0.
  - Pictures: `figures/ground_smooth/`, the same places, sweeps and cameras as `figures/ground/`; the zig-zags on flat road are gone (`before_after_train_000_000_side_left.png`).
  - Guard check, read-only (`outputs/completion/step3/guard_smooth/`, `summary_split.txt`): step 3's labelling rebuilt in memory reproduces `labels.npz` exactly on the 40 scenes (10 AV2, 30 CARLA training); rebuilt with the smooth ground as the guard's reference. The guard tests voxel centres, so in a column it moves one level exactly where the smooth ground is 0.1 m or more off the estimate.
    - AV2: 252,022 of 659 million point labels change (0.04%), 99.5% within 0.4 m of the ground (changed to static 183,000, seen to static 65,000); changed voxels 789,796 → 769,585 (−2.6%). By column: the lowered patches 59%, seen columns whose road lies in the top of its voxel 16%, columns flagged filled or off (offset copied from a neighbour; 37–59% of the disc in 8 of the 10 places, 17% and 20% in `train_000_000` and `train_025_001`) 24%.
    - Control, the smooth ground only in the lowered seen columns: 150,433 labels change (0.02%), changed voxels −1.2%. The patch defect alone is 60% of AV2's label changes and 46% of the changed-voxel drop; the rest is the guard changing meaning (more than 0.3 m over the surface instead of two levels over step 3's level).
    - CARLA training towns: 19,883 labels change (0.004%), changed voxels −2.4%; the control 7,964 (40%), −1.1% (45% of the drop).
  - Decided 2026-12-24 (decision log): step 3 stays as it is; `ground_smooth` serves heights over the ground.

### Step 6. Retrain teachers on synthetic scenes
**Data**
- Use the CarlaOcc scene meshes as the target. Its own LiDAR is too sparse to be the input.
- Simulate the AV2 sensors first, then the nuPlan sensors. Do not simulate Waymo's, so that Waymo stays an unseen sensor.
- Simulate several trips per place. Add range noise, the pose errors measured in step 2, box errors and holes from removed objects. Then run steps 3 and 5 on this data.
- Hold out whole towns. There are only 8.

**Simulation in four towns (2026-12-20, corrected and rerun 2026-12-21).** Town02, Town03, Town05 and Town10HD, 3 simulated trips at every spot that 3 recorded trips pass (spots at least 100 m apart). Code in `scene_completion/lidar_sim.py`, table `carla/towns.parquet`, pictures `carla/<town>/<spot>/overview.png`. Town02 is now a training town and must not be the held-out one.
- *Corrected 2026-12-21.* The first pilot (one Town02 spot) read the CarlaOcc poses as 20 Hz, but they are 10 Hz, so the ego drove at twice its speed. It also called surface reachable if any of 64 tries saw it from open air, a share that grows with the number of tries (38% never seen at 64 tries, 45% at 1,024, 51% at 4,096). Both are fixed and every number below is new. "Close to AV2" in the pilot was wrong.
- Simulator: 64 beams at AV2's measured elevations, both sensors, 10 Hz, 3 cm range noise (an assumption), and dropouts measured on AV2 (within 60 m, 1 to 5% of ground returns and 5 to 8% of others; at 60 to 100 m, 5.6 to 12.4% of ground returns and 5.3 to 6.2% of others; about 11% at 100 to 150 m and about 25% beyond; in runs of 1.6 firings on average). The ego still stands still within a sweep. Trip pose errors are drawn from the step 2 pairs under 8 cm. One seed.
- Truth: the static mesh, 600 points per m², vehicles left out. Mesh units and axes match the recorded CarlaOcc LiDAR (checked on Town02). It counts as reachable if at least 1% of 200 random checks see it from open air, which leaves out building interiors and a 0.5 m ground slab under Town02's road. The rule is stable from 200 to 4,000 tries (39.2 to 39.8% never seen at one Town02 spot). An independent open-air check at that spot finds 2.4 points more (42.2%), so the rule may be slightly conservative. Trees and bushes are reported apart, because how beams pass through foliage is not modelled.
- 37 spots. 7 are left out of the medians: a tunnel in Town03, and 6 spots on elevated roads in Town05 where 21 to 60% of the truth lies more than 3 m below the road. On the other 30:

| Median over spots | Town02 | Town03 | Town05 | Town10HD | AV2 |
|---|---|---|---|---|---|
| Spots | 5 | 9 | 9 | 7 | 95 |
| Reachable surface seen by no sweep | 41.8% | 25.5% | 22.6% | 33.4% | – |
| The same without trees and bushes | 37.6% | 23.5% | 16.2% | 37.5% | – |
| Trees and bushes, share of the truth | 37.7% | 17.4% | 48.7% | 18.1% | – |
| New surface from trip 2, measured about as in step 1 | 6.4% | 9.1% | 1.9% | 3.1% | 21% |
| New surface from trip 3 | 1.0% | 1.2% | 0.6% | 1.0% | 5.2% |

- Simulated trips add much less than real ones. Possible reasons, none tested: every simulated trip sees the same parked cars and no traffic, and each simulated trip is a window centred on the spot along shared lanes, while AV2 trips pass a spot anywhere in a log, in different lanes and directions. It matters little for 6a, whose inputs are single trips scored against the mesh.
- Points within 60 m per sweep, vehicles removed: 78,900 simulated (median over the 30 spots, 54,500 to 98,400) against 75,000 in AV2 (40 logs, every 10th sweep; log means 46,900 to 92,500). *(Corrected 2026-12-21: the first reference, 62,900, came from 4 logs.)*
- Most surface that no sweep saw is high up. Of the never-seen surface without trees (median over the 30 spots, heights from the spot's road height; the medians add to 92%), 15% lies below 0.5 m, 8% at 0.5 to 3 m, 33% at 3 to 10 m and 36% at 10 to 30 m. A rough split by shape (reviewer's check, not repeated) puts 46% of the part 3 m up and higher on walls and 21% on flat surfaces such as roofs. A single score would therefore mostly measure surface 3 m up and higher (about 70% of it). Upper walls alone are about a third of all never-seen surface. 6a reports it per height band (decided 2026-12-21).
- Held-out town. Town02, 03 and 05 share 21 to 49% of their large object models with each other. Town10HD shares 0 to 3% with them, which makes it the held-out town (decided 2026-12-21). *Measure (ad hoc, 2026-12-20; written down 2026-12-29):* a large object is an actor taller than 3 m, with more than 50 triangles and a longer footprint side over 4 m, that is not a vehicle or foliage; two actors are the same model if they have the same triangle count and the same height to 0.1 m, whatever their names; the share is the fraction of one town's large actors whose model occurs among the other town's. On the other hand, 80% of its large buildings have surface on at least 90% of their sides, against 92 to 99% in the others, so more of its hidden truth is missing.

**6a. Small test.** Train on about 3 towns and test on one other town, with one seed.
- *Set-up for 6a (2026-12-25, decision log).* Training towns Town02, Town03, Town05; validation town Town01 (downloaded for this; used only to choose checkpoints and thresholds); test town Town10HD, scored once and never shown. Training inputs are single trips: a window of 157 sweeps every 50 m along each of the 13 drives per town (about 500), plus the 1-, 2- and 3-trip inputs of the 30 three-trip spots. Both teachers see the same grid: 512 × 512 × 128 voxels at 0.2 m around the spot, from 2 m under the road to 23.6 m over it, input states unknown / free / occupied. Target: reachable static mesh surface, with unreachable surface and the outside of the disc ignored. Baseline: the input's occupied voxels plus one voxel at step 3's ground estimate in every column. Scores per height band (under 0.5, 0.5–3, 3–10, 10 m and up), trees apart: F-score on never-seen reachable surface at 0.2 m (and 0.4 m), and the share of generated voxels in observed free space. The CarlaCola fix (section 8) comes first, with a re-simulation of the 37 spots, step 3 and the export.
- *Result (2026-12-28, decision log).* Town10HD, scored once: pooled F on never-seen reachable surface at 0.2 m is 0.337 for the baseline, 0.556 for PatchScene and 0.653 for SSC-Priors, with free shares of 0, 1.4% and 10.0%. Both teachers beat the baseline (rule 1). SSC-Priors has the higher F, but it fails the free-space gate, so the two are not compared at a matched free share (rules 2 and 3). Single training seed, one test town. The person checked the pictures and decided to continue (go, 28 December); on 29 December 6b was narrowed to PatchScene.

**6b. Full training.** Only if we decide to continue after 6a: more towns, 3 seeds, then the nuPlan sensors. *Decided 2026-12-28: continue; set up 2026-12-29 (decision log).* PatchScene only, against the baseline; SSC-Priors and GCA are left out. Training towns Town02, 03 and 05 plus Town04, 06 and 07; validation town Town01; test town Town10HD again, its second and last use (nothing was tuned on it, but the 6a go decision looked at its numbers). 3 seeds, one after another on 4 GPUs with 6a's recipe (about 3 days). The nuPlan sensors come after this part.
- *Data (2026-12-29):*
  - **Samples:** 904 new training samples, 631 windows plus 39 spots × 7 inputs (Town04 378, Town06 344, Town07 182). The training list `step6/samples/train_6b_all.txt` holds 6a's 685 plus these, 1,589 in all.
  - **Never-seen share** (window medians): Town04 0.24, Town06 0.34, Town07 0.39, inside 6a's 0.24–0.54. Town07's target is 63% foliage, against 19–39% in 6a's towns.
  - **Ground outside the crop:** 13 samples have more than 10% of their truth columns without ground in the crop (1.4%; 6a's Town05: 2.9%). 10 are Town07 hills under the crop floor and 3 are over its top; they stay in training and are listed in `train_6b.ground_missing.csv`.
  - **6a untouched:** 6a's files are unchanged (550 + 187 md5s checked after every stage).
  - **Review and check:** the reviewer approved the six sample sheets (`step6/figures/samples_6b/`), and the person checked them on 29 December ("6b sheets OK, go").
- *Training (2026-12-29):* the seed chain (`train_patchscene_seeds.sh`) was first launched with a GPU waiter for all 4 GPUs (expected about 04:45 on 30 December). The person then chose to start at once on 2 GPUs per seed ("2 GPUs now"): the chain was stopped, and `train_patchscene.sh` now takes 2 to 4 GPUs (its launcher test updated, 13 pass).
  - **Recipe:** 6a's (batch 14 per GPU, lr 4e-4, EMA, 24 h, HOST_LIMIT_GIB 28, S_PER_STEP 1.16, LOG_EVERY 10), but on 2 GPUs: global batch 28, not 56, so each seed sees about half of 6a's samples in its 24 h. 6b against 6a is therefore confounded (data and global batch); the three 6b seeds share one recipe and compare with each other.
  - **Seed 0** (`--seed 777`): GPUs 0 and 2 from 20:44 on 29 December, run `step6/runs/patchscene_6b/seed0`. Plan: 1,589 samples × 9 crops, 511 steps per epoch, a val checkpoint every 12 epochs. First steps: 1.10 s/step, 116.7 GiB peak CUDA allocation per GPU, 2.8 GiB host memory per rank.
  - **Seeds 1 and 2** (`--seed 1777`, `2777`): `patchscene_6b/launch_seeds12_2gpu.sh` started seed 1 on GPUs 1 and 3 at 03:22 on 30 December, once both had 122 GiB free (1.13 s/step, 118.4 GiB peak reserved, with Phase 2's last decodes still on GPU 3 until 03:31), and was to start seed 2 on GPUs 0 and 2 after seed 0. On 30 December (13:30) the person kept 2 seeds, because the results must be backed up on 31 December: the launcher was stopped before seed 2 started, and seed 2 is not trained. Rule 5 asks for 3 training seeds for the final teacher comparison; 6b has 2.
  - **After training (the person's plan, 30 December):** for each seed, as soon as it has finished: the full checkpoint choice as 6a's (13 candidates on Town01 val16, 50 steps, EMA), then with the chosen checkpoint the step 7 check on the 10 AV2 places (sampling seed 0) and the one Town10HD test (scored as 6a's: seed 0 primary, seeds 1 and 2 the spread). An overnight chain runs it on the GPUs and the step 7 scoring and camera checks on the CPUs; 6a's predictions and scores are kept as they are. Expected done about 10:00 on 31 December.
- *Result (2026-12-31; numbers confirmed by the reviewer's own recount).* Done at 07:29 on 31 December. 6b against 6a stays confounded (data and global batch), 6a has one training seed and 6b two, and Town10HD is one town (no CI).
  - **Training:** both seeds stopped at the 24 h limit with `last.ckpt` saved: seed 0 at step 78,403 (20:45, 30 December), seed 1 at step 78,706 (03:22, 31 December).
  - **Checkpoint choice** (Town01 val16, 0.2 m, pooled): both seeds chose step 73,584 (epoch 143; different files). Seed 0: F 0.565, recall 0.442, precision 0.782, free share 0.38%. Seed 1: F 0.566, 0.445, 0.776, 0.37%. 6a chose `last` (step 74,348): F 0.538, 0.468, 0.633, 1.16%. Both seeds' F is flat at 0.556–0.566 from step 61,320 on. Seed 1's first checkpoint (step 6,132) generated nothing and could not be chosen.
  - **Town10HD** (second and last use; numbers only, never shown). Pooled over the 28 inputs at 0.2 m, sampling seed 0 (seeds 1 and 2 in brackets): baseline 0.337, 6a 0.556 (0.554–0.559), 6b seed 0 0.544 (0.552–0.557), 6b seed 1 0.552 (0.551–0.554). Free share 1.3–1.4% for 6a and both 6b seeds (baseline 0). 6b is under 6a at every matched sampling seed (6 of 6, by 0.002 to 0.012), and both 6b means (0.551 / 0.552) are under 6a's lowest sampling seed (0.554). Mean over the 3 sampling seeds: single trips 6a 0.557, 6b 0.550 / 0.551; 3-trip inputs 0.555, 0.554 / 0.558. Pooled and averaged over the sampling seeds, 6b has the lower recall (0.414 / 0.417 against 0.433) and the higher precision (0.822 / 0.816 against 0.778). By band (mean over sampling seeds, both trip counts) its largest all-surface gap is at 0.5–3 m (all surface −0.034 / −0.028, solid −0.041 / −0.035); it is also under 6a on solid surface at 10 m and up (−0.03 to −0.04) and above it on trees at 10 m and up (+0.02 to +0.03). On AV2 6b's own F in that band is level or higher (step 7 below), so the band pattern does not carry over.
  - **Step 7 on AV2:** step 7 below.

| Measure, on the held-out town | Stop rule (guide) |
|---|---|
| F-score on surfaces that no sweep saw | If no model beats raw merge + simple ground filling, consider stopping the teacher idea |
| One generated sample against the control | If the control wins, consider using it and dropping the generative teacher |
| Generated points in observed free space | If above about 5%, consider a free-space constraint before any real data |

Two known model limits:
- **PatchScene** has no "unknown" state. Add it. The licence question is closed: its [repository](https://github.com/AFARI-Research/PatchScene) now says MIT and includes training code (read 2026-12-20). *2026-12-24:* the README says MIT, but the repository has no LICENSE file and GitHub detects no licence (commit 49de6d8). The person decided to use it for internal research (decision log, 2026-12-25). Its patch is 128 × 128 × 48 voxels of 0.15625 m (z ±3.75 m around the sensor); 6a changes the voxel size, the patch height and the condition input (unknown as a second channel).
- **GCA** should run at 0.2 m, and depends on the old MinkowskiEngine library. Its public code covers ShapeNet scenes only and pins torch 1.7.1 with CUDA 11.0, which is too old for the H200s. The repository link of the outdoor version (hGCA) returns 404 (2026-12-20). It needs a port or a replacement before 6a.
- **SG-NN**, one of the two candidate controls, has a non-commercial licence (CC BY-NC-SA) and Python 2.7 era code.
- **SSC-Priors**, the chosen control ([repository](https://github.com/astra-vision/SSC-Priors), read 2026-12-20): Apache-2.0 code, Python 3.10 with PyTorch 2.1.0 and CUDA 11.8, a triplane autoencoder from SemCity on a 256 × 256 × 32 grid at 0.2 m. It keeps "unknown" (255) apart from observed free space (0). Its released checkpoints come from SemanticKITTI and inherit CC BY-NC-SA, which internal use allows. It must be retrained on CARLA like PatchScene. PatchScene pins PyTorch 2.4.1 with CUDA 12.1, so the two need separate environments.

### Step 7. Test on real logs

| Test | Input | Scored on | What it shows |
|---|---|---|---|
| AV2, then nuPlan | One trip | Surfaces that the other trips add | Completion on real data, checked by the other trips |
| Waymo | First half of a segment | Surfaces that only the second half saw | Transfer to an unseen sensor (weaker test) |

- *Changed 2026-12-20, numbers corrected 2026-12-21.* The first version gave the teacher all trips but one and scored the held-out trip. That leaves a median of 2.2% of the surface to score. One input trip leaves 20.4%. (The first note also said the 2.2% was often within noise; with the noise level corrected, this holds at only 4 of 95 spots.) The simulated inputs in step 6 must therefore include single trips.
- Skip changed places and movable objects.
- Score precision only where the held-out data knows the state. A generated point in unknown space is neither right nor wrong.
- Run design checks on training places. Use the reserved places once, at the end.
- *Started 2026-12-29 (decision log):* 6a's PatchScene on the 10 AV2 places of steps 3 to 5 (training places, not reserved), in parallel with 6b's data. The input builder (`samples7.py`) gives 77 one-trip samples.
- *Design-check read (2026-12-29, decision log; numbers confirmed by the reviewer's own recount, pictures checked by the reviewer and by the person on 29 December, "step 7 sheets OK").* 6a's PatchScene (trained on CARLA only) against the baseline, 3 sampling seeds, F on the surface the input never saw. 0.2 m: F 0.580 → 0.750, dF +0.171 [+0.151, +0.191], higher at 10/10 places; on the 7 untuned places +0.170 [+0.147, +0.192], 7/7. 0.4 m: +0.113 [+0.098, +0.129], 10/10. Precision 0.769 → 0.928, recall 0.478 → 0.645 (the input alone 0.300). Free share 0.86–0.87% (worst sample 3.7%), so the 5% gate passes. The seeds agree within 0.010 F per place. Trees (report only): +0.24 on trees, +0.15 elsewhere at 0.2 m; level at 0.4 m. These are training places, so this is not step 7's pass. *Limit of the read:* PatchScene generates about 3× the baseline's voxels, and 42% of them lie where no trip knows the state (baseline 31%; 54% at 10 m and above), so precision never sees them. How the pass reports this was decided the same day (decision log).
- *Camera checks of what the score cannot see (2026-12-29, the person's "Report + camera checks"; report only, no limit; numbers confirmed by the reviewer's own recount; 10 design places, 0.2 m, pooled):*
  - **Unscored share** of generated voxels: baseline 36%, PatchScene 45%. The unknown part is 31% against 42%; space occupied in only one sweep of each trip is under 1%.
  - **LiDAR check:** most unknown voxels lie more than 1 m behind the LiDAR depth in most of their views (baseline 99%, PatchScene 87%). Voxels in front of the depth, where the LiDAR saw through them, are 0.01–0.02% once the gaps between scan lines are filled with the nearer line. The first version filled them with the farther line and counted 18,688 such voxels instead of 1,028; the reviewer found it.
  - **Sky check (SAM3 "sky" masks; rule 3, report only):**
    - Contradicted share of unknown voxels, off trees: baseline 1.07%, PatchScene 2.47–3.05% (3 seeds). On trees: 0.99% and 1.05–1.13%. At 10 m and higher: PatchScene 6.7–8.0%. Nearly all of it is sky.
    - Counting contradicted voxels as wrong would lower precision from 0.769 to 0.765 (baseline) and from 0.925–0.928 to 0.905–0.911 (PatchScene).
    - The check reaches only about 18% of the unknown voxels; the rest are mostly in view but hidden, so contradicted is a lower bound.
    - A crown-column check puts at most about a fifth of the high off-tree sky voxels near crown (4–7% within 3 m).
    - The person checked the mask sheet (`step7/figures/sky_masks.png`). `step7/figures/sky_hallucinations.png` shows the two worst places: a slab about 10 m up beside a pole at 012 (a few voxels may be power lines: 62 of 4,879 were hit by LiDAR) and blocks over a fence and a roof edge at 015. The person checked this sheet too (29 December).
  - **Below ground:** 36–37% of PatchScene's unknown voxels lie more than 0.3 m under the smooth ground (20% more than 1 m), against 16% (5%) for the baseline; in the < 0.5 m band it is 73–74%. The baseline's one-trip ground fill floats 10–22 m above the scene's ground in a few columns (32,708 voxels, mostly 8 trips); the sky check catches a third of them.
  - **3D views** for the person: `step7/figures/3d/` (interactive HTML and static sheets of the 5 sheet samples, input coloured by height in the `_v2.html` / `_v3.png` versions). The person checked the height-coloured versions (29 December); they and the earlier versions are frozen in `figures7_3d.OKD_3D`.
- *6b read (2026-12-31; numbers confirmed by the reviewer's own recount).* Each 6b seed's chosen checkpoint on the same 77 samples, sampling seed 0, against the baseline and 6a's PatchScene at sampling seed 0 (`step7/scores_6b/summary.txt`; 6a's step 7 record byte-identical after each arm). Training places, so a design read, not step 7's pass.

  | 0.2 m, place as the unit | All 10 places | The 7 untuned places |
  |---|---|---|
  | 6b seed 0 − baseline | +0.164 [+0.145, +0.183], 10/10 | +0.165 [+0.143, +0.187], 7/7 |
  | 6b seed 1 − baseline | +0.164 [+0.147, +0.182], 10/10 | +0.163 [+0.141, +0.184], 7/7 |
  | 6b seed 0 − 6a | −0.008 [−0.012, −0.004], better at 2/10 | −0.008 [−0.013, −0.003], 2/7 |
  | 6b seed 1 − 6a | −0.008 [−0.013, −0.003], 1/10 | −0.009 [−0.014, −0.005], 0/7 |
  | 6b seed 0 − 6b seed 1 (training-seed spread) | −0.001 [−0.005, +0.004] | +0.002 [−0.002, +0.005] |

  - Mean F: baseline 0.579, 6a 0.752, 6b 0.743 / 0.744. At 0.4 m, 6b − 6a is −0.006 [−0.010, −0.003] and −0.005 [−0.010, +0.000].
  - The largest part of the gap is at 10 m and up: mean over places, 6b − 6a −0.037 / −0.038 in that band, 6b better at 1 of 10 places for each seed, recall 0.700 → 0.669 / 0.668; swapping 6b's counts there for 6a's removes 42% / 50% of the per-place gap. At 0.5–3 m 6b's own F is level or slightly higher (+0.010 / +0.003), but its lower precision there (pooled 0.834 → 0.759 / 0.746) still costs 14% / 27% of the gap; on trees at 0.5–3 m +0.031 / +0.016 (higher at 8 of 10 places for seed 1).
  - Pooled: precision 0.920 / 0.915 against 0.928, recall 0.634 / 0.637 against 0.645, free share 0.55% / 0.56% against 0.87% (largest place 0.81% against 2.06%).
  - Camera checks (report only): the sky-contradicted share of generated voxels is 0.94% for seed 0 and 1.62% for seed 1, against 1.05% for 6a (of the unknown voxels 2.2%, 3.6% and 2.5%); on solid surface at 10 m and up 4.8%, 8.0% and 4.7%. The reviewer found the sky inputs and every shared verdict identical across the arms, so seed 1's excess is real: it generates more tall structure where the cameras see open sky, at 7 of 10 places. Seed 0 is level with 6a, so it is not consistent across 6b's two training seeds. Precision with contradicted voxels counted wrong: 0.905 / 0.887 against 0.911.
  - **Figures** (`step7/figures_6b/`, `figures7_6b.py`, the person's request): the 5 sheet samples, each as an interactive HTML of 6 linked scenes (input, target, baseline, 6a, 6b seed 777, 6b seed 1777) with the 7 ring camera images under them, a camera sheet per sample, and the static sheets `worst_3d_6b.png` and `random_3d_6b.png`. Reviewed (labels, each column's own prediction file, `step7/figures` unchanged); not yet checked by the person.

*Pass:* the teacher beats raw merge + ground filling beyond the CI, with at most 5% of generated points in observed free space.

**What this test cannot show.** Real logs have no truth for surfaces that no trip saw, such as the back of a building. Only the CARLA test covers those. Any claim about fully hidden surfaces must say so.

## 5. Order of work

| When | Real data | Synthetic data |
|---|---|---|
| Before the GFM gate (23 December) | Steps 1 and 2 on AV2, no GPU training | CARLA sensor simulation and export |
| After the gate, when GPUs are free | Steps 3 to 5 on the 10 AV2 places | Step 6a, the go/no-go |
| Only if we continue after 6a | Step 7 on AV2, then nuPlan (steps 1 to 5 and 7), then Waymo | Step 6b |

nuPlan and Waymo wait on purpose. Building three data pipelines first would delay the go/no-go.

## 6. Main risks

| Risk | Plan |
|---|---|
| Synthetic and real inputs differ | Same merge steps and same export. Measured pose errors and dropouts go into the simulation. Simulated trips have no traffic and differ less than real ones (step 6) |
| The teacher memorises 8 towns | Hold out whole towns. Look at several samples of the same place |
| Objects without boxes leave trails | Free-space check. More important on nuPlan, where boxes are auto-labelled |
| The teacher invents walls on the road | Free-space measure and the 5% rule |
| GPU budget is already over | 6a is small. 6b: 3 seeds one after another on 4 GPUs, about 3 days (decided 2026-12-29) |
| Licences | Settled 2026-12-20: internal research only, never commercial. TerraSeg weights are non-commercial, PatchScene is MIT. Anything that leaves the team needs a new check |

## 7. After Phase 1 (outline only)

- **Phase 2:** train the image-only student on CARLA, where the full truth is known. Geometry tokens are the condition, and the head turns noise into complete points.
- **Phase 3:** train the student on real logs. Compare teacher targets with a mask-only baseline, which uses merged LiDAR and no loss in unknown space. Keep the teacher only if it wins.
- **Later:** vehicles through A6, then Gaussians.
- *2026-12-27:* a proposal for training the student on real logs, where no trip's truth covers never-seen space (what one real spot can supervise, keeping unknown from reading as empty, arms R0 to R3, real-log scoring, prerequisites), is in section 6 of the shared doc "Feed-forward generative Gaussian splatting: roadmap" (https://claude.ai/artifact/Pn3NYzVcNHpvchwwkPv5zR). Nothing in it is decided or built.

For Phases 2 and 3, remember that the current Instant NuRec geo checkpoints were already fine-tuned on AV2, nuScenes and Waymo. Waymo is an unseen sensor for the teacher, but not for the student.

## 8. Open questions

- Is multi-trip merging still worth it on nuPlan, if trips 4 and later add under 3% each (though above the 0.5% noise level)? (Decide after 6a.)
- 293 of the 331 logs in use pass within 120 m of one of the 150 official AV2 test logs. (103 of those test logs are geo-train, 44 geo-val or geo-test, 3 in no geo split; the 103 alone account for 280.) Will the official test split ever be scored? If so, these places leak into it.
- If 6a looks promising: port GCA or replace it? (Decided 2026-12-29: neither; GCA is left out of 6b.)
- Step 4: are the layers along the track on some fast vehicles acceptable for step 5, or do they need a fix first? Should the cab-and-trailer case get the people's rule for points inside another box?
- Step 4: clustering does not separate an object from what else lies in its box (section 4, clustering check). Options: (a) leave it, and rely on the static flag and the source tags of step 5; (b) cheap rules only: drop people's clusters that lie only in the margin, and give vehicles the people's rule for points inside another box (the trailer case); (c) camera instance masks, which need a GPU. Decided 2026-12-22: (c), with SAM3, together with LitePT; both are measured on the same frames first.
- Step 4: how to combine SAM3 and LitePT, once both are measured. Rule 3 forbids human semantic labels for training or tuning thresholds; LitePT's output is not a human label, but its weights learned from Waymo's. Does rule 3 allow tuning a threshold against it? Part of it: how to pick the object's SAM3 instance. Today it is the instance holding most of the object's unhidden points; the wrong-vehicle check suggests matching boxes to masks one to one, and treating "box centre in no mask" as a flag. Decided 2026-12-22 (decision log): SAM3 filters where it found the object, keeping edge misses within 10 px; vehicles whose centre is in no mask keep their box points, as do frames without a mask. LitePT filters nothing. The person checked the combined filter's pictures the same day: people are filtered, vehicles keep their box points.
- Step 4: the people filter exists on the 1 Hz sweeps only, about a tenth of the people points. SAM3 on every sweep for people: those frames use 2,743 ring images at 1 Hz, so about 27,000 for every sweep; at the measured 0.28 s per image (12 prompts, 7.6 GiB peak), about 2 hours of one GPU. Decided 2026-12-22: with step 5. Done 2026-12-23 (step 5 result): 3.6 hours at 0.53 s per image on a GPU shared with training.
- Step 5: free space at 0.1 m uses the 0.2 m thresholds (3 sweeps, 80%), so it is sparser (merged free 18.1% vs 25.2% on the untuned AV2 places). Keep them, or retune at 0.1 m on the 3 tuned places? Decided 2026-12-23 (decision log): keep them.
- Step 3 / 5: changed from grazing rays (step 5 result). Two possible fixes: ignore see-through samples that meet the merged static surface at under about 10°, or require see-through from 2 or more other trips. Either changes step 3's labels and every count built on them. Fix before step 6, or measure first how much of AV2's changed share it explains? 2026-12-23: the person asked first for the changed voxels projected into every trip's camera images. Done (step 5 result, camera checks): grazing on walls is at most about 6% of AV2's changed voxels; half the sampled clusters are real changes, a quarter are glass, wires or porous crowns. Decided 2026-12-23 (decision log): no fix; changed means the trips disagree, and step 7 leaves changed voxels out of the score. 2026-12-24: the person asked whether a majority vote of the trips would do better. Measured (step 5 result, majority-vote check): it cannot tell glass, wires and porous crowns from real changes. Kept as it is (decision log).
- Step 5: CARLA's vehicle mesh match also catches CarlaCola vending machines: 12.2% of Town02's vehicle hits and 0.6% of Town10HD's. They are dropped from the trips and the truth like parked cars, and exported as box 1. A fix needs a full re-simulation (about 2.9 hours) and changes every CARLA number. Proposed: fix it in step 6's re-simulation, and treat them as removed objects until then. Decided 2026-12-23 (decision log), as proposed.
- Step 5: `ground` over raised areas the road cannot see (step 5 result). Leave it as documented, or export a per-column flag for columns whose ground was filled in or raised by the smoothing? 2026-12-23: the person asked first for the ground estimate projected into the camera images. Done (step 5 result, camera checks): on observed AV2 columns it lies on the road; the failure is in gap-filled columns (the terrace). Decided 2026-12-23 (decision log): export a per-column flag (observed, gap-filled, more than 0.3 m off its input) without rerunning step 3, and leave flagged columns out of any height-over-ground score.
- Step 3: two defects found by the camera checks (step 5 result). Ray slots: a return fired before its sweep's timestamp is carved from the last slot's origin and exported as slot 255, which breaks any reader of `slot_ns` or `origin`. Box timing: boxes are tested at the sweep time, without step 4's −60 ms (0.45% of changed voxels). Both need step 3, step 4 and the AV2 export rerun. Decided 2026-12-23 (decision log): fix both in the code and rerun step 3, step 4 and the AV2 export once the RoGS training on this machine has finished. Done 2026-12-23 (step 5 result, step 3 fix and rerun).
- Two other places still test boxes at the sweep time: step 4's people flags for points inside another box and for the ring (`dynamic_people.py:266/272`), and `av2.sweeps` (`av2.py:173`), which steps 1 and 2 use. Move them to firing time + δ as well (each needs a rerun of what depends on it), or leave them? Raised 2026-12-23. Decided 2026-12-24 (decision log): leave them as they are.
- Step 3: the ground estimate lies a level (0.2 m) under the road in 16–21% of seen columns, which weakens the ground guard there (step 5 result, smooth ground). Leave step 3 as it is (the export's `ground_smooth` serves heights over the ground), rerun step 3's labelling, step 4 and the AV2 export with the guard fixed only in those patches (0.02% of labels, changed voxels −1.2% on AV2), or with the smooth ground everywhere (0.04%, −2.6%; flagged columns would need a rule of their own)? No re-carving either way. Raised 2026-12-24. Decided 2026-12-24 (decision log): leave step 3 as it is.
- Should vehicle completion become a second teacher in Phase 2?
- Should the student output points only, or Gaussians?

## 9. What was not checked

- The plan was written without opening any transform, log or model. Steps 1 and 2, the CPU part of step 3 and the CARLA simulation were run on 2026-12-20. After the first review (evening of 2026-12-20), step 1's coverage table, step 3 and the CARLA simulation were rerun, and the step 3 summary and the town comparison (`towns.parquet`) on 2026-12-21. Step 2 was not rerun. No model has been run. The step 3 fix (2026-12-23) reran steps 3 to 5 on AV2; steps 1 and 2 still test boxes at the sweep time and were not rerun.
- The CARLA simulation covers 37 spots in four towns, with one seed. It has no traffic, and the ego stands still within a sweep.
- The step 3 thresholds were tuned on 3 of the 10 places, and checked by eye on 2026-12-21.
- Step 4 was run on 2026-12-21. Its δ and refinement were tuned on the same 3 places, but some step 4 choices were made by looking at untuned places (section 4, step 4). Its pictures were checked by the agents and the reviewer, not yet by a person.
- The segmentation check's frames were judged by agents and the reviewer, 40 per module, one seed. The person looked at the vehicle sheet on 2026-12-22 and found 4 frames the agents had misjudged (ed978b, a wrong-vehicle mask); the sheets are not yet approved by a person. The wrong-vehicle sheet's 36 frames were judged by an agent; the person approved that sheet on 2026-12-22. The combined filter's sheets (16 vehicle and 20 people frames) were judged by agents, spot-checked by the reviewer and checked by the person on 2026-12-22.
- The clustering check's frames were judged by agents and the reviewer on downscaled camera crops, 30 split frames per module, one seed. Not by a person.
- Step 5 was run on 2026-12-22 and 23, and reviewed. Its pictures were checked by the agents and the reviewer, not yet by a person.
  - False free space against the CARLA truth was measured on 3 spots, one per training town. The cause of the changed points was traced on one spot, 40 sampled voxels per trip.
  - The every-sweep people sheet (16 frames) and 9 parked-bicycle frames were judged by an agent and the reviewer, one seed.
  - The camera checks' 50 changed clusters were judged by an agent; the reviewer spot-checked about 20 and changed 7 calls during review. The ground pictures (`figures/ground/`, `figures/ground_smooth/`) were read by an agent and the reviewer, and checked by the person 2026-12-24: OK. The person checked all 50 changed clusters on 2026-12-24 and kept every call (one reason corrected).
- In CARLA, 22% of the voxels a sweep saw count as not reachable. They are probably back faces of walls that the neighbour rule counts as seen. Not checked.
- The LitePT paper was read only in part. MTGS was checked in its code, not in the paper.
- TerraSeg and Waymo facts come from automatic summaries or search extracts of their pages, plus the TerraSeg repository.
- 6b (2026-12-31): 2 of rule 5's 3 training seeds; 6a has 1, so the 6b − 6a gap has no spread on 6a's side. 6b changes the data and halves the global batch at once, so the gap cannot be put on either. The step 7 read uses one sampling seed per arm. 6b's figures were checked by an agent and the reviewer, not yet by a person.

## Decision log

- **2026-12-18:** Phase 1 written. AV2 uses the existing transforms. nuPlan and Waymo added. LitePT dropped.
- **2026-12-19:** "Done when" thresholds and stop rules are guides, not strict gates. Every step ends with visualized results and a check by a person.
- **2026-12-20:** Scope of the first round: steps 1 and 2 on AV2 plus a one-town CARLA pilot, CPU only. Code goes in a new package, `world-x/scene-completion`. Results are in sections 4 and 8. The decisions they call for are still open.
- **2026-12-20 (later):** The pictures of steps 1 and 2 and of the CARLA pilot were checked by a person and are OK. Decisions:
  - The project is internal research only and will never be commercial, so non-commercial weights such as TerraSeg may be used.
  - Step 7 gives the teacher one trip and scores what the other trips add.
  - 6a trains PatchScene, with SSC-Priors as the control. GCA waits for the 6a result. If PatchScene fails, 6a alone cannot say whether the model or the idea is at fault.
  - The 25 misaligned trip-at-spot entries are left out.
  - The simulated LiDAR gets dropouts, then three more CARLA towns are simulated.
  - The CPU part of step 3 starts before the 23 December gate. TerraSeg labels wait for a free GPU.
- **2026-12-21:** A review of the code and numbers (20 and 21 December) found errors, now fixed and rerun. No new decisions; the questions it raised are in section 8.
  - The CARLA poses are 10 Hz, not 20 Hz, so the pilot drove the ego at twice its speed. The "reachable" rule grew with the number of tries. Every CARLA number is new.
  - The step 1 noise level was in another unit: 0.5%, not 1.5%. Surface that only one trip saw is at or below noise at 4 of 95 spots, not 39, and one input trip leaves 20.4%, not about 23%. One of the two reasons for the step 7 change (the 2.2% often within noise) was therefore wrong. The other (20.4% against 2.2% to score) holds.
  - Also fixed: denser CARLA truth, trip errors in road axes, ray-origin slots in step 3, and the code snapshot written at the start of each run.
  - A second pass added what the step 3 numbers left out: object points under the ground guard, static surface lost to box margins, and removal by the number of trips that confirm a surface.
- **2026-12-21 (later):** The step 3 pictures were checked by a person and are OK. Decisions, all as proposed:
  - Boxes of geo-train logs are allowed, including the 52 logs from AV2's official val split (rule 2).
  - Town10HD is the held-out CARLA town.
  - The step 7 change stays: one input trip, scored on what the other trips add.
  - 6a reports its scores per height band.
  - Still open: whether the official AV2 test split will ever be scored (section 8).
  - Step 4 starts, with vehicles and pedestrians or riders built in parallel.
- **2026-12-21 (evening):** Step 4 built and reviewed (section 4). Choices made during the work, for the person's check:
  - One time offset for the whole package: a point goes into the box pose at its firing time minus 60 ms.
  - Static surface near an object is removed in the box margin, but only flagged inside the box, and never within 0.4 m of the ground under the box.
  - The per-sweep shift along the track was dropped, because it failed a held-out check.
  - The vehicles' done criterion became the up/down check, because the thickness ratio cannot fail.
  - Still open: whether the official AV2 test split will ever be scored (section 8).
- **2026-12-22:** After the clustering check (section 4), decided by the person:
  - Other objects in an object's points: option (c), camera instance masks from SAM3, together with LitePT. Both are measured on the same frames first; how to combine them is decided after.
  - LitePT returns, as a measurement. It reuses the existing LitePT-S (Waymo) predictions in PseudoMapTrainer's `data/litept_av2`; the checkpoint they name is no longer on this machine.
  - The vehicles' 2.6 GB candidate cache (`step4/vehicles/raw/`) was deleted. It is rebuilt in minutes.
- **2026-12-22:** After the wrong-vehicle check (section 4), decided by the person: the wrong-vehicle sheet is fine, and SAM3 and LitePT are combined per frame (`semantics.frame_mode`, `semantics.keep`):
  - Vehicles whose box centre lies in no SAM3 mask: LitePT alone filters (keep only points it calls a vehicle).
  - Every other frame where SAM3 found the object, people and vehicles: SAM3 filters. Points in another instance's mask are dropped, and points in no mask farther than 10 px from the object's mask. Points hidden behind a nearer return, or outside the chosen camera's image, are kept.
  - People get no LitePT fallback. Frames where SAM3 found no mask for the object keep all their box points.
  - No one-to-one matching of boxes to masks.
  - Changed the same day, after the vehicles' combine run: the LitePT fallback emptied 139 of its 509 frames, 118 of them cars at 20–60 m whose SAM3 mask already covered 95% of the visible points, and LitePT calls them building. On the 14 judged frames of that kind it was right in 4 and wrong in 8. Those frames now keep their box points, the same as frames with no mask. LitePT filters nothing and stays a measurement.
- **2026-12-22:** After the combined filter's sheets (section 4), decided by the person and checked against the tables: the combined filter is used for people; vehicles keep their box points (box, margin, ground cut, static rule), with no SAM3 filtering. The vehicles' `combine` output stays as a measurement. People keep the filter as built: no keeping of points in another instance's mask near the person's edge, no box-centre check.
- **2026-12-22 (later):** The person started step 5. SAM3 runs on every people sweep as part of it, so that the people filter covers all sweeps. Step 4's other open questions (layers along the track on fast vehicles, the cab-and-trailer case) stay open; step 5 exports step 4 as it is.
- **2026-12-23:** After step 5's report, decided by the person:
  - The 0.1 m free space keeps step 3's thresholds (3 sweeps, 80%), as proposed.
  - CarlaCola vending machines: fixed in step 6's re-simulation, as proposed. Until then they are removed objects (box 1).
  - Before deciding the changed fix and the ground flag, the person asked for more pictures: the changed voxels projected into every trip's camera images, and the ground estimate projected into the camera images. The step 5 pictures get the matching camera images; CARLA has no camera, so a mesh render stands in.
- **2026-12-23 (later):** After the camera checks, decided by the person: fix both step 3 defects in the code (ray slot −1, box test at the sweep time instead of firing time + δ), then rerun step 3, step 4 and the AV2 export. The reruns wait until the PseudoMapTrainer EffectErase RoGS training running on the same machine has finished. CARLA is not rerun: neither defect touches it.
  - Changed (section 8): no fix to the rule. Changed means the trips disagree there (a real change, or glass, wires and porous crowns); step 7 leaves changed voxels out of its score, neither credit nor penalty.
  - Ground (section 8): the export gets a per-column flag (seen, filled in, more than 0.3 m off its input), written with the AV2 export rerun and added to the CARLA scenes by an export-only pass. Scores by height over the ground skip flagged columns.
- **2026-12-24:** After the majority-vote check (step 5 result), decided by the person: changed keeps step 3's rule as it is (the point's own trip does not vote, a tie counts as changed). No majority vote, by trip or by sweep, and no vote for the own trip. Step 7 still leaves changed voxels out of its score.
  - The person checked all 50 changed-voxel picks (the 17 new since the step 3 rerun, then the other 33) and kept every call; one reason corrected (`train_025_001` cluster 8218, step 5 result).
  - The two other box tests at the sweep time (step 4's people flags for points inside another box and for the ring, `dynamic_people.py:266/272`; `av2.sweeps`, `av2.py:173`, used by steps 1 and 2) stay as they are. Nothing is rerun.
  - After the ground pictures: add a smooth ground to the export, and measure first what the ground guard changes before deciding about step 3 (done the same day, step 5 result).
  - The person checked the ground pictures (`figures/ground/`, `figures/ground_smooth/`): OK.
  - After the guard check: step 3 stays as it is, with the estimate as the guard's reference and the free rule's; nothing is rerun. The estimate's lowered patches (16–21% of seen columns) stay in step 3's labels, which the guard check puts at 0.02% of AV2's labels and −1.2% of its changed voxels. The export's `ground_smooth` serves heights over the ground.
- **2026-12-25:** The person started step 6 ("go step 6") and decided 6a's set-up (step 6):
  - GPUs: the person frees GPUs for 6a; if 6a needs GPU room, the running NuRec training (pq-multiview outside20s) may be stopped. The CPU part runs first, under the shared-memory gate.
  - Height: a tall grid, 128 voxels at 0.2 m from 2 m under the road to 23.6 m over it, for both teachers (their published grids are 6.4 and 7.5 m tall; about 70% of the never-seen CARLA surface lies 3 m or more over the road).
  - Validation: Town01, downloaded for this, only for checkpoint and threshold choice. Town10HD stays the one-time test.
  - PatchScene: used for internal research, although its repository has no LICENSE file (the README says MIT).
  - The NuRec run stopped for 6a's GPUs (the person chose "Stop NuRec run now"). Run `pmt-openscene-full-sweeps-pqmv-front3-lora-r128-outside20s-reproj-field-12ep`, config `configs/training/pmt_openscene_full_sweeps_pqmv_front3_lora_r128_outside20s_reproj_field_12ep.yaml`, 4 GPUs. Stopped at 13:09 with the run's own SIGUSR1 preemption: all 4 ranks logged "Training preempted cleanly". `last.ckpt` holds epoch 4, global step 1105, and the step-1100 checkpoint is kept. To resume: a copy of the config with `resume_from_checkpoint` set to that `last.ckpt`, on 4 GPUs (`scripts/train.sh` header). Later the same day the person resumed it to use the GPUs until PatchScene is ready, and authorised stopping it again, without asking, when PatchScene can launch. The resumed run (config `..._12ep_resume.yaml`) was stopped the same way at 16:26 once the person had OK'd the last sheet: all 4 ranks logged "Training preempted cleanly", and `last.ckpt` holds epoch 4, global step 1232 (the step-1200 checkpoint is kept). It resumes from that `last.ckpt` like before.
  - Covered-place rule for training samples (replaces the first rule, which counted columns whose lowest truth is unreachable: CARLA's road and terrain meshes have an unreachable underside 0.4–0.8 m down, so it would have dropped 105 of 210 samples and kept the tunnel). Among disc columns with truth and a ground estimate (`ground_k`), the share whose lowest reachable truth lies more than 3 m over the ground, or that have no reachable truth; a training sample is dropped when it is over 0.5. Tunnel spot Town03 spot_248_102: 0.877–0.887 (dropped); every other training spot ≤ 0.263; Town01 ≤ 0.190 (2 m and 4 m give about the same). It applies to training only. On the 498 windows: medians 0.16 (Town02), 0.09 (Town03), 0.02 (Town05); every window over 0.3 (19) is in Town03, along the same tunnel corridor as spot_248_102 (x 181–249, y 32–208), and the 16 over 0.5 are dropped. Building windows stay under 0.3 (maxima 0.281 Town02, 0.193 Town05). Training index: 685 samples (203 spot samples + 482 windows).
  - Training set-up after the GPU smokes (2026-12-25; smoke only, no eval). SSC-Priors: 1 GPU, batch 1, 50 epochs, crops per sample per epoch set from the final training count to fit about 22.5 h (0.75 s per iteration in the smoke). PatchScene: batch 14 per GPU (0.9–1.0 s per step in a 30-step check on 2 GPUs, 117 GiB GPU memory per rank); no learning-rate schedule, so the 24 h limit, not upstream's epoch count, ends it. The person chose all 4 GPUs for PatchScene (global batch 56; upstream's was 112), so SSC-Priors trains afterwards on one GPU instead of alongside it. Checkpoints are chosen on the 16 Town01 val samples, by a rule fixed before training: the highest pooled F at 0.2 m on never-seen reachable surface (all heights) among candidates whose generated share in observed free space is at most 5% (PatchScene: a checkpoint every about 2 h plus the last, sampled at seed 0 with 50 steps; SSC-Priors: a checkpoint every 5 epochs plus the last, times threshold 0.1–0.9). GPU jobs run without the 40 GB address-space limit, which stops CUDA from starting; a watcher stops a job above its host-memory cap or when shared memory passes 470 GiB.
  - The person checked the CarlaCola before/after (`before_carlacola/compare/carlacola_Town02_spot_180_-241.png`) and the Town01 sample sheets (`step6/figures/samples/town01_{one,three}_trip*.png`): OK. Shown with them and accepted: the ground estimate climbs to about 13 m on a structure in Town01 spot_192_-199 and stays flat at about 19 m over never-seen falling terrain in spot_396_-34; that affects the baseline and the covered share, not the teachers' input. The person also checked the windows sheets (`step6/figures/samples/windows.png`, `windows_tunnel.png`): OK, and kept the two Town03 tunnel-end windows under the cut (win_02_004 at 0.479 and win_07_003 at 0.344, whose target adds the never-seen deck over the tunnel), so the training index stays at 685.
  - Height bands are measured over each column's smooth ground (`ground_smooth`; for a spot from its step 5 export, the same for all of its inputs; for a window from its own step 3), with the centre's road height where a column has none. The first scorer measured them over the centre's road height, which put ground-level truth of sloped spots into the 0.5–3 m and 3–10 m bands.
  - The samples' road_z (the disc centre's z) is the centre pose's ego origin, about 0.32 m above the road surface (lidar_sim's ego convention), not the road itself. So the tall grid spans about 1.7 m under the road to 23.9 m over it, not 2.0 to 23.6 m, and the pictures' "over the road" axes are about 0.3 m off. The samples are unchanged; height bands are measured over the smooth ground (no column fell back to road_z), and the baseline and the covered rule use ground_k, so no number moves.
  - PatchScene training started (2026-12-25, 16:36, run `step6/runs/patchscene/main`, 4 GPUs, batch 14 per GPU). The 4-GPU check run before it (part 1: 60 fresh steps with 2 val checkpoints; part 2: resumed to step 80) passed every criterion but one: losses finite; data-loader wait 0.4–0.6% of a steady step, 2% projected over a run; correlation of the step-to-step loss changes between GPUs at most 0.44; the resume continued at step 61 with its timer; projected 1.157 s per step on the slowest GPU, so about 75,000 steps in 24 h (about 150 epochs of 502 steps), with a val checkpoint about every 1.9 h. It failed host memory: the watcher stopped part 2 at 22.9 GiB against its 22 GiB cap, 4 s after part 2's last checkpoint was written, during the resumed run's shutdown; part 1, a fresh start like the training, peaked at 17.5 GiB. The training was launched with the check run's settings and the job cap at 28 GiB (the GPU-job budget; nothing runs beside it), without another check run. Smoke and check only so far, no eval.
  - PatchScene training ended normally (2026-12-26, 16:36:59, the 24 h limit; "training stopped" in `main.log`): step 74,348, epoch 148, about 1.15 s per step throughout, no error or NaN, host memory peak 18.3 GiB (cap 28), CUDA peak 116.7 GiB allocated per GPU. 12 val checkpoints (epochs 11 to 143) and `last.ckpt` are kept. The Town01 val loss (masked MSE at noise and times fixed per sample, the 16 samples of val16) of the EMA weights was lowest at epoch 35 (0.0114) and rose to 0.0206–0.0212 by epochs 131–143, while the training loss kept falling slowly (median 0.0154 at epochs 24–35, 0.0123 at 108–119); the live weights' val loss moved between 0.011 and 0.025. This reads as overfitting to the 685 training samples, but val loss is not the selection score: the checkpoint choice samples every kept checkpoint on val16 (F at 0.2 m on never-seen surface, free share at most 5%). Single seed, no eval yet.
  - PatchScene's checkpoint choice started (2026-12-26, 20:14, `step6/runs/patchscene/main/selection`, GPUs 1–3, 13 candidates, seed 0, 50 steps, EMA weights; about 54 s per sample). SSC-Priors: the speed check on the final `train.txt` gave 0.699 s per iteration (200 iterations, median after 40; host memory peak 4.7 GiB), so the rule gives 3 crops per sample per epoch: 50 epochs × 685 × 3 = 102,750 iterations, about 20 h. Its training started at 20:17 on GPU 0 (`step6/runs/ssc_priors/main`).
  - PatchScene's checkpoint choice ended (2026-12-26, 22:42, `selection/selection.json`): every candidate passed the free-share gate (0.5–1.3%). F at 0.2 m on never-seen surface, pooled over val16, seed 0: epoch 11 0.372, 23 0.474, 35 0.503, 47 0.518, then 0.524–0.533 from epoch 59 to 143, and `last` (step 74,348) 0.538, which was chosen (recall 0.468, precision 0.633, free share 1.2%). The baseline on the same 16 samples and scorer: F 0.216 (recall 0.157, precision 0.345). So F kept rising while the EMA val loss rose: the val loss did not track sample quality. The number is on the samples it was chosen on (13 candidates within 0.015 of each other from epoch 59 on, so the choice adds little bias); single seed, val only.
  - SSC-Priors shares GPU 0 with the person's NuRec training (started 2026-12-26, 20:20, on all 4 GPUs), which slowed it from the probe's 0.70 to about 1.18 s per iteration. At that speed the 24 h limit stops it near iteration 73,000 of 102,750 (epoch ~36 of 50), with the cosine learning rate still at about 19% of its peak. The person decided (2026-12-27) to resume it once after that stop with the limit at 36 h summed over both parts, so it finishes the same 50 epochs and learning-rate schedule (correction, 28 December: it ran 104,474 iterations, not 102,750, because a resume from a mid-epoch checkpoint redoes that epoch from its start, as `ssc_priors.py` documents; epoch 36 had done 1,724 of its 2,055 iterations at the stop, so 1.7% more iterations; the cosine schedule steps once per epoch and is unchanged; the crops of epochs 36–50 differ from an uninterrupted run, because a resume replays the random streams from the start). A waiter resumes it when the first part stops on the time limit (not after a crash or a finished run). The first part stopped on the time limit at 20:15 on 27 December (epoch 36, iteration 73,649), and the waiter resumed it at 20:18 (`main.resume1.log`). The NuRec training no longer runs on GPU 0, so it is back at about 0.70 s per iteration. At 00:35 on 28 December it was at iteration 90,300, 28.3 h into the 36 h limit. Val IoU of occupied space stays at 0.35–0.36 and the val loss at 0.72–0.73 from epoch 36 to epoch 43, the same as before the stop. The fp16 loss scale moves between 128 and 1024, and no loss is NaN. A second waiter starts two steps on GPU 0 when the run finishes every epoch: SSC-Priors' checkpoint and threshold choice on val16 (`select.sh`), and PatchScene's chosen checkpoint on all 28 val samples (`predict.sh`, seed 0).
  - SSC-Priors' training ended normally (2026-12-28, 03:27:38, "training done", 31.1 h of the 36 h limit, 104,474 iterations; host memory peak 7.3 GiB). Val IoU of occupied space stayed at 0.34–0.36 from epoch 30 to 50. The waiter then started both val steps on GPU 0 (03:29 and 03:30).
  - SSC-Priors' checkpoint and threshold choice ended (04:44, `runs/ssc_priors/main/selection/selection.json`): 10 checkpoints (every 5 epochs) × 9 thresholds, scored on val16 with the same scorer (score6.py md5 da290a68). Chosen: epoch 40, threshold 0.4, F 0.579 at 0.2 m (recall 0.528, precision 0.641), free share 4.9%, just under the 5% gate. Every checkpoint has its best F at threshold 0.2 (epoch 30 at 0.3), 0.552–0.588, with a free share of 5.3–7.9%, over the gate. The only candidate at a free share of 3% or less (epoch 35, threshold 0.9, 2.99%, the lowest of all 90) has F 0.476, and no candidate comes near PatchScene's 1.2%. So SSC-Priors beats PatchScene's 0.538 on val16 only at free shares of about 4.0% or more (epoch 35 at threshold 0.7: F 0.539 at 4.05%). 90 candidates against PatchScene's 13, so its val number carries more selection bias.
  - Both chosen teachers on all 28 Town01 val samples (7 spots, each with its 3 single trips and the 3-trip merge; PatchScene `last`, seed 0, 50 steps, 04:01; SSC-Priors epoch 40 at threshold 0.4, 13:57, on GPU 0 beside the Phase 2 udf_vs04 training), scored at 13:59 (`step6/scores/{patchscene_s0,ssc_priors_t0.40}_val.*`). Pooled F on never-seen reachable surface at 0.2 m:

    | | all bands | < 0.5 m | 0.5–3 m | 3–10 m | ≥ 10 m | recall | precision | free share |
    |---|---|---|---|---|---|---|---|---|
    | baseline | 0.223 | 0.284 | 0.141 | 0.100 | 0.105 | 0.167 | 0.339 | 0 |
    | PatchScene | 0.570 | 0.541 | 0.578 | 0.615 | 0.621 | 0.504 | 0.655 | 1.2% |
    | SSC-Priors | 0.605 | 0.578 | 0.614 | 0.651 | 0.579 | 0.560 | 0.659 | 5.2% |

    Both teachers beat the baseline in every band and in all 14 spot-size groups (7 spots × one trip or three). SSC-Priors' lead comes from trees (F 0.639 against 0.587); on solid surface the two are level (0.573 against 0.569), and on solid surface PatchScene leads at 3–10 m (0.636 against 0.601) and at 10 m and up (0.615 against 0.511); with all surfaces, SSC-Priors leads at 3–10 m (0.651 against 0.615) and PatchScene at 10 m and up (0.621 against 0.579). SSC-Priors has the higher F in 10 of the 14 groups. Its free share is 5.2% on the 28 samples and 6.1% on the 3-trip merges, over the 5% gate it passed on val16; PatchScene's is 1.2% (1.6% on 3-trip merges). At 0.4 m the order is the same (0.333 / 0.656 / 0.707). Spot spread at 0.2 m (one trip): PatchScene 0.403–0.710, SSC-Priors 0.479–0.739, baseline 0.179–0.250; spot_396_-34 (never-seen falling terrain, ground estimate flat at about 19 m) is lowest for both. Town01 is the town the checkpoints and the threshold were chosen on; single seed; numbers only, no pictures yet. The Town10HD test waits for the person's go (given on 28 December; next entry).
  - The one-time Town10HD test (the person's go, 2026-12-28; never shown, never tuned on). Same 28-sample layout as val (7 spots, each with its 3 single trips and the 3-trip merge). The val choices are unchanged: PatchScene `last` at 50 steps with seeds 0, 1 and 2; SSC-Priors epoch 40 at threshold 0.4; the same baseline. Predicted on GPU 0 (SSC-Priors done 14:41, PatchScene 16:56) and scored once at 17:02 (`step6/scores/*_test.*`, score6.py md5 da290a68, `score_test.provenance.json`). Pooled F on never-seen reachable surface at 0.2 m, PatchScene at seed 0:

    | | all bands | < 0.5 m | 0.5–3 m | 3–10 m | ≥ 10 m | recall | precision | free share |
    |---|---|---|---|---|---|---|---|---|
    | baseline | 0.337 | 0.415 | 0.153 | 0.208 | 0.322 | 0.241 | 0.557 | 0 |
    | PatchScene | 0.556 | 0.507 | 0.458 | 0.541 | 0.605 | 0.431 | 0.781 | 1.4% |
    | SSC-Priors | 0.653 | 0.676 | 0.517 | 0.639 | 0.648 | 0.582 | 0.742 | 10.0% |

    - **Against the baseline.** Both teachers beat it in every band (all surfaces, and solid surface) and in all 14 spot-size groups. The one exception is trees under 0.5 m, where PatchScene is below it (0.899 against 0.927), on a small set of 80 k never-seen voxels. On trees at 10 m and up the baseline generates nothing, so that cell is not a comparison.
    - **SSC-Priors against PatchScene.**
      - SSC-Priors has the higher F in every band, in all 14 groups (val: 10 of 14), on solid surface (0.619 against 0.512) and on trees (0.760 against 0.707).
      - On solid surface at 10 m and up it leads 0.609 against 0.571; on val, PatchScene led there. On trees, PatchScene leads at 0.5–3 m (0.713 against 0.682).
      - Recall is 0.582 against 0.431; precision 0.742 against 0.781 (solid surface: 0.713 against 0.721).
    - **Free share.**
      - SSC-Priors: 10.0%, twice its val 5.2%. It is 8.9% on single trips and 13.4% on 3-trip merges, and over 5% on all 28 samples (5.8–16.7%). On trees it is 16.6% (val 6.0%), on solid surface 7.0% (val 4.4%).
      - SSC-Priors generates 25.3 M voxels against 8.0 M never-seen truth voxels; PatchScene generates 7.9 M.
      - PatchScene: 1.4% (1.1% on single trips, 2.2% on merges), at most 3.9% on any sample and seed.
    - **PatchScene seed spread.** Pooled F 0.556 / 0.559 / 0.554 for seeds 0, 1 and 2; free share 1.35–1.37%. Within a spot-size group the seeds differ by at most 0.021.
    - **Breakdowns.**
      - One trip against merges: PatchScene 0.556 / 0.553, SSC-Priors 0.650 / 0.664, baseline 0.338 / 0.330.
      - At 0.4 m (baseline / PatchScene / SSC-Priors): 0.471 / 0.654 / 0.743.
      - Spot spread at 0.2 m (one trip): baseline 0.180–0.419, PatchScene 0.367–0.672, SSC-Priors 0.495–0.739. spot_12_-130 is lowest for all three.
      - Town01 val → Town10HD test: baseline 0.223 → 0.337, PatchScene 0.570 → 0.556, SSC-Priors 0.605 → 0.653.
    - **The 6a stop rules.**
      1. Anything beats the baseline on never-seen surface: yes, both teachers.
      2. The non-generative control against the generative teacher: the control has the higher F, by 0.097, but at a free share of 10.0% against 1.4%. There is no test number at a matched free share, because SSC-Priors' threshold must not be re-chosen on Town10HD. On val16, SSC-Priors matched PatchScene's F only from about 4% free.
      3. Free share at most about 5%: PatchScene passes (1.4%). SSC-Priors fails: its free share is over 5% already on the 28 Town01 samples (5.2% pooled; 4.9% on val16, where it was chosen), and 10.0% on Town10HD.

      Single training seed for each teacher; one test town, so no CI (rule 5); numbers only. The go/no-go is the person's (decided 2026-12-28: go; see the 2026-12-28 and 2026-12-29 entries below).
  - Pictures of both teachers (2026-12-28; Town01 and the training towns only, never Town10HD), in `step6/figures/teachers/`, checked by the reviewer with its own recount, and by the person on 28 December ("sheets OK").
    - Sheets:
      - `town01_{one_trip,three_trips}_{worst,random}.png` (first drawn 15:23–15:24; redrawn 19:47–19:49 at the person's request, before their check, with the wording and layout of the seeds and train sheets: same picks, every panel's counts unchanged);
      - `town01_seeds.png` (PatchScene seeds 0–3 on spot_192_-199, the median place);
      - `train_town0{2,3,5}.png` (each town's one-trip window with the largest never-seen share, and one random window).
    - Every panel's counts equal score6's.
    - What they show (numbers from ad-hoc CPU scripts in the session scratchpad, reproduced by the reviewer):
      - **PatchScene draws a flat layer at road level wherever the ground leaves the road plane.** Where the ground drops, it floats in observed free space: 75% of PatchScene's free-space voxels on the 28 Town01 samples (79% without spot_396_-34). Where the ground rises, it sits inside the terrain. Together that is 41% of its wrong voxels, but 26% without spot_396_-34, a plateau about 9 m over the road that holds 71% of the raised-ground ones. For SSC-Priors the share is 14% (9%).
      - **SSC-Priors' free share comes from thickening observed surfaces.** 63% of its free-space voxels are within 0.4 m (the 5×5×5 cube) of an input-occupied voxel, and 59% are in the tree zone. It also fills a Town02 conifer stand as solid volume, with columns up to 20 m.
      - **PatchScene's seeds give nearly the same F but not the same shapes.** On spot_192_-199, F is 0.667–0.679 (one trip) and 0.682–0.692 (merge). 75% / 69% of all generated voxels come from all 4 seeds, but only 48% / 50% of those more than 0.5 m over the ground, and 26% / 27% from one seed only. The seeds disagree mostly in tall columns (trees, walls).
      - **Training fit.** PatchScene's precision on the 6 training samples is 0.72–0.99, against 0.49–0.79 on the 28 Town01 samples. Town03 (0.78, 0.72) lies inside the val range, and 6 samples (each town's hardest among them) say little.
      - **Town05 raised road (data, not teachers).** 112 of Town05's 312 training samples lie on a road deck about 10 m over the ground beside it (not a map edge). That ground lies under the grid floor (2 m below the road), so about half of such a disc has no truth in the grid, and the input sees empty space there. The baseline's ground estimate continues the road plane there and scores as wrong: baseline precision 0.03–0.33 (median 0.15), against a median of 0.83 at ground level. All 29 training samples with baseline precision under 0.1 are on it. The teachers' target there is correctly empty.
- **2026-12-28:** The person checked the step 6a pictures ("sheets OK": the 8 sheets in `step6/figures/teachers/`, step 6) and decided 6a's go/no-go: **go, with both teachers** (step 6).
  - 6b continues with PatchScene as the generative teacher and SSC-Priors as the non-generative control.
  - Before 6b, SSC-Priors gets a free-space constraint chosen on Town01, so that 6b compares the two teachers at a matched free share. How it is built is not decided. On Town10HD, SSC-Priors' F lead (0.653 against 0.556) came at a free share of 10.0% against 1.4%, and stop rule 2 cannot be read without that comparison.
  - 6b's GPUs are a separate decision (section 6). Still open: GCA (port or replace), and whether multi-trip merging is worth it on nuPlan (section 8).
  - *Superseded on 2026-12-29 (next entry): SSC-Priors leaves 6b, so it gets no free-space constraint; GCA is left out.*
- **2026-12-29:** The person set up 6b and step 7 (asked on 28 December, answered on 29 December):
  - SSC-Priors is not looked into further ("let's not look into more on ssc-priors"): it leaves 6b, with no free-space constraint and no retraining, and its 6a numbers stay as the record. 6b trains PatchScene only, against the baseline. GCA is left out too.
  - Towns: Town04, Town06 and Town07 are downloaded and added to the training towns (Town02, 03, 05). Town01 stays the validation town. Town10HD stays the test town, for its second and last use: nothing was tuned on it, but the 6a go decision looked at its numbers.
  - GPUs: 3 seeds, one after another on all 4 GPUs with 6a's recipe (batch 14 per GPU, 24 h each), about 3 days, once all 4 GPUs are free (GPU 0 too: each seed needs about 122 GiB free on every GPU).
  - Checkpoints: the same full selection as 6a for each seed (13 candidates on Town01 val16, 50 steps, EMA), run after all three seeds have trained, about 9 GPU-hours. Training seeds 777, 1777 and 2777 (777 is 6a's, so 6a and 6b seed 0 differ only in the data; the seeds are 1000 apart because each rank and epoch offsets the seed).
  - 6b go (later on 29 December): the person checked the 6b sample sheets and gave the go ("6b sheets OK, go"). The chain waited for all 4 GPUs (about 04:45, 30 December); the same evening the person chose to start at once on 2 GPUs per seed instead ("2 GPUs now"): global batch 28, so 6b against 6a is confounded (data and global batch), and the seeds run two at a time. The Phase 2 session agreed to queue no GPU work until 6b ends; its PanoBench VAE pretraining waits until after 6b, as the person chose.
  - Step 7 on AV2 starts now, beside 6b's data: 6a's PatchScene on the 10 AV2 places, scored on the surface the other trips add. Its input builder is not built yet.
  - Held-out check for the new towns (same measure as 2026-12-20, section 4 step 6; it reproduces the 2026-12-20 table exactly): Town04, 06 and 07 share 0–2% of their large objects with Town10HD in both directions, under the 2026-12-20 vehicle and foliage rules and today's. Among the training towns, Town06 is the closest to the old ones (60% of Town03's large objects occur in it); Town04 (5–17%) and Town07 (0–13%) add more new models.
  - Step 7 scoring (the person's choice): trees are split out of the report with SAM3 "tree" masks from the trips' ring cameras, projected onto the scored surface. They are used only to split the report, never to train, tune or choose (rule 3); SAM3 itself learned from human labels, as LitePT did. The pass rule is read on all 10 places, with the 7 untuned places also reported apart. These are training places, so this is a design check of the rule, not step 7's pass, which is read once on reserved places at the end (with detector tracks, rule 2). Its seeds 0 to 2 are sampling seeds of one trained model, not rule 5's training seeds.
  - Step 7 tree votes: a camera view is hidden if the trip's LiDAR depth is in front of the voxel, or, only where the LiDAR has no depth, if a known or changed voxel is (version 3, the reviewer's advice). The first version applied the voxel test everywhere and left 22–35% of the known surface unvoted; version 3 leaves 1–11%.
  - Step 7 design-check result (section 4, step 7): PatchScene dF +0.171 at 0.2 m on 10/10 places, free share 0.9%.
  - Step 7, generation the score cannot see (the person's choice, "Report + camera checks"): every step 7 read reports, for every method, the share of generated voxels in unknown space per height band, split into "unknown to every trip" and "occupied in the merged state from a single sweep". Two camera checks are added, both report-only: below the LiDAR's reach, where generated unknown voxels lie against the sweep's LiDAR depth (within 1 m, in front, behind); above it, the share of generated unknown voxels that land on SAM3 "sky" pixels in most of at least 2 clear camera views. SAM3 learned from human labels, so the sky check never trains, tunes or chooses (rule 3). No limit on the unscored share. These rules are fixed before any reserved place is scored; a limit, if one is ever wanted, must also be fixed before then. They are tried first on the 10 design places. The sky check's mask sheet (`step7/figures/sky_masks.png`: 12 camera views with the SAM3 sky mask, 001's glass tower, 025's bare crowns and one random view per place) was checked by the person on 29 December: OK.
- **2026-12-30:** 6b keeps 2 training seeds (the person, 13:30): the results must be backed up on 31 December, and seed 2 would end too late (about 20:45 on 31 December). Seed 2 is not trained, so 6b has 2 of rule 5's 3 training seeds. The person chose the full plan ("Full, done ~10:00 Dec 31"): each seed's full checkpoint choice, then with its chosen checkpoint the step 7 check on the 10 AV2 places (sampling seed 0; 6a's 3 sampling seeds agreed within 0.010 F per place) and 6b's one Town10HD test ("Include it"), before the backup.
- **2026-12-31:** 6b finished at 07:29, before the backup (results in section 4, steps 6b and 7). No decision was taken. An incident, with no effect on any number: the overnight chain (`finish_6b.sh`) ran the Town10HD scoring in `sjy-teachers`, which has no parquet library, so both seeds' scoring stopped at its first file write, after sampling seed 0's 28 samples; sampling seeds 1 and 2 never started (its tests had faked that step). The same command was rerun in `sjy-complete` for both seeds, and the reviewer checked the command, the inputs and the numbers. A fix to the chain is being made; it goes to the reviewer before the chain is used again.
