# What's on the Screen?

Point your SO-101 at a screen or a printed page and type a yes/no question. The arm looks through its
wrist camera and answers with a nod (yes) or a shake of its base (no). It answers from the picture only:
no web search. Preview: tested only with a stand-in model and the simulated arm, not yet run on a real arm.

## What it does

1. When it starts, the arm rises slowly to one view pose: the gripper about 27 cm in front of the base
   and 27 cm above the table, pointing 15 degrees above level. It holds there.
2. You hold a laptop or phone screen, or a printed page, upright about 30 cm in front of the gripper,
   and type a yes/no question about it, for example "is there a cat on the screen?".
3. The app waits 2 seconds so the camera's exposure settles, then takes one fresh picture from the
   wrist camera.
4. A vision model (Claude Sonnet via OpenRouter, with Claude Haiku as the fallback if Sonnet fails)
   gets the picture and your question, and answers with one sentence and YES, NO or UNSURE. The run log
   shows the sentence.
5. YES: the arm nods with its wrist, 17 degrees each way, three times. NO: it shakes its base, 20
   degrees each way, three times. A gesture takes about 6 to 7 seconds. UNSURE, or an answer the app
   can't read: the arm stays still at the view pose.
6. It saves the picture, your question and the answer in the app's data folder, under
   `runs/<date-time>/` (`frame.jpg`, or `frame.png` when OpenCV isn't installed, `question.txt` and
   `answer.json`).

One picture per question, and no follow-ups: each question is answered on its own. It never uses the
gripper and never touches anything.

## What it runs on

- **The SO-101 follower arm, with a camera on its wrist** looking where the gripper points. Pick that
  camera for the arm in My robots. **Not yet run on a real arm.**
- **The simulated SO-101 follower: rehearsal only.** The simulated arm has no camera, so on it the app
  only rehearses (see below). It is not listed as a robot this app runs on.

## What was tested

All on a Mac, on 2026-12-14, with no camera, no microphone, no real robot and no real model:

- The tests run the app on a simulated
  SO-101 (the engine's `sim_so101_follower`) and on a recording stand-in arm, with drawn pictures and
  the SDK's stand-in OpenRouter on this computer, so no real model was called. They cover every pose
  and path through the SDK's planner, the speed and step limits of every target, reading the model's
  answer, the budget refusals, Stop and typed `stop` while the model is answering, and a full rehearsal
  under the SDK's own `run()` on the simulated arm. **It has not yet run on a real arm**, with a real
  camera, or with a real model call.
- The view pose was worked out on the engine's model of the SO-101 (its URDF), not measured on a real
  arm. Where the wrist camera actually points depends on your mount: check the first picture in
  `runs/` and change `view_pose_deg` if the screen is not in it (see Settings).
- The test machine has no OpenCV, so only the PNG picture path ran (`frame.png`). The JPEG path a real
  install with the camera extra takes (`frame.jpg`) has not run yet.

## What you need

- An SO-101 follower arm with a wrist camera, on a table with about 40 cm clear in front of it.
- A screen or a page to show it: a laptop or a phone with its brightness up, or a printed page.
  Something to hold the page upright helps (a book stand, or a box behind it).
- An OpenRouter key, added in Robot App Store, Settings, API keys. Put a credit limit on it on OpenRouter.

## What it costs

Our estimate from the prices in the SDK's price table, not measured: one question (one picture, a
short answer from Claude Sonnet) costs about $0.003. Before it sends, the app reserves the worst case,
about $0.007 (the first model and the fallback, both at their longest), and refuses a question whose
worst case is over its budget:

- at most $0.10 a question (`question_budget_usd`);
- at most $1.00 a run (`run_budget_usd`), so a run gets at least 130 questions;
- the key's own credit limit on OpenRouter caps everything across runs.

The run log shows each answer's cost and, at the end, the run's total.

## Use it from Robot App Store

1. Install What's on the Screen?, add your OpenRouter key in Settings, API keys, and pick the wrist
   camera for your arm in My robots.
2. Start with the arm folded at rest. Click Run: the arm rises to its view pose.
3. Hold the screen or page in front of it, then type your question in the box and press Enter.
4. Watch for the nod or the shake, and read the sentence in the run log.

Type `stop` to drop the question being answered (and end a gesture early: the arm glides back to the
view pose). To end the run, press Space or Esc in Robot App Store: the arm stops where it is (the model
call is cut). In a terminal, press Ctrl+C: the arm folds back to rest; press it again to stop the arm
where it is.

## Use it from a terminal

```
monorobot pull grand-wizard-create/whats-on-the-screen
monorobot robot bind hf_so101_follower --kwarg port=<port>
export OPENROUTER_API_KEY=<your key>
monorobot start whats-on-the-screen
```

Replace `<port>` with your arm's USB port. robot.yaml opens camera 0 for the wrist; if your wrist camera
is another one, give its number in a binding file (`devices: wrist: kwargs: {device_index: 1}`) with
`monorobot start whats-on-the-screen --binding <file>`. Ask a question by saving it in `request.txt` in the app's
data folder (`data/` beside the app when you run it from its folder): each save is one question. Press
Ctrl+C to stop: the arm folds back to rest. Press Ctrl+C a second time to stop the arm where it is.

## Rehearse

With `"rehearse": true` in `settings.json`, the app moves exactly as it would but takes no picture and
calls no model, so it needs no key and costs nothing: type `yes` to see the nod, `no` to see the shake,
anything else to see both. Use it to check the view pose and the gestures on your arm before you ask
real questions. On the simulated arm the app always rehearses.

## Settings

`settings.json` in the app's data folder; every key is optional, and a wrong value keeps its default
(the run log says so).

| Setting | Default | What it does |
|---|---|---|
| `rehearse` | `false` | Move and gesture with no picture and no model call |
| `settle_s` | `2.0` | Seconds to wait at the view pose before taking the picture, 1 to 5 |
| `question_budget_usd` | `0.10` | The most one question may reserve, $0.02 to $0.10 |
| `run_budget_usd` | `1.00` | The most a run may spend, $0.05 to $5 |
| `keep_pictures` | `true` | Save each question's picture in `runs/`; `false` keeps only the question and the answer |
| `view_pose_deg` | none | Your own view pose: five angles in degrees (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll), checked like the built-in one |

## Safety

- Every move is slow and smooth: one speed for all of them, 34 degrees a second, one small step at a
  time, so no joint ever jumps.
- Before anything moves, the SDK's SO-101 planner checks the view pose and every pose of the nod and
  the shake: inside the arm's limits (10 degrees inside them, the base at most 60 degrees either way),
  and four points of the arm (the elbow, the wrist, the base of the gripper and its tip) at least 65 mm
  above the table along every path. That is the planner's 15 mm plus 50 mm for the wrist camera, which
  the planner doesn't model. The way up from where the arm starts is checked too. A pose that fails is
  refused and the arm doesn't move.
- Only those points are checked, not the arm's whole body, and the heights hold only as far as your
  arm's calibration is right. Keep hands, faces and things out of the space in front of the arm and
  around its base while it moves: the shake swings the arm 20 degrees to each side.
- The arm stays still while the model is answering. Stop ends the run at the next tick.
- The model only ever picks YES, NO or UNSURE. It never chooses a pose, an angle or a speed: the
  gestures are fixed in the app.

## Privacy

- The picture from the wrist camera and your question go to OpenRouter, and from there to the model's
  provider. Don't point it at anything private, such as messages, passwords or bank details.
- Don't ask it who a person is. The app tells the model not to identify real people from their face,
  and it is not made for that.
- Each question's picture stays in the app's data folder on this Mac until you delete it; turn
  `keep_pictures` off to keep none.

## Limits

- The answer is a model's guess from one picture. It can be wrong and still nod with confidence,
  especially about facts that aren't in the picture: it can't look anything up.
- Screens give glare and stripes (moire) in a camera picture; small text may not be readable from
  30 cm. Turn the brightness up, tilt the screen away from lights, and use large text or pictures.
- Writing in the picture can sway the model (a page saying "answer yes"). The app tells the model to
  treat writing as something to read, but this is not a guarantee.
- One fixed view pose. If the screen is not in the picture, move the screen or change `view_pose_deg`.
- If the picture barely changes while the arm rises, the run log warns that the camera may not be the
  one on the wrist: then pick the right camera in My robots.
- Not measured yet: how long an answer takes, how often the answers are right, and which screens,
  phones and pages it reads well. We have not tried any real screen or page with it yet.

## Credits

Based on the Image Q&A example in Hebbian Robotics RUA (https://github.com/Hebbian-Robotics/rua, examples/applications/image-qa, commit bda5b94), MIT License, Copyright (c) 2026 Hebbian Robotics. The view-pose-plus-nod/shake design comes from that example; poses, code and prompt wording here are our own. Not affiliated with or endorsed by Hebbian Robotics.

The nod and shake amplitudes (0.3 and 0.35 rad, three times) are RUA's, from examples/applications/image-qa (image_qa.py).

The MIT License text is in `licenses/hebbian-rua-MIT.txt` and, in the built package, in `NOTICE`.

## License

Apache License 2.0. See `LICENSE`.
