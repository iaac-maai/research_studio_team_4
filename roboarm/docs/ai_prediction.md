# The AI prediction model, explained simply

This is a short guide for anyone on the team, no coding knowledge needed.
Everything here is a **simulation**: no real sensor, camera or worker was used.

![The AI predicting 48 simulated walks it never practised on](topview_slide_8x6.gif)

## The idea in one sentence

The robot "watches" where a person was during the last second and guesses
where they will be 0.5, 1, 1.5 and 2 seconds from now, like a tennis player
reading where the ball is going.

## Rule vs. AI: what's the difference?

There are two ways to make a guess:

| | Rule (formula) | AI (learned) |
|---|---|---|
| How it guesses | We write the rule ourselves, e.g. "they keep walking straight at the same speed". | We show it thousands of examples and it finds the pattern itself. |
| Where it lives | `prediction.py` (see [prediction.md](prediction.md)) | `learned_prediction.py` and `topview_prediction.py` |

Our AI learns from examples. That is what "training" means here.

## How it was trained, step by step

1. **Make practice walks.** The computer makes up 2,000 walks of a construction
   worker seen from above. Some walk straight, some turn right, some turn left
   and some turn several times. Speeds are 0.9 to 1.4 m/s (normal walking).
2. **Pretend to be a sensor.** For each walk we only keep what a sensor would
   see: 10 positions per second, each a little bit wrong (about 3 cm), and only
   from the past.
3. **Make examples.** Each example pairs "the last second of positions" with
   "where the worker really was 0.5 / 1 / 1.5 / 2 s later". That gives about
   45,700 examples.
4. **Learn.** The model finds the best numbers (weights) that turn the
   "last second" into the "future position". It looks at each walk from the
   worker's own point of view (as if they always face forward), so it learns
   how people *walk and turn*, whatever direction they face.
5. **Take the exam.** We test it on 200 **new** walks it never saw while
   practising. That way we know it learned the pattern instead of memorising
   the answers.

The type of AI is called **ridge regression**. It is one of the simplest kinds
of machine learning: a careful "line of best fit" with many inputs. It is small
and fast, and it only needs NumPy (no big AI libraries).

## The safety zone

The model also learns **how wrong it usually is**. That becomes the peach
circle in the GIFs: "the worker is probably somewhere inside here". The circle
is bigger further in the future, because the future is harder to guess.

## How did it do? (exam on 200 new walks)

Average distance between the guess and where the worker really was, 2 seconds
ahead. Smaller is better. "Straight rule" means "they keep walking straight at
the same speed".

| Kind of walk | AI | Straight rule |
|---|---|---|
| Walks straight | 0.68 m | **0.47 m** |
| Turns right | **0.85 m** | 1.15 m |
| Turns left | **0.80 m** | 1.06 m |
| Mixed turns | **0.90 m** | 1.14 m |

What this means:
- **When people turn, the AI guesses better** (about 25–30 cm closer at 2 s).
- **When people just walk straight, the simple rule is better**, because
  "keep going straight" is exactly right there. The AI is a bit more careful
  because it has learned that people sometimes turn.
- One second ahead, the AI is about 24–32 cm off; two seconds ahead, about
  70–90 cm. Guessing further ahead is always harder.

(Settings: practice walks with seeds 1000–2999, exam walks with seeds 1–200,
sensor 10 Hz with 3 cm noise, 1 s of history. The saved model is
`results/topview_predictor_20261216_184754.json`.)

## What the GIFs show

| Colour | Meaning |
|---|---|
| Green dot and line | The worker and the path they walked |
| Grey dots | What the sensor saw (a bit noisy) |
| Orange dots | The AI's guesses: 0.5, 1, 1.5 and 2 s ahead |
| Peach circle | The 1-second safety zone |
| Grid squares | 1 metre |

For the slides: `topview_slide_2x2.gif` (4 walks to explain), then
`topview_slide_8x5.gif` or `topview_slide_8x6.gif` (40 or 48 walks, to show it
works on many walks it never practised on). The same 4 walks sit in the
top-left corner of the big grid.

## Limits

- **All simulated.** The walks are made up by the computer. Real workers stop,
  carry things, step back and react to others. A real sensor would also be
  messier.
- **It only knows walking.** It does not know the task (e.g. putting up
  drywall). Task-aware prediction is **future work**.
- **It is not yet connected to the robot arm.** This is a separate top-view
  demo. The arm simulation is a side view where people only move left and right.
- **An earlier, simpler version** (`learned_prediction.py`) does the same in
  one direction (left/right) for the arm simulation. At 1 s ahead it was about
  as good as the best formula: slightly better for a rolling object
  (0.16 m vs 0.19 m) and about equal for walking and random motion.

## How to run it yourself

From the `roboarm` folder:

```
python topview_prediction.py          # train, take the exam, make 4 example GIFs
python learned_prediction.py          # the simpler left/right version
python learned_demo.py                # GIF of the simpler version
python -m pytest -q tests/test_topview_prediction.py tests/test_learned_prediction.py
```

Each run writes **new** files into `results/`. It never overwrites old ones.
GIFs need Pillow and are not stored on GitHub.
