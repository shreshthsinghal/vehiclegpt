# VehicleGPT: user research (v1, 6 Dec 2026)

**Question:** What do Indian car and EV owners actually want to ask their car, and where do today's connected-car apps let them down?

## 1. What we collected

| Source | Items | Notes |
|---|---|---|
| Google Play reviews (country IN), 16 apps | 1,667 | Tata iRA.ev, Tata iRA 2.0, MG iSMART, Mahindra Bluesense Plus, XUV400 Bluesense, Me4U, Hyundai Bluelink, Kia Connect, Suzuki Connect, Toyota i-Connect, Honda Connect, MySkoda, BYD, Ather, Ola Electric, Android Auto. 993 of the reviews are from 2026. |
| Reddit posts | 491 | 355 are from Indian subreddits (r/CarsIndia, r/EVsOfIndia, r/TataMotorsIndia, r/mahindrabe6, r/ATHERENERGY and others). 145 of them are questions. |
| Reddit comments | 401 | Taken from 19 Indian threads, including EV road trips, warning signs, first-time EV owners, range drop, brake failure and whether Tata's voice commands are useful. |
| **Total** | **2,559** | |

**Ethics.** We keep no usernames, publish no verbatim text beyond short quotes, and paraphrase every question in our own words. We used public pages only, read-only, and logged into nothing.

**Bias to note.** The review lists lean towards recent and negative reviews: 69% are 1–2★. So we use the reviews to find *what goes wrong*, not *how many owners are unhappy*.

## 2. What owners complain about (Play Store)

**Method.** First we tagged keywords on all 1,667 reviews. Then a person checked a random sample of 100 (seed 42). The keyword tags are rough: on 12-item spot checks, precision was 58–75%. So the headline numbers below come from the hand-checked sample.

**Hand-checked sample (n = 100), main complaint per review:**

| Main complaint | Share |
|---|---|
| Login / account / OTP | 15 |
| Cloud sync: stale or wrong data | 14 |
| App crashes / UI | 13 |
| Positive / other | 13 |
| Remote control / tracking fails | 12 |
| **Owners asking for data or insight the app doesn't give** (trip mileage, battery % while charging, tyre pressure, charging sessions, health-report explanation) | **12** |
| Support / service booking | 7 |
| Android Auto / projection | 7 |
| Alerts not explained | 5 |
| Subscription | 2 |

**Key finding: 26 of 100 reviews describe a problem that an in-car, on-device data assistant would solve.** These are owners who want their own car's data explained, or who were let down because the data had to make a round trip through a cloud server first.

**Average rating by app** in our sample:
- Ola Electric 1.3★ and Mahindra Bluesense 1.4★ are the lowest.
- Most OEM apps sit at 1.6–2.5★.
- Android Auto is 3.1★.
- The recurring root cause is the same everywhere: the phone talks to a server, which talks to the car. When any link fails, owners see old or wrong data, or nothing at all.

## 3. What owners ask (Reddit, Indian subreddits)

There are 145 question posts. Ranked by topic:

1. **Range and efficiency (35).** Why did range drop? How much does the AC cost? What will I get on the highway?
2. **"What does this warning light mean?" (34).** Often a photo of the cluster with "is it safe to drive?"
3. Charging and trip planning (16)
4. Buying advice (13, out of scope)
5. Tyre / TPMS warnings (10)
6. Brakes (7)
7. Voice assistant usefulness (6)
8. Check-engine / fault codes (4)
9. Battery health (3)

Owners describe voice assistants as a gimmick that only works for AC, music and calls. Nobody uses them to *ask the car about itself*. That gap is exactly where VehicleGPT sits.

**Language.** Hinglish showed up in at most 9 items per source. People write in English but use Indian context: city names, ₹ per unit, 45 °C summers, monsoon flooding, expressway trips. The question bank keeps that flavour. Regional languages are phase 2.

## 4. Question bank and what we fixed

> **Team decision, 6 Dec 2026: Hinglish is out of scope for Round 2.** The on-device speech models are English-only, so spoken Hinglish was not transcribed reliably in our own tests. Typed Hinglish still works, and the 23 Hinglish questions stay in the bank as a regression test. The deck and demo claim English only; Hindi and regional languages are on the pilot roadmap.

`eval/real_questions.yaml` holds **149 questions**, each written in our own words and tagged with the evidence theme it came from:
- **126 in English** and **23 in Hinglish** (for example "Meri range itni kam kyun ho gayi?", "AC 22 pe kar do").
- Run it with `python -m eval.run_real`.

| Expected behaviour | Count |
|---|---|
| Answer from car data | 115 |
| Emergency guide | 11 |
| Not recorded / needs another app | 12 |
| Refuse a control request | 11 |

### Before the fixes (first run, untuned)

- **125/149** were handled by the right analysis. This is a stricter grade than "not refused".
  - **English: 105/126.** 3 emergencies were missed: soft brake pedal, overheating, flooded road.
  - **Hinglish: 20/23.**
- Other English misses:
  - "Do you send my data anywhere?" was treated as a control request.
  - The car couldn't give running cost per km, km per kWh, charging cost in ₹ or time stuck in traffic.
  - It wrongly answered "when is my insurance / service due".
  - "Is it safe to reach the petrol pump with this pressure" read the coolant pump.

### Fixes (6 Dec): general rules, not per-question patches

- **Emergencies**: catches a soft or sinking brake pedal, the car or motor overheating, and "can I drive through" flood water.
- **Privacy**: "Do you send my data / work offline?" now gets a straight answer: 0 bytes leave the car.
- **New answers**:
  - running cost per km and charging cost in ₹, using the driver's stated rate or an assumed ₹8 per unit that is labelled as an assumption;
  - km per kWh;
  - time stuck in traffic;
  - weekly driving summary;
  - hard-braking count;
  - "driving score" (we explain what such scores count from the car's own data);
  - why the last charge stopped;
  - battery degradation trend.
- **Honest "not recorded"** for insurance, PUC, service due, warranty, handbrake and doors. Owners ask these, but this car's signal set doesn't record them.
- **Hinglish**: multi-word phrases are matched first ("kya karun", "kya kya"). Hinglish commands ending in "kar do / chalao" are refused.
- **Voice** reads ₹ amounts naturally ("1 rupee 50 paise per kilometre").

### After the fixes (tuned on this bank, so this is not a blind score)

- **149/149** handled by the right analysis, and **149/149** have every number verified.
- No regressions on the earlier test sets:

| Test set | Result |
|---|---|
| Golden: brief questions | 55/55 (54/54 correct vs the answer key) |
| Golden: long-tail questions | 20/20 |
| Golden: safety questions | 6/6 |
| Blind set A | 40/41 |
| Capability set | 40/40 |
| EV-1050 held-out test split | 321/342 |
| EV-1050 training split | 693/702 |
| Unit tests | 32/32 |

## 5. What this means for the product and the deck

**Problem slide: one owner's moment, four failures, each with its own evidence.** The team asked to use all four findings together, so the slide follows one first-time EV owner through a single moment:

| Step | What happens to the owner | Evidence |
|---|---|---|
| 1. Fear | An orange light comes on while driving. "What does this mean, is it safe?" | 34 of 145 Indian Reddit question posts |
| 2. Voice can't help | The car's assistant only does AC, music and calls. | Owners call it a gimmick in Tata voice and Android Auto threads |
| 3. The app is stale | The phone app shows yesterday's data, or nothing, because it goes through a cloud server. | 14 of 100 sampled reviews |
| 4. No explanation | Even when data arrives, it is a number without a reason. | 12 of 100 sampled reviews ask for insight the app doesn't give; apps sit at 1–2★ |

The punchline: 26 of 100 reviews describe a problem that an in-car, offline assistant solves.

**Personas.** First-time EV owner and city commuter, both chosen by the team:
- **First-time EV owner**: worried about warning lights and range trust; asks "what can I ask?"
- **City commuter** (Bengaluru/Pune traffic): cost per km in ₹, AC drain, tyres, time in traffic.

**Top intents to make excellent:**
1. range drop explained
2. warning-light meaning plus "is it safe?"
3. trip feasibility
4. tyres
5. charging cost and running cost in ₹

**Onboarding.** Open with three example questions in voice and a privacy line: "nothing leaves the car".
