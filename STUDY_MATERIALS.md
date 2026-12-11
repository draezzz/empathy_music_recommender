# Study 2 materials: protocol, consent and questionnaires

The exact wording participants saw. The source of truth is [app/backend/study_config.json](app/backend/study_config.json) (consent version `v3-2026-12`); the screens are built in [app/frontend/js/app.js](app/frontend/js/app.js).

## Procedure

1. **Consent.** The participant reads the consent text below and ticks: *"I am 18 or older, I have read the information above, and I agree to take part."*
2. **Participant ID.** A random ID (for example `P-XXXXXX`) is shown. It is the only identifier and is used to continue later or to request deletion.
3. **Taste onboarding ("Tell us what you like").** 20 song previews of 20 seconds each; the participant rates at least 10 as Like or Nope.
4. **Three listening sessions**, one per condition, in a Latin-square order (ABC, BCA or CAB, assigned in turn by sign-up order). Condition names are never shown. Each session:
   - Pre-session questions (below).
   - About 13 minutes of listening (minimum 10). The current song is never interrupted; only the "Up next" queue changes. A fit check appears every 4 songs.
   - Post-session questionnaire (below).
5. **Debrief.** After the last session, the "Your music" screen shows songs the participant enjoyed and new picks, and the three conditions are explained.

**Exclusions** (applied in [analysis/prepare_study2.py](analysis/prepare_study2.py), each logged with its reason): pilot accounts, abandoned or unfinished sessions, and sessions with fewer than 3 finished tracks.

## Conditions

| Condition | When it steers | Where it steers |
|---|---|---|
| A: Taste only | Never | – |
| B: Inferred need | At least 2 skips in the last 4 tracks, and either a skip-rate z-score above 1.0 or a Study 1 next-skip probability of at least 0.60 | Volume lowered by 0.15 or more → wind down; volume raised by 0.15 or more → energize; skipped high-energy songs (≥ 0.6) → wind down at night (10 PM–4:59 AM), otherwise focus; skipped low-energy songs (≤ 0.4) → energize; otherwise by time of day |
| C: Explicit mood | Whenever the chosen need is not "Keep it as it is" | The need chosen before the session, changeable with a one-tap mood chip |

Need targets (Spotify audio features):

| Need | Target |
|---|---|
| Wind down / relax | energy ≤ 0.40, acousticness ≥ 0.50, tempo 60–105 BPM, valence 0.20–0.70 |
| Focus / concentrate | energy 0.25–0.60, instrumentalness ≥ 0.60, speechiness ≤ 0.10, valence 0.30–0.70 |
| Energize / lift my mood | energy ≥ 0.65, valence ≥ 0.55, danceability ≥ 0.55, tempo 110–180 BPM |
| Keep it as it is | no target |

Scoring: λ × target fit + (1 − λ) × taste − skip penalty, with λ = 0.60 when steering and 0 otherwise; taste is a content-based nearest-neighbour score (k = 10); maximal marginal relevance (0.80) adds variety. After a trigger, B's steering weakens by ×0.7 per track until below 0.15.

## Consent text ("Before you join")

> This study is part of a research project on music recommendations that respond to how you feel. You will listen to music for about 12-15 minutes per session and answer short questions before, during, and after each session.
>
> What we record: the songs you play, when you press play, pause, next or seek, your in-browser volume setting, the time of day, and your answers. We do not record your name, email, microphone, location, or anything outside this page.
>
> You are identified only by a random participant ID shown on the next screen. Write it down if you want to withdraw later; we cannot link it to you otherwise.
>
> Taking part is voluntary. You can stop at any time by closing the page, and you can ask for your data to be deleted by sending us your participant ID.
>
> Songs are well-known tracks from around the world, mostly Western pop, K-pop, C-pop, J-pop, and Filipino (OPM), plus some instrumental study music. They are played through an embedded YouTube player in privacy-enhanced mode, so YouTube receives the usual technical information a website video sends (such as your IP address). YouTube may occasionally show an ad; we do not choose or control ads. Title and artist are shown for every song.

## Pre-session questions

1. **"What kind of music would help you right now?"** Wind down / relax · Focus / concentrate · Energize / lift my mood · Keep it as it is
2. **"What are you doing right now?"** Studying / working · Commuting · Winding down · Exercising · Chores · Other
3. **Mood grid.** A two-dimensional valence–arousal grid: tap where you are right now. Horizontal axis: Unpleasant to Pleasant. Vertical axis: Calm / sleepy to Energetic / tense. Stored as valence and arousal from −1 to 1.

## During the session: fit check (every 4 songs, optional)

**"How well does the current music fit what you need right now?"** 1 (Not at all) to 5 (Perfectly).

In Condition C only, a mood chip ("What do you need now?") lets the participant change their need at any time.

## Post-session questionnaire

The same valence–arousal grid as before the session, then seven items on a 5-point scale (1 = Strongly disagree, 5 = Strongly agree), adapted from ResQue (Pu et al., 2011) and Knijnenburg et al. (2012):

| Measure | Item |
|---|---|
| Fit | The songs fit what I needed during this session. |
| Perceived empathy (item 1) | The app seemed to understand how I was feeling. |
| Perceived empathy (item 2) | The music adjusted to my state in a way that felt considerate. |
| Satisfaction | Overall, I am satisfied with the music I got. |
| Effort (reverse-coded in the overall mean) | I had to put in a lot of effort to get suitable music. |
| Stayed focused on activity | I was able to stay focused on my activity without thinking about the music player. |
| Would keep listening | I would keep listening with this app in a similar moment. |

Optional open question: **"Anything that felt especially right or wrong about the music?"**

## What the app logs

Play, pause, seek, next, replay, volume change, tab visibility and YouTube errors or ad stalls, with timestamps; every recommendation decision with its input features, model probability, trigger status and reason. Table definitions: [app/backend/empathy_app/models.py](app/backend/empathy_app/models.py).
