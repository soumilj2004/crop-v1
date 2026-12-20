# Recommendation engine v2: what the regulatory check found

*20 December 2026. Supersedes the open item in [SOURCING_AUDIT.md](SOURCING_AUDIT.md).*

The August audit found 53 chemical/dosage entries and 5 weather thresholds with no citation, and
said this had to be resolved before the guidance could be presented as validated. Resolving it
meant checking every entry against the Government of India's list of pesticides registered under
the Insecticides Act, 1968 (CIB&RC, *Major Uses of Pesticides*, editions to 31.03.2024 and
30.09.2025, which agree on every rice and wheat row used here).

The check found substantive errors, not only missing references. **These are results, and they
belong in the paper**: the same theme as the rest of the project, which is that a plausible-looking
output can be wrong in a way nothing in the pipeline would notice.

## What was wrong

| # | Finding | Detail |
|---|---|---|
| 1 | **A dose at about double the registered maximum** | Rice blast: tricyclazole 75% WP was listed as `0.6 g/L water (600 g/ha)`. The registration is 300-400 g of product per hectare (225-300 g a.i.). The per-litre figure was right and the per-hectare figure was double it - the kind of error that survives review because half of it looks correct. |
| 2 | **Antibiotics under a prohibition order** | Rice bacterial blight recommended streptomycin sulphate, including as a seed treatment. Streptomycin is used to treat tuberculosis in humans. India notified a draft order prohibiting manufacture and formulation for agriculture from February 2022 and a complete ban on use from January 2024, on antimicrobial-resistance grounds. Whether the order was finally gazetted could not be confirmed, so the app does not recommend these and says why, rather than claiming a ban is in force. |
| 3 | **Products not registered in India at all** | Wheat leaf rust recommended prothioconazole, with a dose. Wheat crown and root rot recommended fluquinconazole and silthiofam seed treatments, with precise doses. None of the three is registered in India. They appear in overseas spray guides, which is most likely where they came from. |
| 4 | **Products registered, but not for that crop and disease** | Rice brown spot recommended mancozeb (registered on rice for blast), propiconazole and tebuconazole (registered on rice for sheath blight). Wheat leaf rust recommended tebuconazole 25.9% EC (on wheat, tebuconazole products are registered for yellow rust and powdery mildew; the 25.9% EC is a rice registration). Rice tungro recommended dinotefuran for green leafhopper (registered on rice for brown planthopper). Azoxystrobin 23% SC was recommended alone for rice blast; azoxystrobin is registered on rice only in combinations. |
| 5 | **Crown rot was biologically backwards** | v1 rated crown and root rot HIGH after heavy rain and advised improving drainage. The literature is consistent that crown-rot yield loss - the whiteheads - is triggered by moisture and heat *stress* during grain fill and is *suppressed* in wet seasons. The advice is now to irrigate on time. The v1 unit test asserted the wrong direction, so the test suite was confirming the error. |
| 6 | **Tungro is not weather-driven at all** | It moves only in its insect vector, so no weather rule can rate it. v2 returns `unknown` with the scouting threshold (2 green leafhoppers per hill in a tungro-endemic area, 5 per hill at the vegetative stage elsewhere). Loose smut is the same: by the time smutted heads show, infection happened in the previous crop. |
| 7 | **Fabricated weather inputs** | The weather client substituted 50% humidity when the current hour was missing from the hourly series - a made-up input that could produce a real-looking risk level. It now stays `None` and the risk is reported as unknown. `/recommend` had the same substitution. |
| 8 | **The wrong clock** | "The current hour" was matched using the PC's clock against timestamps in the location's time zone, so on any machine outside that zone the humidity and rain came from the wrong hour. |

Findings 5, 6, 7 and 8 were fixed and pushed on 19 December (`f85daa2`). Findings 1, 2, 3 and 4
are fixed here.

## What replaced the weather rules

v1 had one rule per pathogen *type*, evaluated on a single hour: "humidity at or above 80% and
22-32 C" meant HIGH for anything fungal. That cannot in principle represent infection. Infection
depends on how long the leaf stays **wet**, at what temperature, over days - and the hours needed
fall as it warms: rice blast needs about 12 hours of dew at 16 C but only about 8 at 27 C
(Barksdale & Jones 1965).

v2 (`recommend/risk_models.py`) walks the hourly series - 3 days past plus 3 days forecast - finds
every unbroken wet run (humidity at or above 90%, or rain), measures its length and mean
temperature, and tests it against the published requirement for that disease. Wet runs are found
across the whole series, so a long wet night is never cut in half at midnight. Bacterial blight is
modelled separately on rain, wind, warmth and humidity, because it is splashed and blown rather
than driven by leaf wetness.

A single current reading can no longer produce HIGH. It is capped at moderate and labelled a
snapshot, because one reading says nothing about duration.

`recommend/spray_window.py` adds the other half of a usable answer: the next hours in which
spraying makes sense at all - wind 3-15 km/h, Delta T 2-8, no rain due. Delta T is computed from
temperature and humidity using Stull's (2011) wet-bulb formula.

## Added after a second check (20 December)

- **State orders.** Registration is national, but Punjab, Haryana and Uttar Pradesh have stopped
  several of these products on basmati or paddy for a season because of export residue limits.
  Tricyclazole, isoprothiolane, thiamethoxam, imidacloprid and buprofezin now carry a warning to
  check this season's state order. A 2020 central draft order also proposed prohibiting tricyclazole
  and buprofezin; both were still in the 2025 registration list.
- **Low confidence.** Below 60% the product and dose are now removed from the response. Before this
  the gate said "do not apply" while the older fields still carried the dose.
- **Demo page.** `demo.html` now shows the products, spray timing, do-not-use list and sources. The
  other pages show the older fields only.

## Honesty posture

Biological thresholds are cited. The two things that are our choice - how many favourable days
make "high", and the 60%/80% confidence cut-offs - are marked `"heuristic": true` in the response
itself, not only in prose. Every response carries its source list and a step-by-step decision
trace, so any piece of advice can be explained at a review.

**Still not done, and stated as such in the response:** no risk model has been validated against
field disease-incidence records in India; the classifiers' confidence scores are uncalibrated, so
the confidence gate rests on raw softmax outputs; leaf wetness is estimated, not measured. Three of
the quantitative wet-period figures (brown spot) come from a study on wild rice, the nearest
measurements that could be found, and that is noted where they are used.

## What keeps it from regressing

- `knowledge/sources.py` holds the bibliography. Every `Product` validates its citation key on
  construction, so a typo in a reference fails immediately instead of silently producing an
  uncited dose.
- Products that failed the check are listed in the code as `DoNotUse` entries with the reason, and
  `tests/test_safety.py` fails the build if any of them reappears in a plan, if a dose exceeds the
  registered maximum, if an antibiotic shows up anywhere, or if crown rot goes back to advising
  drainage.
- The Android app's copy of the knowledge base is generated by
  `scripts/export_knowledge_base.py`, and a test fails if the checked-in copy is stale, so the
  phone and the server cannot drift apart.

## Paper impact

Section VIII-C (recommendation sourcing, reported as an open item) and the Section IX future-work
entry on citation-backed sourcing can both move to done. The audit itself is reportable: checking
against the regulatory list caught a dose error, a prohibited product class, four unregistered
pairings, three products not registered in India, and one inverted disease-weather relationship.
Remaining limitations go to Section VIII as stated above.

## Next

- Pass the full probability dict through the Android client as well as the web API.
- Fetch the hourly series on the phone too, so the offline app can use the multi-day models
  instead of the snapshot fallback.
- Validate the risk models against even one district-year of real disease-incidence data.
- Calibrate the classifiers (temperature scaling on the validation split) so the confidence gate
  rests on calibrated probabilities.
