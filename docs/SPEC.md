# Where We Eating: Build Spec

## 1. Product summary

Two features, same shape as Movie Night Picker:

1. **Your Spots.** A person's taste profile plus their location returns their 10 best nearby restaurants they haven't been to, each with a match score (0 to 10) and a one-line reason ("Because you loved Ramen Dojo and Pho 99").
2. **The Decider.** A group joins a room on their phones. The app pools everyone's taste, applies the group's hard limits (diet, budget, distance, open now), scores every nearby candidate for every person, shows 3 finalists as restaurant cards, lets people react, and picks with the "least misery" rule.

The first screen asks **"Eating alone or with people?"** Alone goes to taste setup, then Your Spots. With people asks "Hosting or joining?" Hosting opens a room where the host joins from that screen. Joining asks for a code. Remember the choice on the device.

Business framing: partner with a reservation or delivery platform (OpenTable, Resy, DoorDash). Turning a group's decision into a booking or an order is the revenue story.

## 2. What must work flawlessly in the demo

1. Aryan's Your Spots loads fast from his pre-imported Google reviews, with reasons, for West Lafayette.
2. A second person joins a room (phone or private window) and finishes taste setup in about 60 seconds.
3. Decide produces 3 finalist cards: photo, cuisine, price, rating, distance, open until, everyone's score.
4. A vegetarian in the room means no finalist fails the vegetarian filter.
5. Reactions (I'm in / Veto / Been recently) update the host screen within 2 seconds.
6. The winner screen shows directions and a menu or website link.

## 3. Repo layout

```
where-we-eating/
  CLAUDE.md
  docs/SPEC.md
  backend/
    app/
      main.py            # FastAPI app, serves frontend/dist in production
      config.py
      places.py          # Google Places (New) client, field masks, in-memory cache
      model.py           # cuisine vectors, fold-in, scoring, explanations
      categories.py      # Google place types <-> Yelp categories <-> our cuisine list
      imports/
        google_takeout.py  # Maps (your places) Reviews GeoJSON parser
        screenshots.py     # Beli/Yelp screenshot parsing with Gemini vision
      taste_setup.py     # preferences, favorites, this-or-that, mood
      decider.py         # rooms, constraints, pooling, finalists, reactions, final pick
      routes/
    scripts/
      prepare_yelp.py    # filter restaurants, build user x cuisine matrix
      train_cuisine_als.py
      evaluate.py
      build_dish_deck.py # curated dish photos for this-or-that
    artifacts/           # cuisine_vectors.npz, category maps, dish deck
    data/                # raw Yelp files (gitignored)
    tests/
  frontend/
    src/pages/ Landing, Start, TasteSetup, YourSpots, RoomHost, RoomJoin, RoomPlayer, About
  Dockerfile
```

## 4. Data

- **Yelp Open Dataset** (Aryan downloads it after accepting the terms at yelp.com/dataset). Use `business.json` and `review.json`. Keep businesses whose categories include Restaurants or Food. Print the metro areas, business count, and review count you end up with. Used only to learn taste patterns between cuisines. Never shown to users.
- **Google Places API (New)** for real restaurants near the user: Nearby Search, Text Search, Place Details, Place Photos. Free monthly caps per SKU are roughly 10,000 for Essentials, 5,000 for Pro, and 1,000 for Enterprise. Fields like rating, price level, and opening hours are higher tiers, so batch carefully. Aryan sets daily quota caps in Google Cloud so it can't bill past the free tier.
- **User imports** (section 6).
- **Dish deck:** about 120 dish photos with cuisine tags (for example "tonkotsu ramen: Japanese, noodles, rich"). Use Unsplash photos with photographer credit, stored in the repo.

## 5. The model

Restaurants are local and change by city, so the model learns **cuisines**, not individual restaurants. Then it applies that to whatever restaurants are near the user.

### Cuisine list
A curated list of about 80 cuisine and food types, for example Ramen, Pho, Thai, Sushi, Korean BBQ, Indian, Ethiopian, Mexican, Tacos, Pizza, Burgers, BBQ, Mediterranean, Vegan, Breakfast and Brunch, Bubble Tea, Desserts, Steakhouse. `categories.py` maps Yelp categories and Google place types (such as `ramen_restaurant` or `thai_restaurant`) onto this list.

### Training (Yelp, numpy/scipy)
1. For each user with at least 10 restaurant reviews and every cuisine c: value = log((count + 1) / (expected + 1)), where count = their reviews of places tagged c and expected = their tagged reviews × c's share of all tagged reviews. In plain terms: how much more often than a typical person they choose c. Confidence weight = 1 + log(1 + count). Every cell is trained, so a cuisine someone never picks counts as weak evidence against it.
2. Factorize the user x cuisine matrix with weighted ALS (k = 16 to 24). Hold out 20% of users for evaluation. Pick k and regularization on a separate validation group by hit rate at 10, taking the simplest setting within one standard error of the best.
3. Output: one vector per cuisine. Similar cuisines end up close together (Tacos near Mexican, Burgers near Hot Dogs).
4. Changed in Phase 2 (decided with Aryan): the first version used the mean of (star minus the user's average star) per cuisine. On validation users it lost badly to the "most reviewed" baseline (about 2% vs 14% hit rate at 10), predicted hidden ratings no better than guessing each person's average, and put Ramen 18th for Pho. Choice carries much more signal than rating level.

### A person's taste vector (fold-in)
Ridge regression against the cuisine vectors, using every signal they gave (section 6):
- Imported review: (their rating minus their average), applied to the restaurant's cuisines. Revisit in Phase 4: the vectors now measure choice, so a visit itself is also a positive signal.
- Favorite spot: +1.5. Spot they didn't like: -1.5.
- Cuisine chip: love +1.0, skip -1.5.
- This-or-that: the picked dish's cuisines +1.0. **The unpicked dish gets no penalty**, since not picking something isn't disliking it (lesson from the movie app).

### Scoring a restaurant for a person
- Restaurant vector = mean of its cuisine vectors.
- personal = u · v_r
- quality = Google rating shrunk toward 4.2 by review count: (n × rating + 50 × 4.2) / (n + 50)
- popularity = β × log(1 + review count). β is tuned in Phase 2 (0.6) and scaled by the Adventurous answer: "I order my usual" × 1.5, "Sometimes" × 1.0, "Always the weird thing" × 0.5. Added in Phase 2: without it the model lost to "most reviewed" on every candidate pool.
- raw = personal + 0.6 × (quality - 4.2) + popularity + mood boost (+0.3 if it matches tonight's cravings)
- Match score (0 to 10) = a fixed sigmoid calibration of raw, set during Phase 2 so typical good matches land between 7 and 9. Set on Yelp review counts; Google counts usually run higher, which raises the popularity term, so recheck the calibration on real West Lafayette candidates in Phase 4.

### Your Spots
Filters first: diet, budget, distance, open at the chosen time, not visited (from imports). Then rank, with at most 3 of the same cuisine in the 10. Reason line: the imported or favorite spot with the largest contribution ("Because you loved Ramen Dojo"), or the top cuisine ("Because you love spicy Thai").

### Evaluation (interview talking point)
On held-out Yelp users, hide 20% of their reviews, then rank all restaurants in the same metro. Report hit rate at 10 against two baselines: highest rated nearby, and most reviewed nearby. Report honestly even if a baseline is close. A hit is a hidden review rated 4 or 5 stars landing in the top 10. Also report two smaller pools: places rated 4.0+ with 30+ reviews (the Decider's filter), and the 60 most reviewed of those (like the short list Nearby Search returns).

Phase 2 result (16,459 test users, run once; `backend/artifacts/phase2_report.json`):

| Pool | Model | Most reviewed | Highest rated | Taste only |
|---|---|---|---|---|
| All restaurants in the metro | 13.6% | 12.1% | 3.1% | 0.9% |
| 4.0+ and 30+ reviews | 15.8% | 14.9% | 4.1% | 3.1% |
| 60 most reviewed of those | 40.6% | 38.5% | 35.2% | 30.8% |

The model beats both baselines, by 0.9 to 2.1 points. Popularity does most of the work on the whole-city pools; taste matters most on the short list, where every place is already popular. Ramen is 15th of 79 for Pho (its 5 nearest: Vietnamese, Hot Pot, Taiwanese, Korean BBQ, Noodles), so that check did not pass.

## 6. Getting a person's taste

One flow called **"Build your taste"** (about 1 to 2 minutes), plus import shortcuts. Each step is skippable except dietary needs.

**Step 1: Must-knows (one screen)**
- Dietary needs (hard filters): vegetarian, vegan, halal, kosher, gluten-free, none.
- Allergies: free chips (nuts, shellfish, dairy...). Shown as warnings on cards, never as filters that promise safety.
- Budget per person: $, $$, $$$, $$$$.

**Step 2: Taste chips (one screen)**
- Cuisines: tap once for love, twice for skip.
- Spice: 0 to 4 peppers.
- Adventurous: "I order my usual" / "Sometimes" / "Always the weird thing". This sets how much weight goes to new cuisines and less-reviewed places.

**Step 3: Your spots (skippable)**
- Search Google Places (Text Search with Essentials and Pro fields only) and add 3 to 5 places you love and 1 or 2 you didn't. Biased to the user's city.

**Step 4: This or that (8 pairs, "Keep going" up to 15)**
- Dish photo pairs from the dish deck, for example spicy ramen vs wood-fired pizza.
- Adaptive, three stages, as in the movie app: broad cuisines first (pairs far apart in vector space), then within the cuisines the person leans toward, then more specific or less common dishes (Ethiopian injera, Sichuan dan dan noodles). After each answer, re-fold the vector and pick the next pair. If they tap "Neither" twice, go broader. Randomize among the best few pairs.

**Import shortcuts (on the setup screen)**
- **Google Maps reviews:** the user exports "Maps (your places)" from Google Takeout and uploads the zip or the Reviews file. Parse the GeoJSON: place name, address, coordinates, Google Maps URL, star rating (1 to 5), review text, date. Match each to a Google place by name and coordinates.
- **Beli or Yelp screenshots:** the user uploads screenshots of their own ranked list. Gemini vision extracts restaurant names, scores, and city. Beli scores are out of 10, so convert to a 1 to 5 scale. Show the matched places so the user can confirm or remove any before saving.
- **Paste a list:** free text such as "Love: Ramen Dojo, Chipotle. Hate: ...", parsed with Gemini, then confirmed the same way.

**Every session: tonight's mood (one screen, optional)**
Cravings chips (comfort food, something light, spicy, sweet, healthy), how hungry, dine-in or takeout, and when.

**After a meal:** the next visit asks "How was [place]?" (1 to 5). It updates the taste vector and the not-visited list.

## 7. The Decider

### Rooms
- Host creates a room: 4-letter code, QR code for `/r/CODE`, "Copy invite link", and "Join from this screen".
- Host settings: where (current location or an address), when (now or a time), how far (walk 15 min / drive 10 min / drive 20 min), dine-in or takeout.
- Guests on phones get a shorter setup: must-knows, taste chips, and 6 pairs.
- State in memory keyed by room code, with a JSON snapshot to disk. Clients poll every 1.5 seconds.

### Group limits (hard)
- Diet: the union of everyone's needs (any vegetarian means every finalist must serve vegetarian food).
- Budget: the lowest budget in the room.
- Distance, open at the chosen time, and dine-in or takeout support.
- Places anyone has been to recently are removed unless the host turns on "Repeats OK".

### Picking finalists
1. Candidates: Nearby Search around the room location, using the cuisine types that score best across the group (at most 3 searches per Decide, to protect the quota), keeping places rated 4.0 or higher with at least 30 reviews.
2. Apply the group limits.
3. Score every candidate for every person.
4. **Least misery:** rank by the lowest score in the group, tie-break by the average. At most one finalist per cuisine.
5. The top 3 become finalists.

### Reactions and final pick
- **I'm in:** +0.5 to that person's score for that place.
- **Veto:** removes it. One veto per person.
- **Been recently:** removes it unless "Repeats OK" is on.
- If all 3 are removed, show the next 3.
- "Lock it in" shows the winner: photo, directions link, menu or website, phone, open until, and a line saying whether averaging would have picked something else.

### Required unit tests
| Place | A | B | C |
|---|---|---|---|
| Spicy Thai Kitchen | 9.5 | 8.0 | 4.6 |
| Corner Bistro | 7.7 | 7.3 | 7.1 |
| Taco Lab | 8.6 | 6.0 | 7.9 |

- Least misery picks Corner Bistro (lowest 7.1 beats 6.0 and 4.6).
- If A vetoes Corner Bistro, least misery picks Taco Lab.
- If C is vegetarian and Taco Lab has no vegetarian options, Taco Lab can never be a finalist.
- With budgets $$, $$$, and $, nothing above $ can be a finalist.
- A person who loves Ramen and Pho and skips Burgers gets mostly Japanese, Vietnamese, and other noodle and soup cuisines in Your Spots, and no burger places.

## 8. Restaurant cards
- Photo (Place Photos), name, cuisines, price level, Google rating and review count, distance and travel time, open until.
- Short description (editorial summary if available).
- Links: directions (Google Maps URL), website or menu, phone.
- Everyone's match scores with the lowest highlighted, and the reason line.
- Allergy warning when anyone listed allergies: "Check with the restaurant about allergies."
- "Google Maps" attribution on every card.

## 9. Frontend and design
- Use the frontend-design and apple-design skills.
- **Mood:** warm and late-night, the feel of a good restaurant after dark. Dark warm background, one appetizing accent color (for example saffron or chili red), with food photos carrying the color.
- **Type:** a characterful display face for headings and a clean mono or grotesk for scores.
- Phone screens first: big tap targets, one decision per screen, one-handed.
- Host screen built for screen sharing: large type, high contrast.
- Pages: Landing ("Eating alone or with people?"), Taste setup, Your Spots, Room host, Room join, Room player, About (Google Maps attribution, Yelp Open Dataset credit, Unsplash credits, known limits).

## 10. Deployment
- One service: FastAPI serves the built frontend. One Dockerfile builds both.
- Host on Render (same as Movie Night Picker). Set secrets there.
- `/demo` route: creates a West Lafayette room with Aryan already joined from his saved profile, and saves that profile to the browser that opens it.
- Before a demo: open the site 10 minutes early so the server is awake.

## 11. Phases and acceptance checks

| Phase | Build | Done when |
|---|---|---|
| 0 | Repo, venv, `.env`, Places client with field masks | A script prints 5 restaurants near Purdue with name, types, rating, price level, and which SKU each call used |
| 1 | Yelp prep, cuisine list, category maps | Prints metros, restaurant and review counts; at least 90% of restaurant reviews map to one or more cuisines |
| 2 | Cuisine ALS, fold-in, evaluation | Ramen is among Pho's 5 nearest cuisines; hit rate at 10 beats both baselines on held-out users |
| 3 | Imports (Takeout, screenshots, paste) | Aryan's Takeout file imports with a match rate printed; a Beli screenshot returns confirmable matches |
| 4 | Build your taste flow API | All four steps return a sensible Your Spots for West Lafayette; filter tests pass |
| 5 | Restaurant cards | Cards return photo, price, hours, links, attribution; quota use per card is logged |
| 6 | Decider | All section 7 tests pass; a 2-browser manual test completes a room end to end |
| 7 | Frontend | Full flow works on a phone and a laptop; Lighthouse performance at least 80 on the landing page |
| 8 | Docker, deploy, `/demo`, `docs/DEMO.md` | A phone on cellular data joins a room on the public URL and finishes a decision |

## 12. Out of scope for v1
Accounts and logins (names only), reservations or ordering inside the app, delivery menus, dish-level recommendations inside a restaurant, native apps, and cities without Google Places coverage.
