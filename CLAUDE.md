# Where We Eating (working name)

Read `docs/SPEC.md` at the start of each new phase. It has every design decision, the formulas, and the acceptance checks. Work one phase at a time, pass that phase's checks, then commit.

## Context
- Owner: Aryan. Development runs in a Claude Code cloud session (Linux): run commands in this session's environment. Aryan's own computer is a Windows laptop with PowerShell in VS Code, so give PowerShell commands only for anything he runs on his own computer.
- Purpose: portfolio project and live demo. It's the food version of Movie Night Picker: help one person or a group decide where to eat. Reliability matters more than extra features.
- Build everything end to end. Aryan only supplies API keys, his own review data (Google Takeout and Beli screenshots), and account sign-ups.
- Demo location: West Lafayette, IN (Purdue).

## Stack
- `backend/`: Python 3.11+, FastAPI, uvicorn, numpy, scipy, pandas, httpx, python-dotenv, pytest
- `frontend/`: Vite + React + TypeScript + Tailwind, shadcn CLI (Aceternity UI, Magic UI, React Bits, Motion Primitives), motion, GSAP + Lenis on the landing page only, qrcode
- Data: Yelp Open Dataset (for learning which cuisines go together), Google Places API (New) for live restaurants, user uploads (Google Takeout reviews, Beli screenshots)

## Rules
- Secrets live in `backend/.env` (`GOOGLE_PLACES_KEY`, `GEMINI_API_KEY`). Never commit `.env`. Never send keys to the frontend; the backend proxies every Google and Gemini call.
- Google Places: always send a field mask and request only the fields the feature needs, since fields decide the billing tier. Only store place IDs long term (and coordinates for at most 30 days). Keep other Places data in memory for the room or session only. Show "Google Maps" attribution wherever Places data appears.
- Never use Beli's private API, the unofficial beli-client, or any scraping of Beli, Yelp, or Google. Only use files the user uploads and official APIs.
- Yelp Open Dataset is for non-commercial learning use. Credit it on the About page. Never show Yelp reviews or Yelp business data to users.
- Dietary restrictions are hard filters and are never broken. Allergies are shown as a warning ("Check with the restaurant"), never as a guarantee of safety.
- Frontend design: follow the frontend-design skill and the apple-design skill. No Inter, Roboto, or Arial. No purple gradients. No emoji as icons. One 3D scene maximum. Respect reduced motion.
- UI copy: plain language, no em dashes.
- Write tests for the taste math, the filters, and the Decider before wiring the UI.
