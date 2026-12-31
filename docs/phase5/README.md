# Sam and weekly meal tracking

The screenshots use a local production build and synthetic accounts.

[Patient dashboard](dashboard.webp) · [Mobile companion](sam-390.webp) · [Desktop companion](sam-1360.webp) · [Dark theme](sam-dark.webp) · [Weekly tracker](tracking.webp)

## Using Sam

- Open Sam from the pulse button in the patient dashboard header. On a phone, use **More** in the bottom bar to open the full menu.
- Select **Talk to AI** for text chat. Use the minus button to minimize, the expand button for more space, or the back arrow to return to the actions. Escape and a downward swipe on the header also minimize the panel.
- The close button clears the panel session. Opening the full AI Chat or Personal Diet workspace also ends that session. These actions do not delete records already saved by other tools.
- Use **Explain my report** to open Lab Scanner and **View my medications** to open Prescriptions. **Book a doctor** opens Appointments. The shortcut sends no booking request.

## Using the weekly menu

Choose **Plan my meals** and review the existing three-step profile. The planner pauses for unsupported restrictions. Log individual entries, mark favorite dishes and record cups of water separately for each day. Logged entries stay fixed during swaps. Uncheck an entry to swap it again.

The grocery checklist combines identical prepared components in matching units. Select one to eight servings per meal to scale the list, check supplies on hand and download a text copy. Amounts describe the prepared menu. Recipes are needed to determine raw shopping weights.

Logs, favorites and checkmarks are temporary and clear when the plan closes. The update adds no health data storage, paid services or database migrations. It uses the existing assistant and its available data sources. Voice, food image recognition, persistent logs and clinician approval of menus are outside this release. Calories and nutrient totals require verified recipe weights and nutrition data.

## Verification

Use disposable accounts with the existing care test harness. The companion checks in `frontend/tests/care-browser.mjs` exercise patient-only visibility, the six actions, expansion, minimizing and resuming a chat, independent daily logs, favorites and a grocery download. Run `node --test frontend/tests/weekly-diet.mjs` for planner and shopping-list tests.
