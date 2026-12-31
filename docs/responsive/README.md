# Med-Predict responsive layout review

These local Chrome captures use disposable accounts and simulated records. Counts vary between runs. Click an image to inspect the full layout.

## Symptom check at 320 px

Before | After
--- | ---
![Symptom check at 320 px before](patient-symptomcheck-320-before.webp) | ![Symptom check at 320 px after](patient-symptomcheck-320-after.webp)

## AI Chat at 320 px

Before | After
--- | ---
![AI Chat at 320 px before](patient-aichat-320-before.webp) | ![AI Chat at 320 px after](patient-aichat-320-after.webp)

## Patient records at 320 px

Before | After
--- | ---
![Patient records at 320 px before](admin-patients-320-before.webp) | ![Patient records at 320 px after](admin-patients-320-after.webp)

## Admin dashboard at 1024 px

Before | After
--- | ---
![Admin dashboard at 1024 px before](admin-1024-before.webp) | ![Admin dashboard at 1024 px after](admin-1024-after.webp)

## Patient dashboard at 1366 px

Before | After
--- | ---
![Patient dashboard at 1366 px before](patient-1366-before.webp) | ![Patient dashboard at 1366 px after](patient-1366-after.webp)

## Interaction changes

- Open Sam from the blue pulse button in the patient header. The header stays visible while scrolling except on very short screens. On phones, More opens the full navigation.
- The AI Chat input follows the replies and suggestions. It scrolls with the conversation. Long conversations may require scrolling to the end to send another message.
- Admin exports and search move below the title on smaller screens. At 800 px and below, each record groups its labeled fields and actions vertically.
- The weekly meal grid follows the width of its panel. On narrow screens the day buttons wrap into two rows.
- The homepage uses native scrolling. Section reveals are shorter and respect reduced motion. The demo booking dialog supports Escape and scrolls within short viewports.

## Verification

The responsive check in [frontend/tests/responsive.mjs](../../frontend/tests/responsive.mjs) runs through the disposable care test suite with CARE_RESPONSIVE=1. CARE_AXE=1 adds automated accessibility checks. The suite checks the document width independently of scrollable tables and markers clipped by their maps.

- 16 viewport sizes from 320 × 568 to 2560 × 1440 across home, patient and doctor sign-in and registration, and all three dashboard entry screens.
- Light and dark accessibility scans at desktop width on pages offering both themes. The home page uses its light theme.
- Additional width checks on home, password recovery, reset, activation and prescription verification at 20 widths. Dashboard tabs were also reviewed at 320, 768 and 1280 px.
- These checks use Chrome emulation. Physical keyboards, touch behavior on iOS and Android, Safari rendering and frame rates on low-end hardware still need device testing.
