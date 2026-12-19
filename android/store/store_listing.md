# CropGuard AI — Play Store listing and form answers

## Store listing

**App name (max 30):** CropGuard AI

**Short description (max 80):** Diagnose rice & wheat leaf diseases, their stage and treatment — offline.

**Full description:**

CropGuard AI helps farmers and agriculture students act on crop disease from a single photo.

Take or choose a photo of a rice or wheat leaf. The app shows four things:
• **Which crop and which disease:** rice Bacterial Blight, Blast, Brown Spot, Tungro or Healthy; wheat Crown & Root Rot, Leaf Rust, Loose Smut or Healthy.
• **How advanced it is:** an early, mid or late severity stage.
• **Today's weather risk** where you are (optional).
• **What to do at that stage:** the action, chemical, dosage, timing and field practices.

Some diseases have no spray that works, and CropGuard AI says so. Tungro needs leafhopper control. Loose smut and crown & root rot need seed treatment before the next sowing.

**Private and offline:** the analysis runs entirely on your phone, and your photos are never uploaded. Internet is only used for weather.

**Built as a final-year project:** this app was built at the Department of Computer Science and Engineering, PES University, Bengaluru.
- Rice model: 95.7% test accuracy.
- Wheat model: about 91% test accuracy.

**Important:** CropGuard AI is a decision-support tool and can be wrong. Confirm diagnoses and treatments with a local agricultural officer, and always follow product labels.

**Category:** Education (or Tools)  **Tags:** agriculture, farming, plant disease
**Contact email:** [your email]  **Privacy policy URL:** [link to hosted privacy_policy.html]

## Data safety form

- **Does your app collect or share any of the required user data types?** Yes, approximate location only. Play counts any data sent off the phone as "collected", and the weather request sends rounded coordinates.
- Declare **Location → Approximate location** with these answers:
  - Collected: Yes. Shared: No (Open-Meteo acts as a service provider).
  - Processed ephemerally: Yes. Required or optional: Optional.
  - Purpose: App functionality.
- **Photos:** do not declare them. They are processed on the device only and never transmitted, so they are not "collected".
- **Is all user data encrypted in transit?** Yes (HTTPS).
- **Can users request data deletion?** Nothing is stored. Uninstalling removes the local weather cache.

## Permissions to justify if asked

- **CAMERA:** take the leaf photo.
- **ACCESS_COARSE_LOCATION:** local weather for disease-risk advice. Optional.
- **INTERNET:** weather request only.

## Screenshots to take (phone, portrait)

1. The home screen.
2. A rice result, scrolled to show the disease and stage.
3. The treatment card for the same result.
4. A wheat Loose Smut result showing the "no foliar treatment" advice.
5. The weather and risk card.
