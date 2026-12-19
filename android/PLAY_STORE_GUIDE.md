# CropGuard AI — build and publish guide

The app runs the project's own models on the phone (ONNX, exported from the PyTorch
checkpoints with unchanged weights). Photos never leave the phone; only rounded
coordinates go to Open-Meteo for weather.

- Package name: `com.soumiljain.cropguard` (permanent once uploaded)
- Version: 1.0.0 (versionCode 1), minSdk 26 (Android 8.0), targetSdk 35
- Models in `app/src/main/assets/models/`:
  - `crop.onnx` (router)
  - `rice.onnx`, `wheat.onnx` (disease)
  - `wheat_stage.onnx`
  - Total about 61 MB.
- Rice stage uses the lesion-area rule from `inference.py` (ported to `ml/RiceSeverity.kt`).
- Check done before shipping: on 28 test images, the on-device pipeline gives the same crop and
  disease as the FastAPI server on all 28. The largest confidence difference is 0.4 points.

## 1. Build and test on your phone

1. Install **Android Studio** (latest), then open this folder (`android`).
   - Let Gradle sync. The first sync downloads dependencies, so you need internet.
2. On your phone, turn on Developer options and USB debugging. Plug it in.
3. Press **Run ▶**, then try one rice and one wheat photo, with and without location.

To share a test APK without the Play Store, use **Build → Build App Bundle(s) / APK(s) → Build APK(s)**.

## 2. Create your upload key (once — keep it safe forever)

**Build → Generate Signed App Bundle / APK → Android App Bundle → Create new…**

- Key store path: `android/cropguard-upload.jks`
- Alias: `cropguard`
- Choose strong passwords and write them down. If you lose this key, you need Google's key-reset process.
- Then copy `keystore.properties.example` to `keystore.properties` and fill in the same values.

Never share, upload or commit the `.jks` file or `keystore.properties`.

## 3. Build the release bundle

**Build → Generate Signed App Bundle / APK → Android App Bundle → release.**

The output is `app/release/app-release.aab` (about 65 MB, under Play's 200 MB limit).

## 4. Google Play Console

1. Create a developer account at play.google.com/console.
   - Fee: one-time **USD 25**. It also needs ID verification.
2. **Important for new personal accounts:** Google requires a **closed test with at least
   12 testers for 14 continuous days** before you can publish to Production.
   - Start this early: classmates and family with Android phones count.
3. Create the app:
   - Name: CropGuard AI
   - Default language: English (India)
   - App, Free
4. Upload `app-release.aab` to **Testing → Closed testing**. Add testers' Gmail addresses.
5. Fill in the **App content** forms. The answers are in `store/` (next to this project):
   - Privacy policy URL: host `privacy_policy.html` (GitHub Pages is free) and paste the link.
   - Data safety: use the answers in `store_listing.md`.
   - Content rating: fill in the questionnaire. The app has no violence, gambling, user-generated content or ads, so it comes out rated for everyone.
   - Target audience: 18+. Ads: No.
6. **Store listing:** text from `store_listing.md`, plus these images:
   - `play_icon_512.png`
   - `feature_graphic_1024x500.png`
   - 2–8 phone screenshots that you take from the running app
7. After 14 days of closed testing: **Production → Create release → Send for review.**

## Free alternatives (no USD 25)

- **Direct APK:** share the signed APK by WhatsApp or Drive, or put it on a GitHub Release. Users allow "install unknown apps".
- **Amazon Appstore** and **Samsung Galaxy Store:** both are free developer accounts.
- **F-Droid:** free, but the source code must be open.

## Updating later

Raise `versionCode` (2, 3, …) and `versionName` in `app/build.gradle.kts`, rebuild the
signed `.aab`, and upload it as a new release.
