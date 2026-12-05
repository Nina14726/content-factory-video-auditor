# Примеры связки «видео → промпт → метка»

Пять записей из `dataset/manifest_labeled_v1.parquet` и `dataset/gemini_issues_v1.parquet`. Видеофайлы в пакет **не входят** и не перераспространяются: для каждого ролика указан публичный URL источника или пометка, как его получить по id. Spotlight и Goku приведены только по идентификатору (для Goku дополнительно дана публичная ссылка автора, без файла).

| clip_id | Источник | Генератор | split | Промпт (кратко) | Замечания Gemini (таймкоды) |
|---|---|---|---|---|---|
| `avgen_Kling_2.6__musical_instrument_tutorial__Piano_ Simple Melody 'C E G E C'` | AVGen-Bench | Kling 2.6 | `train` | A top-down piano tutorial shot with a steady tempo. The right hand plays a simple five-note melody one note at a time: C4, E4, G4, E4, C4. Each note is clearly articulated and aligned to finger contact, with no chords and no pedal. | 0–10 с: script_mismatch/prompt_element_missing |
| `SD2_01838` | Goku-Seedance2 | Seedance 2.0 | `val` | "A cat spinning and signing oiiaoiia version of feel good inc on a floating island." | 10–14 с: visual_defect/blur_distortion |
| `spot_sid_009_veo3` | Spotlight | Veo 3 | `test_external_spotlight` | A cat knocks a plant off a windowsill, and then runs away. | 4.5–5.2 с: visual_defect/object_continuity |
| `gold_v4_wan` | own_turn_around («Обернись») | Wan 3.0 | `dev_gold_turn_around` | Create a 30-second vertical 9:16 live-action winter short film, "Turn Around." An intimate father–daughter reunion told through objects, glances and camera position. Natural acting, realistic physics. Warm apartment light, cold blue dayligh … (полный текст ниже) | 0.8–1.8 с: visual_defect/object_continuity<br>17–18.5 с: script_mismatch/prompt_element_wrong |
| `vf2_000763_r` | VideoFeedback2 | kling (VF2) | `test_heldout_generator` | A gardener planting flowers in a freshly tilled bed, with the words 'Nurture Nature, Watch It Grow' appearing as the flowers bloom.. | 0–5 с: script_mismatch/prompt_element_missing<br>0–5 с: script_mismatch/prompt_element_missing |

Ниже — полные промпты и формулировки замечаний.

## avgen_Kling_2.6__musical_instrument_tutorial__Piano_ Simple Melody 'C E G E C'

- **Источник:** AVGen-Bench, генератор Kling 2.6, 10,0 с, 1920×1080, 16:9, сплит `train`.
- **Видео:** Видео в пакет не входит. Источник (MIT): https://huggingface.co/datasets/microsoft/AVGen-Bench — ролик категории musical_instrument_tutorial, модель Kling_2.6, промпт «Piano: Simple Melody 'C E G E C'».
- **Зачем в примере:** Современный горизонтальный пул со звуком; метка только Gemini.

**Промпт**

```
A top-down piano tutorial shot with a steady tempo. The right hand plays a simple five-note melody one note at a time: C4, E4, G4, E4, C4. Each note is clearly articulated and aligned to finger contact, with no chords and no pedal.
```

**Замечания Gemini**

1. **0–10 с** — `script_mismatch` / `prompt_element_missing` (story_breaking, уверенность 0.88).
   Наблюдаемый факт: Hand remains largely static without articulating individual key strikes for the specified melody.
   Пояснение: Prompt required visible one-by-one execution of a five-note sequence.

## SD2_01838

- **Источник:** Goku-Seedance2, генератор Seedance 2.0, 30,4 с, 720×1280, 9:16, сплит `val`.
- **Видео:** Видеофайл не перераспространяется (скрейп публикаций, права у авторов). Публикация автора: https://x.com/spinningsensei/status/2021602487195562068 . В манифесте — только id и эта ссылка (`goku_source_url`).
- **Зачем в примере:** Главный вертикальный источник; метка только Gemini, первый проход.

**Промпт**

```
"A cat spinning and signing oiiaoiia version of feel good inc on a floating island."
```

**Замечания Gemini**

1. **10–14 с** — `visual_defect` / `blur_distortion` (minor, уверенность 0.72).
   Наблюдаемый факт: Motion blur slightly smears the cat model during rapid spin cycles.
   Пояснение: High angular velocity causes minor artifacting on the guitar model.

## spot_sid_009_veo3

- **Источник:** Spotlight, генератор Veo 3, 8,0 с, 1280×720, 16:9, сплит `test_external_spotlight`.
- **Видео:** Видеофайл не перераспространяется (CC BY-NC 4.0). В пакете только id. Ролик `sid_009`, генератор Veo 3, набор https://huggingface.co/datasets/UBC-ViL/Spotlight-VideoGen-Errors .
- **Зачем в примере:** Внешний финальный тест с человеческими таймкодами; здесь показана только метка Gemini (человеческие ошибки — `dataset/spotlight_errors.csv`).

**Промпт**

```
A cat knocks a plant off a windowsill, and then runs away.
```

**Замечания Gemini**

1. **4.5–5.2 с** — `visual_defect` / `object_continuity` (story_breaking, уверенность 0.95).
   Наблюдаемый факт: The tipped flower pot vanishes entirely from the window ledge between cuts.
   Пояснение: Breaks physical continuity and fails to show the plant falling off as prompted.

## gold_v4_wan

- **Источник:** own_turn_around («Обернись»), генератор Wan 3.0, 30,0 с, 480×854, 9:16, сплит `dev_gold_turn_around`.
- **Видео:** Собственный dev-ролик. Видеофайл в пакет не входит (путь в манифесте: `videos/gold/turn_around_v4_wan30.mp4`). Человеческий эталон ошибок — `dataset/gold_errors.csv` / `gold_errors_atomic.csv`.
- **Зачем в примере:** Dev-контроль формата и отладочная проверка вертикального видео, не финальный тест.

**Промпт**

```
Create a 30-second vertical 9:16 live-action winter short film, "Turn Around." An intimate father–daughter reunion told through objects, glances and camera position. Natural acting, realistic physics. Warm apartment light, cold blue daylight on an outdoor metro platform. Told in simple clean cuts between static or gently moving shots, no complex camera moves. No dialogue or captions; the only readable marks are the hand-drawn clock and date on the back of the photograph and the number 29 on the wall calendar. Generate natural synchronized sound effects.

References: @image1 is the daughter (adult woman, dark bob). @image2 is the father (grey-haired older man, navy pea coat, green sweater). @image3 is the train passenger (brick-red knit cap, dark coat, seen only from behind). @image4 is the props sheet, three objects top to bottom: the old family photograph (front) with its bottom-right corner torn away; the back side of the same photograph with "11:00", a heart, a small hand-drawn clock and "Nov 29" in blue ballpoint, torn corner at the bottom-left; and the missing corner piece (green snowy bench). @image5 is the same station clock on the platform today, reading 11:15. Keep every person, the photograph, its back, the corner piece and the clock consistent with their references.

The daughter (@image1) wears the same charcoal wool coat, already buttoned on at home, open at the neck over a mustard-yellow ribbed sweater, in both locations.

0–5 s | Cuts. Shot A, medium, static: the daughter sits on a low bench by the front door in her coat, lacing her boot, a burgundy travel mug in her other hand. The mug slips from her fingers by accident; her eyes go wide in fright, then she winces, annoyed at herself. Cut. Shot B, floor level: the closed mug hits the floor with a loud metal clang and rolls under the bench. Cut. Shot C, camera on the floor UNDER the bench, looking out from the dark wall side toward the room: in the dusty foreground lies an old cream envelope, grey with dust, clearly fallen from the door mail slot long ago and never noticed; the mug rolls in and stops beside it. Beyond, in soft focus, the daughter kneels and lowers her face to the floor to look under the bench; her hand reaches in toward the mug, stops, and takes the envelope instead. Sound: quiet room tone, loud clang, mug rolling, her startled gasp and annoyed exhale, dry paper rustle.
5–11 s | Slow, quiet, nostalgic pace, no fast moves. Cut to over her shoulder, close, she kneels on the floor. She pulls out the photograph @image4 and holds it still for a long moment: a little girl laughing on the shoulders of a young father in a brick-red knit cap, under a round station clock; the bottom-right corner is clearly torn away. Close-up of her face: her eyes soften, a faint trembling smile, eyes glistening with memory. She slowly, gently turns the photo over: now the torn corner is at the bottom-left, mirrored; on the back of the photograph, in clearly readable blue ballpoint, exactly as the back side in @image4: "11:00", a heart, a small hand-drawn clock and "Nov 29". Her eyes jump to a paper wall calendar by the door, today's square "29" circled: it is today. Big close-up of her face: realization, breath catches, tears rising. She flips the photo back to the front. Smooth, slow, steady push in on the clock in the photo, no jerks or speed ramps, until it fills the frame; then a soft dissolve to the same clock face @image5 today, same size and position: hour hand just past 11, minute hand pointing exactly at 3, it reads 11:15, she is late. Cut to a wide shot of the snowy platform.
11–16 s | Wide, under the clock @image5: the daughter sprints in holding the photograph. A train beside her is pulling away. Handheld tracking shot sideways at running speed, close to her shoulder, so she and the train windows share the frame. The passenger @image3 is already visible in the train window from the first frame of this shot, never popping in: he sits with his back to her: only the back of his brick-red knit cap and dark collar are visible. Her eyes flick from the photo to that window and she pushes harder to keep pace. The train accelerates and the window pulls ahead out of frame. Sound: boots on snow, heavy breath, train wheels.
16–22 s | Cut. Static low shot behind her as she stops; her footsteps stop at the same moment she does. The last carriage whips out of frame, leaving empty snowy tracks. Hold one quiet beat, a slight push in on her back. She lowers her eyes to the photograph. The train sound fades away. Then, close behind her, a soft rustle of paper. Her head lifts.
22–30 s | Tight over her right shoulder on the torn photograph @image4. An older man's hand enters from behind holding the small corner piece from @image4, clearly showing the printed green snowy bench (a photo fragment, not blank or white paper), and fits it into the torn bottom-right corner: the snowy green bench lines up and the photo is complete. She turns her head and then her body to the right, toward the hand, in one natural motion. Cut to a front two-shot revealing her father @image2 standing beside her, bareheaded, grey hair. Her face recognizes him. He smiles first. She leans her forehead against his shoulder. Cut to a final wide shot, the station clock @image5 above them, hands at 11:15 or slightly later, never earlier.

Continuity: one old dusty cream envelope, under the bench, never on top of the doormat; the station clock always reads 11:15 or a little later, never 11:50 or noon; the photograph keeps the same torn bottom-right corner until the piece is fitted at 22–30 s. The burgundy mug stays at home. The red-capped passenger stays aboard the departing train and never turns his face to camera; only one red-capped passenger exists. The father is not visible, not even his silhouette or hand, until 22 s.
```

**Замечания Gemini**

1. **0.8–1.8 с** — `visual_defect` / `object_continuity` (visual, уверенность 0.92).
   Наблюдаемый факт: A second burgundy travel mug appears in the right hand while one drops.
   Пояснение: Object duplication breaks physical realism and visual continuity.
2. **17–18.5 с** — `script_mismatch` / `prompt_element_wrong` (minor, уверенность 0.83).
   Наблюдаемый факт: Passenger in red knit cap inside the train shows a three-quarter profile face.
   Пояснение: Prompt instructed the red-capped passenger be seen strictly from behind.

## vf2_000763_r

- **Источник:** VideoFeedback2, генератор kling (VF2), 5,0 с, 1280×720, 16:9, сплит `test_heldout_generator`.
- **Видео:** Видео в пакет не входит. Источник (Apache-2.0): https://huggingface.co/datasets/TIGER-Lab/VideoFeedback2 , файл в архивах источника `000763_r`.
- **Зачем в примере:** Held-out генератор внутри VF2: код `kling` из train VF2 исключён. Это перенос внутри данного источника, не «модель никогда не видела Kling».

**Промпт**

```
A gardener planting flowers in a freshly tilled bed, with the words 'Nurture Nature, Watch It Grow' appearing as the flowers bloom..
```

**Замечания Gemini**

1. **0–5 с** — `script_mismatch` / `prompt_element_missing` (story_breaking, уверенность 0.78).
   Наблюдаемый факт: No on-screen typography appears during the clip.
   Пояснение: The prompt explicitly requested 'Nurture Nature, Watch It Grow' to appear.
2. **0–5 с** — `script_mismatch` / `prompt_element_missing` (visual, уверенность 0.72).
   Наблюдаемый факт: Flowers are already fully opened rather than blooming dynamically.
   Пояснение: The prompt specified flowers blooming during the action.

Поля манифеста для тех же id: `clip_id`, `source`, `generator_model`, `prompt`, `split`, `duration_s`, `width`, `height`, `has_audio`, `has_gemini_label`. Таймкоды замечаний — в `dataset/gemini_issues_v1.csv` (колонки `start_s`, `end_s`, `category`, `subcategory`, `severity`, `observed_fact`, `explanation`, `confidence`).
