---
name: pick-textures
description: Select a few texture dumps from a PCSX2 game by description (for example "the character pictures on the selection screen") and copy them into a folder, ready for web_edit.py. Use when the user wants to choose, find or collect textures from a game's dumps, or to prepare a custom-texture batch.
---

# Pick textures from a game's dumps

Dumps live in `~/.config/PCSX2/textures/<SERIAL>/dumps/<name>.png` (thousands per game, nothing says what each one
is). The job is to find the ones that match the user's description by looking at them, and copy only those into a
folder. The helper `.claude/skills/pick-textures/sheet.py` does the looking; the judgement is yours.

All commands: `.venv/bin/python .claude/skills/pick-textures/sheet.py GAME <command>`. GAME is a serial or part of the
title (`naruto`); with an ambiguous name it lists the candidates. Pictures are PNG files you can open with the Read tool.

## Steps

1. **Pin down the request.** Game, what the textures show, roughly how many, and where the folder should go (default
   `~/custom-in/<serial>-<topic>/`). Ask only what you can't infer. If the description is vague ("the nice ones"),
   ask what to look for.

2. **Narrow by size.** Run `sizes`. Game assets of one kind tend to share a size: portraits and cards are often one or
   two sizes, HUD icons another. Don't open every size. Pick the 2-3 likeliest from the description, and look at one
   sheet of each to see what lives there before committing to one.

3. **Look at sheets.** `sheet --size WxH [--size ...] [--aspect W:H] [--opaque] --page N` writes a numbered contact
   sheet (about 60 dumps per page, with each one's size) and prints its path. Read the PNG and note the numbers that
   match. Transparent areas show as grey. Page through the whole filtered list when the user wants *all* of a kind;
   when they want "a few", stop once you have enough good ones. Say which pages you didn't look at.
   - Keep the list stable: the numbers are positions in the whole filtered list, so the same filters give the same
     numbers on every page. Changing a filter renumbers everything and replaces the remembered list, so pick before
     you change filters.
   - Dumps are as PCSX2 saved them. Many are stored upside down, which is normal (the game flips them), so don't
     reject a picture for that.
   - Similar-looking dumps are common (the same character in several states). Pick what the description says, and
     mention near-duplicates you left out.

4. **Copy.** `pick NUMBERS --to DIR`, with numbers like `2 13-14 16` (ranges allowed). It copies the files under their
   own names, which is what `web_edit.py` and `import_custom.py` need: never rename them.

5. **Report.** Say how many were copied, to where, what size and kind they are, and what you left out and why. Show the
   chosen ones in a quick contact sheet if the user might want to check (re-run `sheet` with the same filters).

## Then

The user's next steps are in the README ("Hand-made textures"): `web_edit.py DIR "prompt" --out OUT` edits them in a web
app, `import_custom.py OUT` turns them into replacements. Offer to run the first one, but do not start it unasked: it
opens a browser and uses the user's Google account, and free accounts have a daily image limit, so suggest `--limit 2`
to try a prompt first.

## Gotchas

- Text textures (menus with words) are poor candidates for editing: the editor rewrites the letters.
- Tiling and transparent textures can come back different; flag them if the user picks some.
- `--opaque` reads every picture in the filter, so use it after `--size` and not on the whole game.
- If `sizes` shows nothing like the request, the textures may be built from tiles of a smaller size, or the game's
  dumps may not include that screen yet: say so rather than picking weak matches.
