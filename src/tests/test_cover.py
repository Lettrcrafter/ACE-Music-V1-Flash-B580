"""A given score (a cover): option checks, the score's header in the plan's spelling, plan edits."""

import unittest

from acemusic.lm import contract
from acemusic.options import score_metas, validate_options

SCORE = """X:1
T:
M:4/4
L:1/16
Q:1/4=120
V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
V: Ins clef=treble name="Ins Melody" snm="Inst."
K:Bb
% verse
V: Vocal
"Bb"B2c2c2c2c4E2F2-|"Eb"F2d4d6z4|
V: Ins
Z|z12z2d2|
"""


class CoverTest(unittest.TestCase):
    def test_score_header_in_plan_spelling(self):
        self.assertEqual(score_metas(SCORE), {"keyscale": "B♭ major", "timesignature": "4", "bpm": 120})
        self.assertEqual(
            score_metas("M:6/8\nQ:3/8=60\nK:F#m\n"), {"keyscale": "F# minor", "timesignature": "6", "bpm": 90}
        )
        self.assertEqual(score_metas("K:Ddor\n"), {})

    def test_score_option(self):
        options = validate_options({"caption": "folk", "score": SCORE, "abc": False})
        self.assertTrue(options["abc"])
        self.assertTrue(options["score"].endswith("z2d2|"))
        self.assertEqual(options["keyscale"], "B♭ major")
        # Values the request gives itself win over the score's header.
        options = validate_options({"caption": "folk", "score": SCORE, "bpm": 96})
        self.assertEqual(options["bpm"], 96.0)
        with self.assertRaises(ValueError):
            validate_options({"caption": "folk", "score": "X:1\nT:\n"})

    def test_vocal_octave_shift(self):
        from acemusic.cover.transpose import shift_vocal, vocal_voice

        self.assertEqual(vocal_voice(SCORE), "Vocal")
        up = shift_vocal(SCORE, 1)
        # The vocal line moves up an octave; chord names, header and the other voice stay.
        self.assertIn('V: Vocal\n"Bb"b2c\'2c\'2c\'2c\'4e2f2-|"Eb"f2d\'4d\'6z4|\nV: Ins\nZ|z12z2d2|', up)
        self.assertEqual(up.split("% verse")[0], SCORE.split("% verse")[0])
        self.assertEqual(shift_vocal(up, -1), SCORE)
        down = shift_vocal("X:1\nL:1/8\nK:C\n^C,=D_E [CEG]c' {g}a z2|\n", -1)
        self.assertEqual(down, "X:1\nL:1/8\nK:C\n^C,,=D,_E, [C,E,G,]c {G}A z2|\n")
        # Inline fields, decorations and comments keep their letters.
        self.assertEqual(shift_vocal("K:C\n[K:G]!trill!B c % Bb\n", 1), "K:C\n[K:G]!trill!b c' % Bb\n")
        # Notes before the first V: line of the body belong to the first declared voice.
        two = 'V:1 name="Vocal"\nV:2 name="Inst"\nK:C\nC D|\nV:2\nC D|\n'
        self.assertEqual(shift_vocal(two, 1), 'V:1 name="Vocal"\nV:2 name="Inst"\nK:C\nc d|\nV:2\nC D|\n')

    def test_transpose(self):
        from acemusic.cover import transpose as T

        def pitches(abc):
            """Sounding pitch of every note, in semitones from middle C."""
            out, key = [], None
            for line, music, _ in T._lines_by_voice(abc):
                field = T._FIELD.match(line)
                if field and field[1] == "K":
                    key = T.Key(field[2])
                elif music:
                    bar = {}
                    for m in T._TOKEN.finditer(line.partition("%")[0]):
                        if m["bar"]:
                            bar = {}
                        if m["field"] == "K":
                            key, bar = T.Key(m["value"]), {}
                        if m["letter"] is None:
                            continue
                        letter, height = m["letter"].upper(), T._height(m["letter"], m["marks"])
                        if m["acc"]:
                            bar[letter, height] = T.ACCIDENTAL[m["acc"]]
                        accidental = bar.get((letter, height), key.signature().get(letter, 0))
                        out.append(12 * height + T.NATURAL[letter] + accidental)
            return out

        up = T.transpose(SCORE, 5)
        # B♭ major up a fourth is E♭ major: key, notes and chord names move together.
        self.assertIn("K:Eb\n", up)
        self.assertIn('V: Vocal\n"Eb"e2f2f2f2f4A2B2-|"Ab"B2g4g6z4|\nV: Ins\nZ|z12z2g2|', up)
        chromatic = "K:Bb\n_E ^F =B c' C,|^c c d|[K:Am]\"F#m7/C#\"^G A|\n"
        for source in (SCORE, chromatic):
            for semitones in range(-12, 13):
                moved = T.transpose(source, semitones)
                self.assertEqual(pitches(moved), [p + semitones for p in pitches(source)], semitones)
        self.assertEqual(T.Key("F#m").moved(1).value(), "Gm")
        self.assertEqual(T.transpose("K:F\nB ^A c|\"Gm7/D\"d|\n", -1), 'K:E\nA A B|"F#m7/C#"c|\n')

    def test_score_octaves_option(self):
        options = validate_options({"caption": "folk", "score": SCORE, "score_semitones": 5})
        self.assertEqual(options["keyscale"], "E♭ major")
        self.assertNotIn("score_semitones", options)
        self.assertEqual(validate_options(options)["score"], options["score"])
        with self.assertRaises(ValueError):
            validate_options({"caption": "folk", "score": SCORE, "score_semitones": 13})
        options = validate_options({"caption": "folk", "score": SCORE, "score_octaves": 1})
        self.assertIn('"Bb"b2c\'2', options["score"])
        self.assertNotIn("score_octaves", options)
        # The stored options hold the moved score, so validating them again moves nothing.
        self.assertEqual(validate_options(options)["score"], options["score"])
        for bad in (3, 0.5):
            with self.assertRaises(ValueError):
                validate_options({"caption": "folk", "score": SCORE, "score_octaves": bad})

    def test_plan_field_replacement(self):
        plan = "<think>\nbpm: 176\ncaption: A song\n  that wraps.\nduration: 55\nkeyscale: E major\ntimesignature: 4\n</think>"
        plan = contract.replace_cot_field(plan, "keyscale", "B♭ major")
        plan = contract.replace_cot_field(plan, "bpm", "120")
        self.assertEqual(
            contract.parse_cot_metadata(plan),
            {"caption": "A song that wraps.", "bpm": 120, "keyscale": "B♭ major", "timesignature": "4", "duration": 55},
        )
        self.assertIn("caption: A song\n  that wraps.\n", plan)


class UploadedSongTest(unittest.TestCase):
    def test_reloads_without_latent(self):
        """An uploaded song has audio but no DiT latent; it must open again after a restart."""
        import tempfile
        from pathlib import Path
        import numpy as np
        from acemusic.session import Session

        with tempfile.TemporaryDirectory() as folder:
            options = validate_options({"caption": "upload"})
            options.update(caption="", upload="song.flac")
            session = Session(Path(folder), options)
            audio = np.zeros((48_000, 2), np.float32)
            session.timeline.committed = len(audio)
            session.append(0, audio, retained=True)
            session.status = "complete"
            session.save()
            restored = Session.restore(Path(folder), session.id)
            self.assertEqual(restored.timeline.committed, len(audio))
            self.assertEqual(restored.status, "complete")


if __name__ == "__main__":
    unittest.main()
