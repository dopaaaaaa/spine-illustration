"""Local regression tests for sparse animation and optional physics. No art, model, or CLI."""

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import spine_chest as chest
from spine_keys import audit, main, span


def motion(keys, prop="translatey", group="bones"):
    return {"skeleton": {"spine": "4.3.26"}, "animations": {"take": {group: {"arm": {prop: keys}}}}}


def track(keys, **kwargs):
    return audit(motion(keys), **kwargs)[0]["tracks"][0]


def ramp(n=9):
    return [{"time": i / 30, "value": 2 * i} for i in range(n)]


class Keys(unittest.TestCase):
    def test_two_key_incoming_velocity(self):
        arc = span(0, 52, 900, 0, fps=30, speed_in=-6, speed_out=-27)
        self.assertEqual(len(arc), 2)
        t, a, u, b = arc[0]["curve"]
        self.assertAlmostEqual((a - 900) / (30 * t), -6)
        self.assertAlmostEqual(-b / (52 - 30 * u), -27)
        self.assertFalse(track(arc)["issues"])

    def test_subdivided_cubic(self):
        # y = frame^2, sampled into many exactly smooth cubics.
        keys = []
        for i in range(0, 18, 3):
            part = span(i, i + 3, i * i, (i + 3) ** 2, fps=24, speed_in=2 * i, speed_out=2 * (i + 3))
            keys = keys[:-1] + part
        row = track(keys, fps=24)
        self.assertEqual(row["frames"], [0, 3, 6, 9, 12, 15, 18])
        self.assertEqual(row["issues"][0]["reason"], "可试两键")
        self.assertLess(row["issues"][0]["relativeError"], 1e-10)
        self.assertAlmostEqual(row["issues"][0]["curve"][2], 0.5)

    def test_split_on_contact_and_jitter(self):
        data = motion(ramp())
        data["animations"]["take"]["bones"]["camera"] = {"translatey": ramp()}
        rows = audit(data, animation="take", pins=[("bones", "arm", "translatey", 4)])[0]["tracks"]
        self.assertEqual([(i["first"], i["last"]) for i in rows[1]["issues"]], [(0, 8)])
        issues = rows[0]["issues"]
        self.assertEqual([(i["first"], i["last"]) for i in issues], [(0, 4), (4, 8)])
        alternating = [dict(time=i / 30, value=i % 2) for i in range(7)]
        self.assertEqual(track(alternating)["issues"][0]["reason"], "连续密集键")

    def test_xy_and_reversal(self):
        a = span(0, 10, (0, 0), (10, 20), fps=30, speed_in=(1, 2), speed_out=(1, 2))
        b = span(10, 20, (10, 20), (20, 40), fps=30, speed_in=(1, 2), speed_out=(1, 2))
        keys = a[:1] + b
        candidate = audit(motion(keys, "translate"))[0]["tracks"][0]["issues"][0]
        self.assertEqual(len(candidate["curve"]), 8)
        keys[-1]["y"] = 0
        self.assertEqual(audit(motion(keys, "translate"))[0]["review"], 0)

    def test_declared_span_enforces_only_endpoints(self):
        plan = [("bones", "arm", "translatey", 0, 6)]
        keys = [{}, {"time": 0.2, "value": 6}, {"time": 0.3, "value": 3}]
        self.assertEqual(audit(motion(keys), animation="take", spans=plan)[0]["review"], 0)
        keys.insert(1, {"time": 0.1, "value": 8})
        data = motion(keys)
        r = audit(data, animation="take", spans=plan, baseline=data)[0]
        self.assertEqual(r["tracks"][0]["issues"][-1]["frames"], [0, 3, 6])
        with self.assertRaises(ValueError):
            audit(data, animation="take", spans=[("bones", "missing", "translatey", 0, 6)])

    def test_equal_ends_can_move(self):
        pulse = [{"curve": [0.03, 1.3, 0.24, 1.1]}, {"time": 0.3}, {"time": 0.6}]
        self.assertEqual(audit(motion(pulse, "alpha", "slots"))[0]["review"], 0)
        self.assertFalse(track([{}, {"time": 0.3, "curve": "stepped"}, {"time": 0.6}])["issues"])

    def test_pins_and_protected_animations(self):
        data = motion(ramp())
        self.assertEqual(audit(data, baseline=copy.deepcopy(data))[0]["review"], 0)
        self.assertEqual(audit(data, protect=["take"])[0]["review"], 0)
        data["constraints"] = [{"type": "slider", "animation": "take"}]
        self.assertEqual(audit(data)[0]["review"], 0)
        data["animations"]["00_九轴造型编辑"] = data["animations"].pop("take")
        self.assertEqual(audit(data)[0]["review"], 0)

    def test_discrete_and_reset_are_counted(self):
        data = motion(ramp(), "attachment", "slots")
        a = data["animations"]["take"]
        a.update(events=ramp(), drawOrder=ramp(), physics={"": {"reset": ramp()}})
        r = audit(data)[0]
        self.assertEqual((r["keys"], r["review"]), (36, 0))
        self.assertEqual(audit({"animations": {}}, baseline=data)[0]["review"], 4)

    def test_no_full_frame_on_reversal(self):
        self.assertFalse(track([{}, {"time": 0.2, "value": 8}, {"time": 0.5}])["issues"])
        self.assertEqual(track([{}, {"time": 0.25}])["issues"][0]["reason"], "非整数帧")

    def test_omitted_scale_and_mix_are_one(self):
        keys = [{"value": 0.1}, {"time": 0.1, "value": 0.55}, {"time": 0.2}]
        for group, name in [("bones", "scalex"), ("physics", "mix")]:
            result = audit(motion(keys, name, group))[0]
            self.assertEqual(result["tracks"][0]["issues"][0]["reason"], "可试两键")

    def test_cli_is_read_only(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            path = Path(folder) / "source.json"
            original = json.dumps(motion(ramp()))
            path.write_text(original, encoding="utf8")
            self.assertEqual(main([str(path), "--strict", "--json"]), 2)
            self.assertEqual(main([str(path), "--strict", "--baseline", str(path)]), 0)
            self.assertEqual(path.read_text(encoding="utf8"), original)
            self.assertEqual(list(path.parent.iterdir()), [path])


def fixture():
    source = "参照_右侧主体"
    dest = ["右_柔软中心", "右_上圈承接", "右_下圈回弹"]
    data = motion(ramp())
    data["bones"] = [{"name": n} for n in [source, *dest]]
    data["constraints"] = [
        dict(type="physics", name="物理_" + source, bone=source, strength=95, mixGlobal=True),
        dict(type="transform", name="t", source=source, bones=dest),
        dict(type="physics", name="物理_大腿", bone="leg", strength=90),
    ]
    data["animations"]["take"]["physics"] = {"": {"mix": [{"value": 0.355}, {"time": 0.3}]}}
    return data


class OptionalPhysics(unittest.TestCase):
    name = "物理_参照_右侧主体"

    def test_opt_in_required_before_input_or_model(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stderr(io.StringIO()):
            out = Path(folder) / "new.json"
            for cmd in ["bind", "soften"]:
                args = [cmd, "does-not-exist.json", "--output", str(out)]
                if cmd == "soften":
                    args += ["--target", self.name, "--percent", "15"]
                with self.assertRaises(SystemExit) as result:
                    chest.main(args)
                self.assertEqual(result.exception.code, 2)
                self.assertFalse(out.exists())
            self.assertNotIn("chest_physics.autobind", sys.modules)

    def test_only_named_primary(self):
        before = fixture()
        rows = chest.physics_rows(before)
        self.assertEqual([r["name"] for r in rows], [self.name])
        self.assertEqual(rows[0]["tracks"]["take"][0]["points"], ["F0 35.5%", "F9 100%"])
        changed, edits = chest.softened(before, [self.name], 15)
        self.assertEqual(edits, [(self.name, 95, 81)])
        self.assertEqual(before, fixture())
        expected = fixture()
        expected["constraints"][0]["strength"] = 81
        self.assertEqual(changed, expected)

    def test_foreign_bone_and_ambiguous_names(self):
        data = fixture()
        for targets in ([], ["物理_大腿"], [self.name, self.name], ["物理_参照_右侧承接"]):
            with self.assertRaises(ValueError):
                chest.softened(data, targets, 15)
        data["constraints"][1]["bones"].append("leg")
        with self.assertRaises(ValueError):
            chest.softened(data, [self.name], 15)
        data = fixture()
        data["constraints"].append(copy.deepcopy(data["constraints"][0]))
        with self.assertRaises(ValueError):
            chest.softened(data, [self.name], 15)

    def test_strength_animation_is_protected(self):
        for key in ["", self.name]:
            data = fixture()
            data["constraints"][0]["strengthGlobal"] = True
            data["animations"]["take"]["physics"][key] = {"strength": [{"value": 80}]}
            with self.assertRaises(ValueError):
                chest.softened(data, [self.name], 15)

    def test_existing_outputs_are_never_replaced(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "source.json"
            dest = Path(folder) / "work.json"
            original = json.dumps(fixture())
            src.write_text(original, encoding="utf8")
            dest.write_text("unchanged", encoding="utf8")
            for path in [src, dest]:
                with self.assertRaises((ValueError, FileExistsError)):
                    chest.main(
                        [
                            "soften",
                            "--enable-chest-physics",
                            str(src),
                            "--target",
                            self.name,
                            "--percent",
                            "15",
                            "--output",
                            str(path),
                        ]
                    )
            self.assertEqual(src.read_text(encoding="utf8"), original)
            self.assertEqual(dest.read_text(encoding="utf8"), "unchanged")


if __name__ == "__main__":
    unittest.main()
