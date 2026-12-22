import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from labagent.curator_agent import GLOSSARY, GOAL, Export, Tools, prompt, run
from labagent.curator_eval import score

# invented names: US files use "ZQ 0398", MRI files use "ZQ0398-POST" under a parent folder whose
# group code "ZQ03" looks like an ID too (the same trap as real data)
ROWS = [{"path": f"Echo\\ZQ 0{n}\\Pre-Training\\a{i}.dcm", "format": "DICOM", "modality": "US",
         "volunteer (guess)": str(n), "slice thickness": ""} for n in (398, 399, 598) for i in range(2)]
ROWS += [{"path": f"Scans_ZQ03_All\\ZQ0{n}-POST\\s{i}.dcm", "format": "DICOM", "modality": "MRI",
          "volunteer (guess)": str(n), "slice thickness": "5" if n > 500 else "10"} for n in (398, 399, 598)
         for i in range(2)]
ROWS += [{"path": "Echo\\ZQ 0398\\raw.iq", "format": "Raw binary .iq", "modality": "US"}]
KEY = {"volunteer_regex": r"ZQ\s*0?(\d{3})", "visit_regex": r"(pre-training|-post)",
       "keywords": {"groups": ["slice"]}}


def scripted(*decisions):
    steps = iter(decisions)
    return lambda system, user: next(steps)


class CuratorAgentTest(unittest.TestCase):
    def setUp(self):
        self.export = Export(ROWS)

    def test_the_prompt_holds_no_answers(self):
        text = GOAL + GLOSSARY + prompt([], [], 5)
        for answer in ("MF", "PRE-TRAINING", "300s", "500s", "CCIR", "slice spacing of"):
            self.assertNotIn(answer.lower(), text.lower())

    def test_tools_hide_the_earlier_answers(self):
        shown = Tools(self.export).header_fields("ZQ", ["volunteer (guess)"])
        self.assertNotIn("volunteer (guess)", shown)

    def test_a_weak_rule_is_sent_back_and_a_good_one_accepted(self):
        tools = Tools(self.export)
        self.assertIn("Not accepted", tools.check_finish({"volunteer_regex": r"(\w+)\.dcm"}))
        self.assertIn("Not accepted", tools.check_finish({"volunteer_regex": "no group"}))
        self.assertIsNone(tools.check_volunteer(KEY["volunteer_regex"]))
        self.assertIn("with both US and MRI: 3", tools.test_rule(KEY["volunteer_regex"]))

    def test_a_visit_rule_is_checked(self):
        tools = Tools(self.export)
        good = {"volunteer_regex": KEY["volunteer_regex"]}
        self.assertIn("give a visit_regex", tools.check_finish(good))
        self.assertIsNone(tools.check_finish({**good, "visit_regex": "none"}))
        self.assertIsNone(tools.check_finish({**good, "visit_regex": r"(pre-training|-post)"}))
        self.assertIn("labels no file", tools.check_finish({**good, "visit_regex": r"(nothing)"}))
        self.assertIn("only one value", tools.check_finish({**good, "visit_regex": r"(-post)"}))
        self.assertIn("Not accepted", tools.check_finish({**good, "visit_regex": r"ZQ\s*0?(\d{3})"}))
        shown = tools.test_visit(r"(pre-training|-post)")
        self.assertIn("files labelled: 12 of 12", shown)
        self.assertIn("2 visit(s): 3 volunteers", shown)
        self.assertIn("would pass", shown)

    def test_a_repeated_action_is_not_run_again(self):
        seen = []
        result = run(self.export, scripted(
            {"thought": "a", "action": "count_by", "args": {"regex": "(ZQ)"}},
            {"thought": "b", "action": "count_by", "args": {"regex": "(ZQ)"}},
            {"thought": "c", "action": "finish", "args": {"volunteer_regex": KEY["volunteer_regex"],
                                                         "visit_regex": "none"}}),
            log=seen.append)
        self.assertTrue(result["accepted"])
        self.assertTrue(any("already ran exactly this at step 1" in line for line in seen))

    def test_a_parent_folder_trap_is_shown(self):
        tools = Tools(self.export)
        shown = tools.test_rule(r"(ZQ\d+)")
        self.assertIn("with both US and MRI: 0", shown)
        self.assertIn("[ZQ03]_All", shown)  # the example path shows where the match sits
        self.assertIn("(no match)", shown)  # and the US files are not matched at all

    def test_volunteer_like_visit_values_are_caught_without_a_volunteer_rule(self):
        tools = Tools(self.export)
        self.assertEqual(tools.passed, [])
        self.assertIn("long numbers", tools.test_visit(r"ZQ\s*(\d+)"))
        self.assertIn("long numbers", tools.visit_problem(r"(ZQ\s*\d+)(-POST)?"))

    def test_repeats_are_refused_and_unused_tools_listed(self):
        seen = []
        wrong = {"volunteer_regex": r"(ZQ\d+)", "visit_regex": "none"}
        run(self.export, scripted(
            {"thought": "a", "action": "finish", "args": wrong},
            {"thought": "b", "action": "finish", "args": wrong},
            {"thought": "c", "action": "finish", "args": wrong}),
            log=seen.append, max_steps=3)
        text = "\n".join(seen)
        self.assertIn("already rejected", text)
        self.assertIn("use a tool you have not used yet", text)
        self.assertIn("test_visit:", text)

    def test_a_rejection_shows_evidence_and_the_state_is_kept(self):
        tools = Tools(self.export)
        problem = tools.check_finish({"volunteer_regex": r"(ZQ\d+)", "visit_regex": "none"})
        self.assertIn("[ZQ03]_All", problem)  # evidence, not a guessed cause
        self.assertNotIn("named differently", problem)
        tools.test_rule(r"(ZQ\d+)")
        tools.test_visit(r"(pre-training|-post)")
        self.assertIn("FAILS", tools.state["volunteer rule"])
        self.assertIn("PASSES", tools.state["visit rule"])
        self.assertIn("CURRENT STATE", prompt([], [], 5, tools.state))
        self.assertIn("FAILS", prompt([], [], 5, tools.state))

    def test_no_person_means_no_question(self):
        tools = Tools(self.export, ask=None)
        self.assertIn("No person is available", tools.ask_human("anything?"))

    def test_score_values_for_the_summary(self):
        from labagent.curator_eval import score_values
        values = score_values({"volunteer_regex": KEY["volunteer_regex"], "groups": "slice"}, KEY, self.export)
        self.assertEqual(values["volunteer_regex"], 1.0)
        self.assertEqual(values["groups"], "1/1")

    def test_a_cut_off_answer_lets_the_run_continue(self):
        from labagent.llm import CutOff
        calls = iter(["cut", {"thought": "short now", "action": "finish",
                              "args": {"volunteer_regex": KEY["volunteer_regex"], "visit_regex": "none"}}])
        def think(system, user):
            step = next(calls)
            if step == "cut":
                raise CutOff("The answer reached the length limit.")
            self.assertIn("was cut off", user)  # the model is told what happened
            return step
        seen = []
        result = run(self.export, think, log=seen.append)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["steps"], 2)

    def test_the_loop_explores_retries_and_finishes(self):
        result = run(self.export, scripted(
            {"thought": "look", "action": "overview", "args": {}},
            {"thought": "names", "action": "sample_names", "args": {"contains": "ZQ"}},
            {"thought": "bad args", "action": "count_by", "args": {"regex": "("}},
            {"thought": "too early", "action": "finish", "args": {"volunteer_regex": r"(\w+)\.dcm"}},
            {"thought": "ask", "action": "ask_human", "args": {"question": "What is ZQ?"}},
            {"thought": "done", "action": "finish", "args": {"volunteer_regex": KEY["volunteer_regex"],
                                                            "visit_regex": r"(pre-training|-post)",
                                                            "groups": "MRI slice thickness 5 vs 10"}}),
            ask=lambda question: "the volunteer code", log=lambda text: None)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["steps"], 6)

    def test_the_step_limit_stops_a_loop(self):
        endless = lambda system, user: {"thought": "again", "action": "overview", "args": {}}
        result = run(self.export, endless, log=lambda text: None, max_steps=3)
        self.assertFalse(result["accepted"])

    def test_score_compares_with_the_key(self):
        lines = score({"volunteer_regex": KEY["volunteer_regex"], "visit_regex": "(nothing)",
                       "groups": "slice thickness differs"}, KEY, self.export)
        self.assertIn("100.0%", lines[0])
        self.assertIn("0.0%", lines[1])
        self.assertIn("mentions 1 of 1", lines[2])


if __name__ == "__main__":
    unittest.main()
